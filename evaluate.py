"""In-context, two-feature prediction on four independent study files."""
import argparse, csv, json, os
from pathlib import Path
import numpy as np
from scipy.special import expit
import torch
from model import Nano, ARMS
from train import SEEDS, digest
import ces_data, qr_data

GRIDS = {'norway': [350000,400000,450000,500000], 'chorus':[0,100,200,300]}

def survey_folds(n, seed=226):
    """A held-out person never supplies any row in their prediction context."""
    rng = np.random.default_rng(seed)
    ids = np.arange(n)
    for fold in np.array_split(rng.permutation(ids), 5):
        source = np.setdiff1d(ids, fold)
        for _ in range(5):
            yield rng.choice(source, size=5, replace=False), fold

def build(name, panels, size):
    x, y = map(np.stack, zip(*panels))
    if name not in GRIDS:
        # Each example is one consumer. The same final questions at all sizes.
        assert 0 < size <= 15 < y.shape[1]
        q = x[:,15:]
        return x[:,:size], y[:,:size], np.concatenate([q,q+.25],1), y[:,15:], None
    # Evaluate the 16 unique query price combinations once per context table.
    # This is exact because queries never attend to other query rows.
    grid = np.array(GRIDS[name])
    index = np.searchsorted(grid, x)
    np.testing.assert_array_equal(grid[index], x)
    pairs = 4*index[:,:,0] + index[:,:,1]
    X,Y,lookup,target = [],[],[],[]
    for k,(support, test) in enumerate(survey_folds(len(x))):
        X.append(x[support[:size]].reshape(-1,2))
        Y.append(y[support[:size]].flatten())
        lookup.append(16*k + pairs[test])
        target.append(y[test])
    q = np.array([(a,b) for a in grid for b in grid])
    return np.stack(X), np.stack(Y), np.tile(q,(len(X),1,1)), np.concatenate(target), np.concatenate(lookup)

def rates(y):
    return (y.sum(1, keepdims=True)+.5)/(y.shape[1]+1)

def logistic(x, y, q):
    """Batched binary logistic regression, standardized features, C=1.
    Unpenalized intercept. Use the smoothed rate for single-class tables.
    """
    mu, sd = x.mean(1,keepdims=True), x.std(1,keepdims=True)
    def design(z):
        w = (z-mu) / np.where(sd>1.e-10,sd,1.)
        return np.concatenate((np.ones_like(w[:,:,:1]),w),2)
    a, b = design(x), design(q)
    const = np.ptp(y,axis=1)==0
    beta = np.zeros((len(x),3))
    penalty = np.diag([0.,1.,1.])
    for _ in range(18):
        prob = expit((a@beta[:,:,None])[:,:,0])
        grad = (a.transpose(0,2,1)@(prob-y)[:,:,None]) + (beta@penalty)[:,:,None]
        hess = a.transpose(0,2,1)@(a*(prob*(1-prob))[:,:,None])+penalty
        delta = np.linalg.solve(hess,grad)[:,:,0]
        delta[const] = 0
        beta -= delta
        if np.abs(delta).max()<1.e-9:
            break
    else:
        raise ValueError('Logistic fits did not converge')
    p = expit((b@beta[:,:,None])[:,:,0])
    p[const] = rates(y[const])
    return p

@torch.inference_mode()
def predict(net, x, y, q):
    batches = [torch.as_tensor(a,dtype=torch.float32).split(48) for a in (x,y,q)]
    outputs = [net(*batch).softmax(-1)[...,1] for batch in zip(*batches)]
    return torch.cat(outputs).numpy().astype(float)

def diagnostics(raw, lookup):
    if lookup is None:
        actual, scaled = np.split(raw,2,axis=1)
        return actual, dict(scale_drift=np.abs(actual-scaled).mean())
    grid = raw.reshape(-1,4,4)
    slopes = np.concatenate([np.diff(grid,axis=ax).reshape(-1) for ax in (1,2)])
    mass = np.diff(np.diff(grid,axis=1),axis=2)
    diag = dict(decrease_rate=(slopes < -1.e-5).mean(),
                rectangle_rate=(mass < -1.e-5).mean(),
                negative_mass=np.maximum(-mass,0).sum((1,2)).mean())
    return raw.flatten()[lookup], diag

def metrics(p,y):
    assert p.shape==y.shape and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    loss = -np.log(np.clip(np.where(y==1,p,1-p),1e-7,1-1e-7))
    bins = np.minimum((10*p).astype(int),9)
    residual = np.bincount(bins.ravel(),weights=(p-y).ravel(),minlength=10)
    return dict(nll=loss.mean(), brier=np.square(p-y).mean(), accuracy=((p>.5)==y).mean(),
                mean_prob=p.mean(), event_rate=y.mean(), ece10=np.abs(residual).sum()/y.size)

def read_models(weights,seeds):
    nets = {}
    for seed in seeds:
        matches = set()
        for arm in ARMS:
            base = weights/f'{arm}-{seed}'
            m = json.loads(base.with_suffix('.json').read_text())
            if m['train_sha256'] != digest('train.py') or m['weights_sha256'] != digest(base.with_suffix('.pt')) or m['model_sha256'] != digest('model.py'):
                raise ValueError(f'Checkpoint/source mismatch: {base}')
            assert m['seed']==seed and m['arm']==arm and m['steps']==750
            matches.add((m['init_sha256'],m['split_sha256'],m['train_sha256']))
            net = Nano()
            net.load_state_dict(torch.load(base.with_suffix('.pt'),weights_only=True,map_location='cpu'))
            nets[arm,seed] = net.eval()
        assert len(matches)==1
    return nets

def run(root, weights, seeds, out):
    nets = read_models(weights,seeds)
    rows = []
    inputs = {**ces_data.load(root), **qr_data.load(root)}
    for name, panels in inputs.items():
        survey = name in GRIDS
        for size in ([2,5] if survey else [5,10,15]):
            primary = size==(5 if survey else 10)
            x,y,q,target,lookup = build(name,panels,size)
            rng = np.random.default_rng(2201)
            for shuffled in ([False,True] if primary else [False]):
                labels = rng.permuted(y,axis=1) if shuffled else y
                def save(arm,seed,raw):
                    p,diag = diagnostics(raw,lookup)
                    rows.append(dict(dataset=name,arm=arm,seed=seed,support=y.shape[1],
                                     condition='shuffled' if shuffled else 'main' if primary else 'size',
                                     people=len(panels), queries=target.size//(5 if survey else 1),
                                     **metrics(p,target),**diag))
                save('rate','',np.broadcast_to(rates(labels),q.shape[:2]))
                save('logit','',logistic(x,labels,q))
                for (arm,seed),net in nets.items():
                    save(arm,seed,predict(net,x,labels,q))
            print(name,size,'complete',flush=True)
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(os.environ.get('ECON_DATA','data')))
    p.add_argument('--weights',type=Path,default=Path('weights'))
    p.add_argument('--out',type=Path,default=Path('results/real.csv'))
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    run(args.root,args.weights,args.seeds,args.out)
