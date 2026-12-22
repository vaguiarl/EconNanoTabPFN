"""Post hoc checks motivated by the first seed. No model selection or refitting of networks."""
from pathlib import Path
from unittest.mock import patch
import argparse
import csv
import numpy as np
import torch
import evaluate as ev
import ces_data, qr_data
from train import SEEDS, digest
import json

def relative_prices(z):
    # A zero nuisance column makes this exactly a one-slope model.
    return np.stack([z[...,0]-z[...,1], np.zeros_like(z[...,0])], axis=-1)

def save(path, rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run(root, weights, out, placebo):
    rows = []
    for name, panels in ces_data.load(root).items():
        for size in (5,10,15):
            x,y,q,t,index = ev.build(name, panels, size)
            p,diag = ev.diagnostics(ev.logistic(relative_prices(x),y,relative_prices(q)),index)
            rows.append(dict(dataset=name,support=size,**diag,**ev.metrics(p,t)))
    save(out/'ratio.csv', rows)
    rows = []
    nets = ev.read_models(weights, SEEDS)
    for seed in SEEDS:
        label = 'permuted'
        path = placebo/f'{label}-{seed}.pt'
        meta = json.loads(path.with_suffix('.json').read_text())
        assert meta['weights_sha256']==digest(path) and meta['placebo_sha256']==digest('placebo.py')
        assert meta['arm']==label and meta['seed']==seed
        net = ev.Nano()
        net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        nets[label,seed] = net.eval()
    folds = ev.survey_folds
    for name, panels in qr_data.load(root).items():
        for split in range(227,247):
            with patch.object(ev, 'survey_folds', lambda n: folds(n, split)):
                x,y,q,t,index = ev.build(name, panels, 5)
            def row(arm, seed, p):
                probs,diag = ev.diagnostics(p,index)
                rows.append(dict(dataset=name,split=split,arm=arm,seed=seed,
                                 no_events=(y.sum(1)==0).sum(),**diag,**ev.metrics(probs,t)))
            row('rate','',np.broadcast_to(ev.rates(y),q.shape[:2]))
            row('logit','',ev.logistic(x,y,q))
            for (arm,seed),net in nets.items():
                row(arm,seed,ev.predict(net,x,y,q))
    save(out/'splits.csv', rows)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path, default=Path('data'))
    p.add_argument('--weights',type=Path,default=Path('weights'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--placebo',type=Path,default=Path('placebo_weights'))
    args=p.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.weights, args.out, args.placebo)
