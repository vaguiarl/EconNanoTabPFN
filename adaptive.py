"""One revised prior, trained with the unchanged course loop. No real rows are read."""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch
import train

ARM = 'adaptive'


def budgets(b, r, g):
    """Compare marginal utility per dollar at the equal-spending allocation."""
    def u(*shape):
        return torch.rand(*shape, generator=g)
    def z(*shape):
        return torch.randn(*shape, generator=g)
    # B/p in experimental payoff units. At least one intercept is 50 or larger.
    lo = 10 + 20 * (u(b,1,1) < 0.5).float()
    intercepts = lo + (100-lo)*u(b,r,2)
    while (redraw := (intercepts.max(-1).values < 50)).any():
        intercepts = torch.where(redraw[...,None],lo+(100-lo)*u(b,r,2),intercepts)
    x = -intercepts.log()
    ratio = x[...,0]-x[...,1]
    family = u(b,1)
    gamma = torch.exp((2*u(b,1)-1)*math.log(20))
    taste = .15*z(b,1)
    # Positive normalizations preserve the sign of the utility comparison.
    iso = ((gamma-1)/(gamma+1))*ratio
    iso = iso + (family < .45).float()*taste
    rho = torch.exp(math.log(.1)+math.log(80)*u(b,1))/100
    cara = (-ratio-.5*rho*(intercepts[...,0]-intercepts[...,1]))/(1+30*rho)
    score = torch.where(family < .8, iso, cara)
    # A draw of the local error function persists across this person's budgets.
    centers = torch.linspace(-2.4,2.4,9)
    kernels = torch.exp(-.5*((ratio[...,None]-centers)/.70).square())
    residual = (kernels*z(b,1,9)).sum(-1)/kernels.square().sum(-1).sqrt()
    score = score + .11*(u(b,1)<.7)*residual
    noisy = score + (.12+.30*u(b,1))*z(b,r)
    lapse = u(b,r) < .08
    return x, torch.where(lapse, u(b,r)<.5, noisy>0).float()


def block_ids(r, n, length):
    """Use distinct people on opposite sides of the simulated support split."""
    return torch.cat((torch.arange(n)//length, (n+length-1)//length+torch.arange(r-n)//length))


def survey(b, r, n, g):
    """Outside-option choice. Shared attraction to both offers varies by person."""
    def u(*shape):
        return torch.rand(*shape, generator=g)
    # Independently randomized, balanced four-level fee columns.
    order = u(b,(r+3)//4,2,4).argsort(-1).transpose(2,3)
    fees = (2*order.reshape(b,-1,2)[:,:r].float()-3)/math.sqrt(5)
    h = -3.8+2.25*u(b,1)
    spread = .8+1.6*u(b,1)
    # Approximate adjustment for the dispersion of the mixed-logit intercept.
    offset = -h*torch.sqrt(1+3*spread.square()/math.pi**2)
    beta = .018*torch.exp(math.log(20)*u(b,1))
    w = .2+.6*u(b,1)
    weights = torch.cat((w,1-w),dim=1)
    ids = block_ids(r,n,8)
    attraction = spread*torch.randn(b,int(ids.max())+1,generator=g)[:,ids]
    # The outside utility is normalized to zero before iid Gumbel shocks.
    inside = (offset+attraction)[...,None]+weights.log()[:,None,:]-beta[...,None]*fees
    outside = torch.sigmoid(-torch.logsumexp(inside,dim=2))
    return fees, (u(b,r)<outside).float()


def sampler(seed, steps):
    lengths = iter(torch.randint(10,48,(steps,),generator=torch.Generator().manual_seed(seed+20000)).tolist())
    def draw(arm,b,r,g):
        assert arm==ARM and b%2==0
        n=next(lengths)
        left = budgets(b//2,r,g)
        right = survey(b//2,r,n,g)
        return tuple(torch.cat(pair,dim=0) for pair in zip(left,right))
    return draw


def fit(out):
    out.mkdir(exist_ok=True,parents=True)
    for seed in train.SEEDS:
        with patch.object(train,'sample',sampler(seed,750)):
            train.train(ARM,seed,750,'cpu',out)
        path=out/f'{ARM}-{seed}.json'
        receipt=json.loads(path.read_text())
        receipt['prior_sha256']=train.digest(__file__)
        path.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('adaptive_weights'))
    torch.set_num_threads(4)
    fit(parser.parse_args().out)
