"""Exploratory QRUM control. Keep fees and table counts, remove their association."""
import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import evaluate
import model
import qr_data
import train

LABEL = 'permuted'

def sampler(seed):
    perm = torch.Generator().manual_seed(seed + 30000)
    def sample(arm, b, r, g):
        assert arm == LABEL
        x, y = model.sample('qrum', b, r, g)
        shuffled = y.gather(1, torch.rand(b, r, generator=perm).argsort(1))
        assert torch.equal(shuffled.sum(1), y.sum(1))
        return x, shuffled
    return sample

def fit(out):
    out.mkdir(parents=True, exist_ok=True)
    for seed in train.SEEDS:
        with patch.object(train, 'sample', sampler(seed)):
            train.train(LABEL, seed, 750, 'cpu', out)
        path = out / f'{LABEL}-{seed}.json'
        info = json.loads(path.read_text())
        info.update(placebo_sha256=train.digest(__file__), shuffle_seed=seed+30000)
        path.write_text(json.dumps(info, indent=2)+'\n')

def score(root, weights, out, result):
    rows = []
    surveys = qr_data.load(root)
    for seed in train.SEEDS:
        match = set()
        for arm, folder in [('qrum',weights),(LABEL,out)]:
            path = folder / f'{arm}-{seed}.pt'
            meta = json.loads(path.with_suffix('.json').read_text())
            assert meta['arm']==arm and meta['seed']==seed and meta['steps']==750
            assert meta['weights_sha256']==train.digest(path)
            assert meta['model_sha256']==train.digest('model.py')
            assert meta['train_sha256']==train.digest('train.py')
            if arm==LABEL:
                assert meta['placebo_sha256']==train.digest(__file__)
            match.add((meta['init_sha256'], meta['split_sha256']))
            net = model.Nano()
            net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
            for name, panels in surveys.items():
                x, y, q, target, lookup = evaluate.build(name, panels, 5)
                pred = evaluate.predict(net.eval(), x, y, q)
                p, diag = evaluate.diagnostics(pred, lookup)
                rows.append(dict(dataset=name, arm=arm, seed=seed,
                                 corner_change=np.mean(pred[:,-1] - pred[:,0]),
                                 **diag, **evaluate.metrics(p,target)))
        assert len(match)==1
    result.parent.mkdir(exist_ok=True, parents=True)
    with result.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('Wrote',result)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path, default=Path('data'))
    p.add_argument('--weights',type=Path,default=Path('weights'))
    p.add_argument('--out',type=Path,default=Path('placebo_weights'))
    p.add_argument('--result',type=Path,default=Path('results/placebo.csv'))
    p.add_argument('--fit',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4)
    if args.fit:
        fit(args.out)
    torch.set_num_threads(2)
    score(args.root, args.weights, args.out, args.result)
