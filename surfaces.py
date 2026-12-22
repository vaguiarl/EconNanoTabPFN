"""Aggregate model predictions at each pair of posted fees for the main survey contexts."""
from pathlib import Path
import argparse
import csv
import json
import torch
import numpy as np

from evaluate import build, predict
from model import Nano
from train import SEEDS, digest
import qr_data

def run(root):
    rows = []
    for name,panels in qr_data.load(root).items():
        x,y,q,_,_ = build(name,panels,5)
        for arm,folder in [('qrum','weights'),('permuted','placebo_weights')]:
            forecasts = []
            for seed in SEEDS:
                path = Path(folder)/f'{arm}-{seed}.pt'
                info = json.loads(path.with_suffix('.json').read_text())
                assert digest(path)==info['weights_sha256']
                assert (arm,seed)==(info['arm'],info['seed'])
                net = Nano()
                net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
                forecasts.append(predict(net.eval(),x,y,q))
            avg = np.stack(forecasts).mean((0,1))
            for (a,b),p in zip(q[0],avg,strict=True):
                rows.append(dict(dataset=name,arm=arm,fee_1=a,fee_2=b,probability=p))
    with Path('results/fee_grid.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data'))
    torch.set_num_threads(2)
    run(p.parse_args().root)
