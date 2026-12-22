"""Offline check of the course and revised networks, using six bundled tasks."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import controls
from final_eval import read_models
from train import SEEDS


def main():
    torch.set_num_threads(1)
    networks = {"lines": {s:m for a,s,m in controls.checkpoints(Path("weights")) if a=="lines"},
                "adaptive":read_models()}
    saved = pd.concat([pd.read_csv("results/controls.csv"), pd.read_csv("results/adaptive_controls.csv")])
    scores = saved.set_index(["task","arm","seed"]).nll
    print("Mean log loss across three training seeds. Lower is better.\n")
    print(f"{'Two-feature task':<24}{'Course':>11}{'Revised':>11}")
    for _,task,(x,query,y,truth) in controls.tasks():
        means=[]
        for arm,nets in networks.items():
            losses=[]
            for seed in SEEDS:
                p=controls.predict(nets[seed],x,y,query)
                loss,_=controls.metrics(truth,p)
                np.testing.assert_allclose(loss,scores[task,arm,seed],atol=.0002,rtol=.0002)
                losses.append(loss)
            means.append(np.mean(losses))
        print(f"{task:<24}{means[0]:11.4f}{means[1]:11.4f}")
    print("\n36 checkpoint/task scores verified. See reports/FINAL.md for the choice studies.")


if __name__=="__main__":
    main()
