"""Evaluate the final adaptive prior on the original splits without changing prior reports."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import ces_data
import controls
import evaluate as ev
import qr_data
from model import Nano
from train import SEEDS, digest

ARM = "adaptive"
COUNTS = {"adaptive.csv": 42, "adaptive_splits.csv": 120,
          "adaptive_controls.csv": 18, "adaptive_grid.csv": 32}


def read_models():
    """Check both sides of each paired run before using its adaptive checkpoint."""
    shared = dict(steps=750, batch=32, rows=50, model_sha256=digest("model.py"),
                  train_sha256=digest("train.py"))
    prior = digest("adaptive.py")
    nets = {}
    for seed in SEEDS:
        for arm, folder in (("lines", "weights"), (ARM, "adaptive_weights")):
            path = Path(folder) / f"{arm}-{seed}.pt"
            meta = json.loads(path.with_suffix(".json").read_text())
            expected = dict(shared, seed=seed, arm=arm, weights_sha256=digest(path))
            if arm == "lines":
                pairing = {k: meta[k] for k in ("init_sha256", "split_sha256")}
            else:
                expected.update(pairing, prior_sha256=prior)
            errors = [k for k, v in expected.items() if meta.get(k) != v]
            if errors:
                raise ValueError(f"{path} receipt mismatch for {', '.join(errors)}")
        net = Nano()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[seed] = net.eval()
    return nets


def score(root, nets):
    """Reuse matched real tasks, alternate survey folds and course control definitions."""
    rows, splits, checks, grid = [], [], [], []
    inputs = {**ces_data.load(root), **qr_data.load(root)}
    folds = ev.survey_folds
    for name, panels in inputs.items():
        survey = name in ev.GRIDS
        for size in ((2, 5) if survey else (5, 10, 15)):
            primary = size == (5 if survey else 10)
            x, y, q, target, lookup = ev.build(name, panels, size)
            conditions = [("main" if primary else "size", y)]
            if primary:
                conditions.append(("shuffled", np.random.default_rng(2201).permuted(y, axis=1)))
            for condition, labels in conditions:
                forecasts = []
                for seed, net in nets.items():
                    raw = ev.predict(net, x, labels, q)
                    p, diag = ev.diagnostics(raw, lookup)
                    rows.append(dict(dataset=name, arm=ARM, seed=seed, support=y.shape[1],
                                     condition=condition, people=len(panels),
                                     queries=target.size // (5 if survey else 1),
                                     **ev.metrics(p, target), **diag))
                    if survey and condition == "main":
                        forecasts.append(raw)
                if forecasts:
                    avg = np.stack(forecasts).mean((0, 1))
                    for (a, b), prob in zip(q[0], avg, strict=True):
                        grid.append(dict(dataset=name, arm=ARM, fee_1=a, fee_2=b, probability=prob))
        if survey:
            for split in range(227, 247):
                with patch.object(ev, "survey_folds", lambda n: folds(n, split)):
                    x, y, q, target, lookup = ev.build(name, panels, 5)
                for seed, net in nets.items():
                    p, diag = ev.diagnostics(ev.predict(net, x, y, q), lookup)
                    splits.append(dict(dataset=name, split=split, arm=ARM, seed=seed,
                                       no_events=(y.sum(1) == 0).sum(), **diag, **ev.metrics(p, target)))
        print(name, "complete", flush=True)

    # controls.py uses a single CPU thread and a strict > 0.5 threshold.
    torch.set_num_threads(1)
    for domain, task, (x, query, y, truth) in controls.tasks():
        for seed, net in nets.items():
            nll, accuracy = controls.metrics(truth, controls.predict(net, x, y, query))
            checks.append(dict(domain=domain, task=task, arm=ARM, seed=seed, n_support=len(y),
                               n_query=len(truth), nll=nll, accuracy=accuracy))
    return {"adaptive.csv": rows, "adaptive_splits.csv": splits,
            "adaptive_controls.csv": checks, "adaptive_grid.csv": grid}


def write(out, tables):
    """Validate the complete set before replacing any output from this arm."""
    if {name: len(rows) for name, rows in tables.items()} != COUNTS:
        raise ValueError("Incomplete adaptive evaluation")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as folder:
        for filename, rows in tables.items():
            if any(not np.isfinite(v) for row in rows for v in row.values() if not isinstance(v, str)):
                raise ValueError(f"Non-finite value in {filename}")
            fields = list(dict.fromkeys(k for row in rows for k in row))
            with (Path(folder) / filename).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        for filename in tables:
            (Path(folder) / filename).replace(out / filename)
            print(f"Wrote {len(tables[filename])} rows to {out / filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    write(args.out, score(args.root, read_models()))
