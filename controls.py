"""Two-feature transfer controls. Run with --weights weights --out results/controls.csv.

All models see the same 40 labeled examples per task. Only the two sklearn
comparators fit them. Fixed splits isolate variation across pretraining seeds.
These small diagnostic tasks do not measure general tabular performance.
"""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import torch

from model import Nano


def tasks():
    """Yield domain, name and (support X, query X, support y, query y).

    The course tasks reproduce the three fixed boundaries, noise and shared
    draw order in Prior Labs' teaching notebook, cell 7. For sklearn tasks
    all remaining examples form the query set. Every split is stratified.
    """
    def split(x, y):
        return train_test_split(x, y, train_size=40, test_size=len(y) - 40,
                                random_state=42, stratify=y)

    rng = np.random.RandomState(42)
    curves = {
        "line": lambda t: -0.3 * t,
        "sine wave": lambda t: 1 + 0.3 * t + 1.5 * np.sin(2 * t),
        "sine + fast wave": lambda t: -1 + 0.5 * t + np.sin(4 * t + 1),
    }
    for name, curve in curves.items():
        t = rng.uniform(-2, 2, 240)
        boundary = curve(t)
        height = boundary + rng.standard_normal(240)
        y = (height + 0.1 * rng.standard_normal(240) > boundary).astype(int)
        yield "course", name, split(np.column_stack((t, height)), y)

    x, y = load_breast_cancer(return_X_y=True)
    yield "sklearn", "breast_cancer", split(x[:, :2], y)
    x, y = load_wine(return_X_y=True)
    keep = y < 2
    yield "sklearn", "wine_0_1", split(x[keep, :2], y[keep])
    digits = load_digits()
    keep = np.isin(digits.target, [3, 8])
    # Average intensities of the top and bottom four rows, fixed in advance.
    x = digits.images[keep].reshape(-1, 2, 32).mean(axis=2)
    yield "sklearn", "digits_3_8", split(x, (digits.target[keep] == 8).astype(int))


def metrics(y, p):
    """Mean negative log likelihood in nats and accuracy with ties assigned 0."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y)
    if (y.ndim != 1 or not y.size or p.shape != y.shape or not np.isin(y, [0, 1]).all()
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("Expected aligned binary labels and valid probabilities")
    q = np.clip(p, 1.e-7, 1 - 1.e-7)
    return float(-np.where(y == 1, np.log(q), np.log1p(-q)).mean()), float(((p > .5) == y).mean())


def checkpoints(folder):
    """Load frozen CPU weights and check the identity of each training receipt."""
    paths = sorted(folder.glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No .pt checkpoints in {folder}")
    for path in paths:
        meta = json.loads(path.with_suffix(".json").read_text())
        raw = path.read_bytes()
        arm, seed = meta["arm"], meta["seed"]
        if path.stem != f"{arm}-{seed}" or sha256(raw).hexdigest() != meta["weights_sha256"]:
            raise ValueError(f"Inconsistent checkpoint receipt for {path}")
        net = Nano()
        net.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
        yield arm, seed, net.eval()


@torch.inference_mode()
def predict(net, x, y, query):
    """Return one probability per query using only the support labels."""
    inputs = [torch.as_tensor(a, dtype=torch.float32, device="cpu")[None] for a in (x, y, query)]
    return net(*inputs)[0].softmax(-1)[:, 1].numpy()


def evaluate(folder):
    """Return one row per task and checkpoint, plus two fixed baselines per task."""
    models = list(checkpoints(folder))
    for domain, task, (x, query, y, truth) in tasks():
        def row(arm, seed, p):
            nll, accuracy = metrics(truth, p)
            return dict(domain=domain, task=task, arm=arm, seed=seed, n_support=len(y),
                        n_query=len(truth), nll=nll, accuracy=accuracy)

        for arm, seed, net in models:
            yield row(arm, seed, predict(net, x, y, query))
        for arm, baseline in (("lr", LogisticRegression()), ("rf", RandomForestClassifier(random_state=0))):
            yield row(arm, "", baseline.fit(x, y).predict_proba(query)[:, 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--out", type=Path, default=Path("results/controls.csv"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = list(evaluate(args.weights))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} control rows to {args.out}")
