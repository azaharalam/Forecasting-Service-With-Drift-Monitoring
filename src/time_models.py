"""
Clean runtime measurement for Fig. 5 (the times recorded during
run_experiments.py are affected by the model that ran just before).

For every dataset (first CV fold, 100 % training data) and every model:
one warm-up run, then the median of 5 timed fit + predict runs.
Also records the number of parameters of the neural models.

    python src/time_models.py --nano "nanoTabPFN (our prior)=checkpoints/ours.pt" \
                              --nano "nanoTabPFN (original prior)=checkpoints/original.pt"
Writes results/timing.csv (make_figures.py uses it for Fig. 5 if present).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from datasets import load_datasets
from models import BASELINES, make_model


def n_params(model):
    """Parameter count of a torch model inside a fitted wrapper (None if not found)."""
    seen, total, stack = set(), 0, [model]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.nn.Module):
            return sum(p.numel() for p in obj.parameters())
        if isinstance(obj, (list, tuple)):
            stack.extend(obj)
        elif hasattr(obj, "__dict__"):
            stack.extend(v for v in vars(obj).values()
                         if isinstance(v, (torch.nn.Module, list, tuple)) or hasattr(v, "__dict__"))
    return None


def time_once(model, X_tr, y_tr, X_te):
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    model.predict_proba(X_te)
    return time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nano", action="append", default=[])
    p.add_argument("--source", default="openml", choices=["openml", "offline"])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--models", nargs="*", default=None, help="subset of models (default: all)")
    p.add_argument("--out", default="results/timing.csv")
    a = p.parse_args()

    nano = dict(s.split("=", 1) for s in a.nano)
    names = a.models or (list(nano) + BASELINES)
    datasets, _ = load_datasets(a.source)
    rows = []
    for d_name, (X, y) in datasets.items():
        tr, te = next(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
        for m in names:
            model = make_model(m, seed=0, checkpoint=nano.get(m))
            time_once(model, X[tr], y[tr], X[te])  # warm-up
            times = [time_once(model, X[tr], y[tr], X[te]) for _ in range(a.repeats)]
            rows.append(dict(dataset=d_name, model=m, median_s=float(np.median(times)),
                             params=n_params(model)))
            print(f"{d_name:32s} {m:30s} {np.median(times):8.4f}s")
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print("\nMedian time per split (s), averaged over datasets:")
    print(df.groupby("model")[["median_s", "params"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
