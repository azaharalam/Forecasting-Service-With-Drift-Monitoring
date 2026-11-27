"""
Main experiment: every model on every dataset, 5 cross-validation folds,
and 3 training-set sizes (25 %, 50 %, 100 % of the training fold).

    python src/run_experiments.py --nano "nanoTabPFN (our prior)=checkpoints/ours.pt" \
                                  --nano "nanoTabPFN (original prior)=checkpoints/nanotabpfn.pt"
    python src/run_experiments.py --source offline ...    # code test without internet
    python src/run_experiments.py --models CatBoost ...   # run only some models

Writes one row per (dataset, fold, training fraction, model) to
results/results.csv. Finished rows are skipped on re-run, so the script can be
stopped (Ctrl+C) and continued later.
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from datasets import load_datasets
from models import BASELINES, make_model

KEY = ["dataset", "fold", "fraction", "model"]


def subsample_train(X, y, fraction, seed):
    if fraction >= 1.0:
        return X, y
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=fraction, stratify=y, random_state=seed)
    return X_sub, y_sub


def evaluate(model, X_tr, y_tr, X_te, y_te):
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    t1 = time.perf_counter()
    proba = model.predict_proba(X_te)[:, 1]
    t2 = time.perf_counter()
    return dict(roc_auc=roc_auc_score(y_te, proba),
                accuracy=accuracy_score(y_te, (proba >= 0.5).astype(int)),
                log_loss=log_loss(y_te, np.clip(proba, 1e-7, 1 - 1e-7), labels=[0, 1]),
                fit_s=t1 - t0, predict_s=t2 - t1, total_s=t2 - t0,
                n_train=len(y_tr), n_test=len(y_te))


def hardware_info():
    return dict(platform=platform.platform(), processor=platform.processor(),
                cpu_count=os.cpu_count(), torch_threads=torch.get_num_threads(),
                python=platform.python_version(), torch=torch.__version__)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="openml", choices=["openml", "offline"])
    p.add_argument("--nano", action="append", default=[],
                   help='"name=checkpoint_path"; can be given several times')
    p.add_argument("--models", nargs="*", default=None,
                   help="subset of models to run (default: all)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    p.add_argument("--out", default="results/results.csv")
    a = p.parse_args()

    nano = dict(s.split("=", 1) for s in a.nano)
    names = a.models or (list(nano) + BASELINES)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "hardware.json").write_text(json.dumps(hardware_info(), indent=2))

    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[KEY].astype(str).values))

    datasets, info = load_datasets(a.source)
    info.to_csv(out.parent / "datasets.csv", index=False)
    print(f"{len(datasets)} datasets | models: {names} | folds: {a.folds} | fractions: {a.fractions}")

    for d_name, (X, y) in datasets.items():
        skf = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=0)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            for frac in a.fractions:
                X_tr, y_tr = subsample_train(X[tr], y[tr], frac, seed=fold)
                for m in names:
                    if (d_name, str(fold), str(frac), m) in done:
                        continue
                    try:
                        model = make_model(m, seed=fold, checkpoint=nano.get(m))
                        r = evaluate(model, X_tr, y_tr, X[te], y[te])
                    except Exception as e:
                        print(f"[error] {d_name} fold {fold} {frac} {m}: {e}")
                        continue
                    row = dict(dataset=d_name, fold=fold, fraction=frac, model=m, **r)
                    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
                    print(f"{d_name:28s} fold {fold} frac {frac:4.2f} {m:30s} "
                          f"AUC {r['roc_auc']:.3f}  acc {r['accuracy']:.3f}  {r['total_s']:6.2f}s")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
