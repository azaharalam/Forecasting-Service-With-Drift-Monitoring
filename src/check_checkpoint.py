"""
Sanity check for a pre-trained checkpoint - run this before the experiments.

    python src/check_checkpoint.py checkpoints/ours.pt

Reports the loss at the start and end of pre-training and tests the model on
breast cancer (5 features / 150 training rows, i.e. inside the pre-training
range, and all 30 features). A collapsed model predicts the same probability
for every row: ROC AUC ~0.5 and accuracy = majority-class share.
"""

import sys

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from models import NanoTabPFN


def main(path):
    ckpt = torch.load(path, map_location="cpu")
    losses = np.array(ckpt["losses"])
    n = max(1, len(losses) // 20)
    print(f"{path}: {len(losses)} steps | loss first {losses[:n].mean():.3f} -> last {losses[-n:].mean():.3f}"
          f"  (0.693 = random guessing)")

    X, y = load_breast_cancer(return_X_y=True)
    clf = NanoTabPFN(path)
    ok = True
    for label, Xs, n_train in [("5 features, 150 train rows", X[:, :5], 150),
                               ("30 features, 284 train rows", X, 284)]:
        Xtr, Xte, ytr, yte = train_test_split(Xs, y, train_size=n_train, stratify=y, random_state=0)
        p = clf.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        auc, acc = roc_auc_score(yte, p), accuracy_score(yte, p > 0.5)
        print(f"  breast cancer, {label}: ROC AUC {auc:.3f} | accuracy {acc:.3f} "
              f"| spread of predictions (std) {p.std():.3f}")
        ok &= p.std() > 0.01 and auc > 0.6
    print("RESULT:", "OK" if ok else "PROBLEM - model looks collapsed or untrained; re-run pretrain.py")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "checkpoints/ours.pt")
