"""
All compared models behind one interface: fit(X, y) and predict_proba(X).

  nanoTabPFN (ours)   our reimplementation, loaded from a checkpoint
  TabPFN v2           released SOTA model (Hollmann et al., Nature 2025)
  CatBoost            SOTA gradient-boosted trees
  Random Forest       classical tree ensemble
  Logistic Regression linear baseline
All baselines use default hyperparameters.
"""

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import NanoTabPFNClassifier, NanoTabPFNModel


class NanoTabPFN:
    """Wraps our checkpoint in the same interface as the other models."""

    def __init__(self, checkpoint, device="cpu"):
        ckpt = torch.load(checkpoint, map_location=device)
        model = NanoTabPFNModel(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.clf = NanoTabPFNClassifier(model, device)

    def fit(self, X, y):
        self.clf.fit(np.asarray(X, np.float32), np.asarray(y, np.int64))
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(np.asarray(X, np.float32))


def make_model(name, seed=0, checkpoint=None, threads=None):
    if name.startswith("nanoTabPFN"):
        return NanoTabPFN(checkpoint)
    if name == "TabPFN v2":
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(device="cpu", random_state=seed)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=seed, verbose=0, thread_count=threads or -1,
                                  allow_writing_files=False)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=seed, n_jobs=threads or -1)
    if name == "Logistic Regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    raise ValueError(f"unknown model {name}")


BASELINES = ["TabPFN v2", "CatBoost", "Random Forest", "Logistic Regression"]
