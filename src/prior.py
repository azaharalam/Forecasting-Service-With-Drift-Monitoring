"""
Our own synthetic prior (step 1 of the TabPFN method), written for this project.

nanoTabPFN only ships a pre-generated data file; this script generates such a
file ourselves, following the idea of the TabPFN prior (Hollmann et al., 2025):
every synthetic dataset comes from a randomly sampled generating process.
Half of the datasets use each of two priors (like the first TabPFN, which
mixed a neural-network prior and an SCM prior):

  (a) function prior: features are random root causes, the target is a
      random sparse neural network of the features plus noise
  (b) causal-graph prior: a small random network (structural causal model);
      features are nodes of early layers, the target is a node of the last layer

  then: binarise the target at a random quantile (binary classification),
  flip a few labels (label noise), and warp some features (cube / exp /
  rounding) so they look more like real-world columns.

Output uses the same HDF5 format as nanoTabPFN's prior dump, so pretrain.py
can train on either file.

    python src/prior.py --n 100000 --out data/our_prior.h5
"""

import argparse
import time

import h5py
import numpy as np

ACTIVATIONS = [np.tanh, lambda x: np.maximum(x, 0), np.sin,
               lambda x: x, lambda x: np.abs(x), lambda x: 1 / (1 + np.exp(-x))]


def random_mlp(rng, h, depth, width, act, noise):
    """Propagate h through a random sparse network; return the list of layer outputs."""
    layers = []
    for _ in range(depth):
        w = rng.normal(size=(h.shape[1], width)) / np.sqrt(h.shape[1])
        w *= rng.random(w.shape) < rng.uniform(0.5, 1.0)  # sparse edges = causal graph
        h = act(h @ w) + noise * rng.normal(size=(h.shape[0], width))
        layers.append(h)
    return layers


def sample_dataset(rng, max_rows, max_features):
    n_feat = int(rng.integers(1, max_features + 1))
    act = ACTIVATIONS[rng.integers(len(ACTIVATIONS))]
    noise = rng.uniform(0.0, 0.2)

    if rng.random() < 0.5:
        # (a) function prior: features are root causes, target = random network(features)
        if rng.random() < 0.5:
            X = rng.normal(size=(max_rows, n_feat))
        else:
            X = rng.uniform(-2, 2, size=(max_rows, n_feat))
        if rng.random() < 0.5:  # correlated features
            X = X @ (np.eye(n_feat) + 0.5 * rng.normal(size=(n_feat, n_feat)))
        depth, width = int(rng.integers(1, 4)), int(rng.integers(4, 17))
        t = random_mlp(rng, X, depth, width, act, noise)[-1] @ rng.normal(size=width)
    else:
        # (b) causal-graph prior: features and target are nodes of one small random network;
        #     the target comes from the last layer, features from earlier layers
        width = n_feat + int(rng.integers(1, 4))
        depth = int(rng.integers(2, 4))
        roots = rng.normal(size=(max_rows, width))
        layers = random_mlp(rng, roots, depth, width, act, noise)
        early = np.concatenate([roots] + layers[:-1], axis=1)
        early = early[:, early.std(axis=0) > 1e-6]
        if early.shape[1] < n_feat:
            return None
        X = early[:, rng.choice(early.shape[1], n_feat, replace=False)]
        t = layers[-1][:, rng.integers(width)]
    if t.std() < 1e-6:
        return None

    # binary target at a random quantile; random label flip noise
    y = (t > np.quantile(t, rng.uniform(0.25, 0.75))).astype(np.float32)
    flip = rng.random(max_rows) < rng.uniform(0, 0.05)
    y[flip] = 1 - y[flip]

    # feature warping so features are not all Gaussian-looking
    for j in range(n_feat):
        r = rng.random()
        if r < 0.15:
            X[:, j] = X[:, j] ** 3
        elif r < 0.25:
            X[:, j] = np.exp(np.clip(X[:, j], -5, 5))
        elif r < 0.35:
            X[:, j] = np.round(X[:, j] * rng.integers(1, 4))  # discrete feature
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    return X.astype(np.float32), y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100000, help="number of synthetic datasets")
    p.add_argument("--max-rows", type=int, default=150)
    p.add_argument("--max-features", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/our_prior.h5")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    X = np.zeros((a.n, a.max_rows, a.max_features), np.float32)
    Y = np.zeros((a.n, a.max_rows), np.float32)
    nf = np.zeros(a.n, np.int64)
    split = np.zeros(a.n, np.int64)
    start, i = time.time(), 0
    while i < a.n:
        d = sample_dataset(rng, a.max_rows, a.max_features)
        if d is None:
            continue
        x, y = d
        s = int(rng.integers(a.max_rows // 5, a.max_rows - a.max_rows // 5))
        if y[:s].min() == y[:s].max():  # need both classes in the training part
            continue
        X[i, :, :x.shape[1]], Y[i], nf[i], split[i] = x, y, x.shape[1], s
        i += 1
        if i % 20000 == 0:
            print(f"{i}/{a.n} datasets ({time.time() - start:.0f}s)")

    with h5py.File(a.out, "w") as f:
        f["X"], f["y"] = X, Y
        f["num_features"] = nf
        f["num_datapoints"] = np.full(a.n, a.max_rows)
        f["single_eval_pos"] = split
        f["max_num_classes"] = np.array([2])
    print(f"Saved {a.n} datasets to {a.out} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
