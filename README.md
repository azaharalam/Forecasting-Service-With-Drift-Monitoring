# Forecasting Service With Drift Monitoring

Course project for the fourth-year AI course, University of Toledo.

## Overview

A forecasting service that serves model predictions and monitors incoming data and model performance for drift.

_TODO: add the problem statement, dataset, and goals._

## Team

- _TODO: names_

## Repository Structure

```
data/         Datasets (not tracked in git)
notebooks/    Exploration and experiments
src/          Source code
tests/        Tests
docs/         Reports, proposal, and figures
```

## Setup

_TODO: add environment and installation steps._

## Usage

_TODO: add how to train, serve, and run drift monitoring._

## Status

Initial repository setup. No code yet.

## Code (final project)

Based on nanoTabPFN (Pfefferle et al., 2025, https://github.com/automl/nanoTabPFN,
Apache 2.0; see `LICENSE-nanoTabPFN`), extended with our own synthetic prior,
a fixed training recipe, SOTA baselines and the full evaluation.

| File | What it does |
|---|---|
| `src/model.py` | Transformer (attention across features and across rows) + classifier. Unmodified from nanoTabPFN. |
| `src/train.py` | Pre-training loop + prior-data loader (adapted: warm-up, loss history). |
| `src/prior.py` | **Ours.** Synthetic prior: generates random causal-model / random-network datasets. |
| `src/pretrain.py` | Pre-trains a model on a prior file and saves a checkpoint. |
| `src/check_checkpoint.py` | Sanity check of a checkpoint (detects collapsed training). |
| `src/datasets.py` | Benchmark datasets (same selection rule as the nanoTabPFN paper). |
| `src/models.py` | nanoTabPFN, TabPFN v2, CatBoost, Random Forest, Logistic Regression. |
| `src/run_experiments.py` | 5-fold CV x training sizes 25/50/100 % x all models -> `results/results.csv`. |
| `src/time_models.py` | Clean runtime measurement (median of 5 runs) for Fig. 5. |
| `src/make_figures.py` | Paper figures (Fig. 3-5) and LaTeX tables (Table I-II). |
| `src/demo.py` | Midterm live demo. |

### Setup
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
mkdir -p data
curl -L -o data/300k_150x5_2.h5 "https://ndownloader.figshare.com/files/58932628?private_link=63fc1ada93e42e388e63"
```

### Run everything (from the repo root)
```
bash run_all.sh
```
or step by step:
```
python src/prior.py --out data/our_prior.h5                                    # ~1 min
python src/pretrain.py --data data/our_prior.h5 --out checkpoints/ours.pt      # ~40-60 min on CPU
python src/pretrain.py --data data/300k_150x5_2.h5 --out checkpoints/original.pt
python src/check_checkpoint.py checkpoints/ours.pt                             # must print OK
python src/check_checkpoint.py checkpoints/original.pt
python src/run_experiments.py --nano "nanoTabPFN (our prior)=checkpoints/ours.pt" \
                              --nano "nanoTabPFN (original prior)=checkpoints/original.pt"
python src/time_models.py --nano "nanoTabPFN (our prior)=checkpoints/ours.pt" \\
                           --nano "nanoTabPFN (original prior)=checkpoints/original.pt"
python src/make_figures.py --ckpt "Our prior=checkpoints/ours.pt" \
                           --ckpt "Original prior=checkpoints/original.pt"
```
Results, figures and tables are written to `results/`.

Note: the original nanoTabPFN learning rate (4e-3, no warm-up) collapsed to a constant
50/50 prediction in our CPU runs. We use lr 1e-3 with 100 warm-up steps.
