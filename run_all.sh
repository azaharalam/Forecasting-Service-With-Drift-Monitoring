#!/usr/bin/env bash
# Full pipeline: prior -> pre-training (two priors) -> checks -> experiments -> figures
set -e
python src/prior.py --out data/our_prior.h5
python src/pretrain.py --data data/our_prior.h5 --out checkpoints/ours.pt
python src/pretrain.py --data data/300k_150x5_2.h5 --out checkpoints/original.pt
python src/check_checkpoint.py checkpoints/ours.pt
python src/check_checkpoint.py checkpoints/original.pt
python src/run_experiments.py --nano "nanoTabPFN (our prior)=checkpoints/ours.pt" \
                              --nano "nanoTabPFN (original prior)=checkpoints/original.pt"
python src/time_models.py --nano "nanoTabPFN (our prior)=checkpoints/ours.pt" \
                           --nano "nanoTabPFN (original prior)=checkpoints/original.pt"
python src/make_figures.py --ckpt "Our prior=checkpoints/ours.pt" \
                           --ckpt "Original prior=checkpoints/original.pt"
