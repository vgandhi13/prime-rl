#!/bin/bash
#SBATCH --job-name=prl-train
#SBATCH --account=pi_sniekum_umass_edu
#SBATCH --partition=superpod-a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# Proposer RL on one 4-GPU node (1 trainer, 1 rollout + reference, 2 solver replicas), then export of
# the final checkpoint. Submit from examples/harness_learning/:
#   sbatch --job-name=prl-single_step --export=ALL,VARIANT=single_step slurm/train.sbatch
#   sbatch --job-name=prl-multistep   --export=ALL,VARIANT=multistep   slurm/train.sbatch
# 400G: two vLLM solver replicas, the policy and reference servers, the 5.23M-passage BM25 index, the
# trainer's CPU-offloaded optimizer state and the executor subprocesses share the node.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
hostname; date
bash slurm/train_node.sh "$@"
