#!/bin/bash
#SBATCH --job-name=glyph-train
#SBATCH --account=pi_sniekum_umass_edu
#SBATCH --partition=superpod-a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out
# Proposer RL on GlyphBench on one 4-GPU node (1 trainer, 1 rollout + reference, 2 solver replicas), then
# export of the final checkpoint. Submit from examples/harness_learning_glyphbench/:
#   sbatch --job-name=glyph-single_step --export=ALL,VARIANT=single_step slurm/train.sbatch
#   sbatch --job-name=glyph-multistep   --export=ALL,VARIANT=multistep   slurm/train.sbatch
# 256G: four vLLM servers, the trainer's CPU-offloaded optimizer state and the executor subprocesses share the node.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
hostname; date
bash slurm/train_node.sh "$@"
