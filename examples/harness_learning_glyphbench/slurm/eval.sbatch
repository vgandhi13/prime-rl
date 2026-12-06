#!/bin/bash
#SBATCH --job-name=glyph-eval
#SBATCH --account=pi_sniekum_umass_edu
#SBATCH --partition=superpod-a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
# Test-time adaptation on the held-out games on one 4-GPU node (1 proposer GPU + 3 solver replicas).
# Submit from examples/harness_learning_glyphbench/:
#   sbatch slurm/eval.sbatch base=BASE
#   sbatch slurm/eval.sbatch single_step=single_step multistep=multistep     # names under $GLYPH_MODELS
#   sbatch --export=ALL,EXTRA="--rounds 5" slurm/eval.sbatch base=BASE
# Finished games are skipped and unfinished ones resume, so an interrupted job can be resubmitted as is.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
hostname; date
bash slurm/eval_node.sh "$@"
