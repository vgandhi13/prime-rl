#!/bin/bash
#SBATCH --job-name=prl-eval
#SBATCH --account=pi_sniekum_umass_edu
#SBATCH --partition=superpod-a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
# Evaluation on one 4-GPU node (1 proposer GPU + 3 solver replicas). Submit from examples/harness_learning/:
#   sbatch slurm/eval.sbatch base=BASE                               # ten rounds on the three benchmarks
#   sbatch slurm/eval.sbatch single_step=models/prl_single_step
#   sbatch --job-name=prl-eval-1step --export=ALL,PROTOCOL=single_step,EXTRA="--n 20 --skip-screen" \
#       slurm/eval.sbatch single_step=models/prl_single_step multistep=models/prl_multistep
# Finished (dataset, TAG) pairs are skipped, so an interrupted job can be resubmitted as is.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
hostname; date
bash slurm/eval_node.sh "$@"
