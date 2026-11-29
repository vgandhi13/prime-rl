#!/bin/bash
#SBATCH --job-name=prl-smoke
#SBATCH --account=pi_sniekum_umass_edu
#SBATCH --partition=superpod-a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# End-to-end smoke test on one 4-GPU node: 2 updates of Multistep RL (4 rows x 8 candidates each),
# a checkpoint, and its export. Writes to $PRL_OUTPUT_DIR/smoke_<job> and $QA_ROOT/models/prl_smoke_<job>.
# Submit from examples/harness_learning/:  sbatch slurm/smoke.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
hostname; date
VARIANT=multistep EXP_NAME=smoke_$SLURM_JOB_ID bash slurm/train_node.sh --max-steps 2 --ckpt.interval 2 "$@"
echo "SMOKE DONE"
