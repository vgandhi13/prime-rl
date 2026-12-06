#!/bin/bash
#SBATCH --job-name=glyph-smoke
#SBATCH --account=pi_sniekum_umass_edu
#SBATCH --partition=superpod-a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# End-to-end smoke test on one 4-GPU node: a seed-harness benchmark against the solver replicas, then
# smoke.toml (2 updates of 4 rows x 8 candidates, the second one on committed parents), a checkpoint and
# its export. Writes to $PRL_OUTPUT_DIR/smoke_<job> and $GLYPH_MODELS/smoke_<job>.
# Submit from examples/harness_learning_glyphbench/:  sbatch slurm/smoke.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
hostname; date
VARIANT=smoke EXP_NAME=smoke_$SLURM_JOB_ID BENCH=${BENCH:-1} bash slurm/train_node.sh "$@"
echo "SMOKE DONE"
