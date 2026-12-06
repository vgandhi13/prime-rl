#!/bin/bash
#SBATCH --job-name=gb-multi100
#SBATCH --partition=superpod-a100
#SBATCH --gres=gpu:a100:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/%x-%j.out
#
# GlyphBench 100-task multitask run, Qwen3.5-4B, paper Table 4 settings
# (group 32, batch 1024, lr 5e-6, 4,096 action tokens, seq 65,536, ipo + kl_tau).
# 1 GPU trainer + 3 GPU vLLM. Submit from the repo root: sbatch <this file>
#
# Set before submitting (defaults shown for REPO only):
#   ENVDIR  virtualenv with prime-rl installed (editable, from this checkout)
#   OUT     writable directory for runs/ (use scratch)
#   HF_HOME cache that already holds Qwen/Qwen3.5-4B (compute nodes run offline)
set -euo pipefail
REPO="${REPO:-$PWD}"
: "${ENVDIR:?set ENVDIR to the prime-rl virtualenv}"
: "${OUT:?set OUT to a writable scratch directory}"
: "${HF_HOME:?set HF_HOME to a cache containing Qwen/Qwen3.5-4B}"
export HF_HOME HF_HUB_CACHE="$HF_HOME/hub"
export PYTHONPATH="$REPO/environments/glyphbench/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
hostname; date; module list 2>&1 || true
source "$ENVDIR/bin/activate"
which python; python --version
cd "$REPO"
mkdir -p "$OUT/runs" logs
CFG="$OUT/multi100_g32_b1024.toml"
sed -e "s#@REPO@#$REPO#g" -e "s#@OUT@#$OUT#g" \
  environments/glyphbench/configs/rl/qwen35-4b-glyphbench/multi100_g32_b1024.toml > "$CFG"
rl @ "$CFG"
