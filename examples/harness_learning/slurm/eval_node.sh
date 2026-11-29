#!/bin/bash
# Evaluation on ONE 4-GPU node through the QA scripts' run_eval.sh (GPU 0: proposer, GPUs 1-3: solver replicas).
# Called by slurm/eval.sbatch from examples/harness_learning/.
#   bash slurm/eval_node.sh base=BASE single_step=models/prl_single_step multistep=models/prl_multistep
# Each argument is TAG=MODEL_DIR, relative to $QA_ROOT; the literal BASE stands for the local Qwen/Qwen3-4B snapshot.
# Environment: PROTOCOL, DATASETS, EXTRA, RESULTS as in run_eval.sh.
set -euo pipefail
source slurm/unity_env.sh
JOB=${SLURM_JOB_ID:-$$}
export TMPDIR=/tmp/prl_$JOB
export LOGS=$HL_DIR/logs
mkdir -p "$TMPDIR" "$LOGS"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
export PYTHON=$SERVE_ENV/bin/python VLLM=$SERVE_ENV/bin/vllm
export SOLVER_MODEL_DIR=$("$PYTHON" -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-8B'))")
BASE_DIR=$("$PYTHON" -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-4B'))")
export CACHE_ROOT=$TMPDIR/retriever_cache
# Per-job ports, so two eval jobs, or an eval job and a training job, can share an 8-GPU node. A block of 10 ports
# in 20000-27999 chosen from the job id (clear of training's fixed 8001-8011 and its picked 5555+, 8000+, 29000+);
# the next block is tried while any port in it is taken. run_eval.sh checks them again before starting servers.
in_use() { (exec 3<>/dev/tcp/127.0.0.1/$1) 2>/dev/null; }
for k in $(seq 0 799); do
  B=$(( 20000 + ((JOB + k) % 800) * 10 ))
  busy=0; for p in $(seq $B $((B + 5))); do in_use $p && { busy=1; break; }; done
  [ $busy = 0 ] && break
done
[ $busy = 0 ] || { echo "[node] FAILED: no free port block in 20000-27999"; exit 1; }
export PROPOSER_PORT=$B RETRIEVER_PORT=$((B + 1)) SOLVER_PORT=$((B + 2))
trap 'rm -rf "$TMPDIR/retriever_cache"' EXIT

SPECS=()
for s in "$@"; do
  [ "${s#*=}" = BASE ] && s="${s%%=*}=$BASE_DIR"
  SPECS+=("$s")
done
echo "[node] job=$JOB host=$(hostname) protocol=${PROTOCOL:-evolve} datasets=${DATASETS:-all} specs=${SPECS[*]}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
which "$PYTHON"; "$PYTHON" --version
T0=$SECONDS
bash "$QA_ROOT/scripts/run_eval.sh" "${SPECS[@]}"
echo "[node] EVAL DONE in $(( (SECONDS - T0) / 60 )) min at $(date)"
