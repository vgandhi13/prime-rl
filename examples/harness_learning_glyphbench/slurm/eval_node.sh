#!/bin/bash
# Test-time adaptation on held-out games (glyph_harness_revision.evolve) on ONE 4-GPU node.
# GPU layout (indices within the allocation): PROPOSER_GPU [0] the proposer under test,
# SOLVER_GPUS ["1 2 3"] one frozen Qwen3.5-4B solver replica each.
# Called by slurm/eval.sbatch from examples/harness_learning_glyphbench/.
#   bash slurm/eval_node.sh base=BASE single_step=single_step multistep=multistep
# Each argument is TAG=MODEL: BASE is Qwen/Qwen3.5-4B, anything else a directory under $GLYPH_MODELS
# (an exported checkpoint) or an absolute path. The proposers are evaluated one after the other.
#
# Environment [default]:
#   TASKS   [heldout24_tasks.txt]      one GlyphBench task id per line
#   RESULTS [$GLYPH_WS/results/evolve] results go to $RESULTS/<tasks file name>/<TAG>
#   EXTRA   []                         arguments of evolve, e.g. "--rounds 5 --parallel 2"
set -euo pipefail
source slurm/unity_env.sh
PROPOSER_GPU=${PROPOSER_GPU:-0}
SOLVER_GPUS=${SOLVER_GPUS:-"1 2 3"}
TASKS=${TASKS:-heldout24_tasks.txt}
RESULTS=${RESULTS:-$GLYPH_WS/results/evolve}/$(basename "$TASKS" .txt)
JOB=${SLURM_JOB_ID:-$$}
VENV=$UV_PROJECT_ENVIRONMENT
export PATH=$VENV/bin:$PATH   # the inference launcher starts vllm-router by name
LOGS=$HL_DIR/logs
export TMPDIR=/tmp/prl_$JOB
mkdir -p "$TMPDIR" "$LOGS" "$RESULTS"
[ $# -gt 0 ] || { echo "usage: eval_node.sh TAG=MODEL ..."; exit 1; }

echo "[node] job=$JOB host=$(hostname) tasks=$TASKS results=$RESULTS specs=$*"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
which "$VENV/bin/python"; "$VENV/bin/python" --version

# GPU nodes are shared: another job may hold a port. A server takes its port, +100 (engine) and
# +21000 (router metrics); the proposer is at SVC and the solver replicas at SVC+1, SVC+2, ...
in_use() { (exec 3<>/dev/tcp/127.0.0.1/"$1") 2>/dev/null; }
N_SOLVERS=$(wc -w <<< "$SOLVER_GPUS")
for k in $(seq 0 69); do
  SVC=$(( 20000 + (JOB + k) % 70 * 100 + 50 ))   # training jobs start their search at +0 of the same block
  busy=0
  for i in $(seq 0 "$N_SOLVERS"); do
    for p in $((SVC + i)) $((SVC + i + 100)) $((SVC + i + 21000)); do in_use "$p" && { busy=1; break 2; }; done
  done
  [ $busy = 0 ] && break
done
[ $busy = 0 ] || { echo "[node] FATAL: no free port block"; exit 1; }

PIDS=()
stop() { kill -- -"$1" 2>/dev/null || kill "$1" 2>/dev/null || true; }
trap 'for pid in "${PIDS[@]}"; do stop "$pid"; done' EXIT
up() { curl -sf -o /dev/null "$1/models"; }
# wait_up PID URL...: until every URL answers; fails when the process PID is gone or after 40 min
wait_up() {
  local pid=$1; shift
  for _ in $(seq 1 160); do
    local ok=1; for url in "$@"; do up "$url" || ok=0; done
    [ $ok = 1 ] && return 0
    kill -0 "$pid" 2>/dev/null || return 1
    sleep 15
  done
  return 1
}

SOLVER_URLS=(); i=0
for gpu in $SOLVER_GPUS; do
  i=$((i + 1))
  CUDA_VISIBLE_DEVICES=$gpu setsid "$VENV/bin/inference" @ solver.toml --server.port $((SVC + i)) \
    > "$LOGS/eval_solver_${i}_$JOB.log" 2>&1 &
  PIDS+=($!)
  SOLVER_URLS+=("http://localhost:$((SVC + i + 100))/v1")
done
export GLYPH_SOLVER_BASE_URL=$(IFS=,; echo "${SOLVER_URLS[*]}")
wait_up "${PIDS[0]}" "${SOLVER_URLS[@]}" || { echo "[node] FATAL: solver servers not ready"; tail -n 40 "$LOGS"/eval_solver_*_"$JOB".log; exit 1; }
echo "[node] solvers ready at $(date): $GLYPH_SOLVER_BASE_URL"

export PROPOSER_URL=http://localhost:$SVC/v1
FAILED=0
for spec in "$@"; do
  tag=${spec%%=*}; model=${spec#*=}
  case $model in BASE) model=Qwen/Qwen3.5-4B ;; /*) ;; *) model=$GLYPH_MODELS/$model ;; esac
  [ "$model" = Qwen/Qwen3.5-4B ] || [ -f "$model/config.json" ] || { echo "[node] SKIP $tag: no model at $model"; FAILED=1; continue; }
  echo "[node] === $tag: $model ==="
  T0=$SECONDS
  CUDA_VISIBLE_DEVICES=$PROPOSER_GPU setsid "$VENV/bin/inference" @ solver.toml --server.port "$SVC" \
    --vllm.model "$model" --vllm.max-model-len 20480 > "$LOGS/eval_proposer_${tag}_$JOB.log" 2>&1 &
  PROPOSER_PID=$!; PIDS+=("$PROPOSER_PID")
  if wait_up "$PROPOSER_PID" "$PROPOSER_URL"; then
    export PROPOSER_MODEL=$(curl -sf "$PROPOSER_URL/models" | "$VENV/bin/python" -c "import json, sys; print(json.load(sys.stdin)['data'][0]['id'])")
    "$VENV/bin/python" -m glyph_harness_revision.evolve --tasks "$TASKS" --out "$RESULTS/$tag" ${EXTRA:-} \
      || { echo "[node] FAILED $tag"; FAILED=1; }
  else
    echo "[node] FAILED $tag: proposer server not ready"; tail -n 40 "$LOGS/eval_proposer_${tag}_$JOB.log"; FAILED=1
  fi
  stop "$PROPOSER_PID"
  for _ in $(seq 1 24); do in_use "$SVC" || break; sleep 5; done   # the next proposer reuses the port and the GPU
  echo "[node] $tag took $(( (SECONDS - T0) / 60 )) min"
done
[ $FAILED = 0 ] || { echo "[node] EVAL INCOMPLETE at $(date)"; exit 1; }
echo "[node] EVAL DONE at $(date)"
