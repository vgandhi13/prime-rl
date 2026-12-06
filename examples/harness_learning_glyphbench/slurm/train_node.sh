#!/bin/bash
# Proposer RL on GlyphBench with prime-rl on ONE 4-GPU node. GPU layout (indices within the allocation):
#   RL_GPUS      ["0,1"]  the rl launcher takes the first for policy rollouts and the second for the trainer;
#                         the frozen reference proposer (KL penalty) shares the rollout GPU
#   SOLVER_GPUS  ["2 3"]  one frozen Qwen3.5-4B solver replica each
# Called by slurm/train.sbatch and slurm/smoke.sbatch from examples/harness_learning_glyphbench/.
#
# Environment [default]:
#   VARIANT (required: single_step | multistep | smoke)   EXP_NAME [$VARIANT]
#   EXPORT [1]  export the final checkpoint to $GLYPH_MODELS/$EXP_NAME (HF safetensors)
#   BENCH  [0]  before training, play the seed harness on a few games and print timing (slurm/bench.py)
# Extra arguments are passed to `rl` (CLI overrides, e.g. --max-steps 2).
set -euo pipefail
: "${VARIANT:?}"
source slurm/unity_env.sh
load_module uv/latest   # the null harness runs its chat loop as a uv script
EXP_NAME=${EXP_NAME:-$VARIANT}
RL_GPUS=${RL_GPUS:-0,1}
SOLVER_GPUS=${SOLVER_GPUS:-"2 3"}
JOB=${SLURM_JOB_ID:-$$}
VENV=$UV_PROJECT_ENVIRONMENT
export PATH=$VENV/bin:$PATH   # the launchers start vllm-router, torchrun, ... by name
LOGS=$HL_DIR/logs
RUN_DIR=$PRL_OUTPUT_DIR/$EXP_NAME

# node-local scratch: chain state (fcntl locks)
export TMPDIR=/tmp/prl_$JOB
STATE_DIR=$TMPDIR/glyph_harness_rl/state
mkdir -p "$TMPDIR" "$LOGS" "$PRL_OUTPUT_DIR" "$GLYPH_MODELS"
if compgen -G "$STATE_DIR/chain_*.json" > /dev/null || compgen -G "$RUN_DIR/chain_state/chain_*.json" > /dev/null; then
  echo "[node] FATAL: chain state already exists for $EXP_NAME; use a fresh EXP_NAME"; exit 1
fi

echo "[node] job=$JOB host=$(hostname) variant=$VARIANT exp=$EXP_NAME rl GPUs=$RL_GPUS solver GPUs=$SOLVER_GPUS"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
which "$VENV/bin/python"; "$VENV/bin/python" --version
"$VENV/bin/python" -c "import glyphbench, glyph_harness_revision; print('glyphbench', glyphbench.__version__, '| tasks', len(glyphbench.REGISTRY))"

# GPU nodes are shared: another job may hold a port. free_port START [OFFSET...] prints the first port
# from START on that is free together with each port at the given offsets from it.
free_port() {
  "$VENV/bin/python" -I - "$@" <<'PYEOF'
import socket, sys

start, offsets = int(sys.argv[1]), [0, *map(int, sys.argv[2:])]


def free(port):
    with socket.socket() as s:
        # as servers do: a port whose last listener just exited is free again
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("", port))
        except OSError:
            return False
    return True


print(next(p for p in range(start, start + 500) if all(free(p + o) for o in offsets)))
PYEOF
}

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill -- -"$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true; done
  mkdir -p "$RUN_DIR/chain_state" && cp -r "$STATE_DIR"/chain_*.json "$RUN_DIR/chain_state/" 2>/dev/null || true
}
trap cleanup EXIT

# Frozen Qwen3.5-4B servers, from prime-rl's inference entrypoint (router on the port, engine at +100,
# router metrics at +21000): the reference proposer at SVC and one solver replica per solver GPU at
# SVC+1, SVC+2, ... The executor talks to the solver engines directly.
# The block of ports is picked per job, so two runs can share a node.
N_SOLVERS=$(wc -w <<< "$SOLVER_GPUS")
SVC=$(free_port $((20000 + JOB % 70 * 100)) $(seq 1 "$N_SOLVERS") $(seq 100 $((100 + N_SOLVERS))) $(seq 21000 $((21000 + N_SOLVERS))))
REF_LOG=$LOGS/reference_$JOB.log
CUDA_VISIBLE_DEVICES=${RL_GPUS%%,*} setsid "$VENV/bin/inference" @ solver.toml --server.port "$SVC" \
  --vllm.max-model-len 20480 --vllm.gpu-memory-utilization 0.3 > "$REF_LOG" 2>&1 &
PIDS+=($!)
SOLVER_URLS=(); i=0
for gpu in $SOLVER_GPUS; do
  i=$((i + 1))
  CUDA_VISIBLE_DEVICES=$gpu setsid "$VENV/bin/inference" @ solver.toml --server.port $((SVC + i)) \
    > "$LOGS/solver_${i}_$JOB.log" 2>&1 &
  PIDS+=($!)
  SOLVER_URLS+=("http://localhost:$((SVC + i + 100))/v1")
done
export GLYPH_SOLVER_BASE_URL=$(IFS=,; echo "${SOLVER_URLS[*]}")
echo "[node] reference http://localhost:$SVC/v1, solvers $GLYPH_SOLVER_BASE_URL"

up() { curl -sf -o /dev/null "$1/models"; }
all_up() { up "http://localhost:$SVC/v1" && for url in "${SOLVER_URLS[@]}"; do up "$url" || return 1; done; }
for _ in $(seq 1 160); do
  all_up && break
  for pid in "${PIDS[@]}"; do
    kill -0 "$pid" 2>/dev/null || { echo "[node] FATAL: a server died"; tail -n 40 "$REF_LOG" "$LOGS"/solver_*_"$JOB".log; exit 1; }
  done
  sleep 15
done
all_up || { echo "[node] FATAL: servers not ready after 40 min"; tail -n 40 "$REF_LOG" "$LOGS"/solver_*_"$JOB".log; exit 1; }
echo "[node] servers ready at $(date)"

nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 30 > "$LOGS/gpu_$JOB.csv" 2>/dev/null &
PIDS+=($!)
# chain state is node-local; keep a copy next to the run for inspection if the job is cut short
( while sleep 300; do mkdir -p "$RUN_DIR/chain_state"; cp -r "$STATE_DIR"/chain_*.json "$RUN_DIR/chain_state/" 2>/dev/null || true; done ) &
PIDS+=($!)

if [ "${BENCH:-0}" = 1 ]; then
  echo "[node] seed-harness benchmark"
  "$VENV/bin/python" slurm/bench.py --out "$LOGS/bench_$JOB.jsonl" || echo "[node] WARNING: benchmark failed"
fi

INFER_PORT=$(free_port 8000 100 21000)   # policy router; its engine listens at +100, its metrics at +21000
ZMQ_PORT=$(free_port 5555)
NCCL_PORT=$(free_port 29501)
echo "[node] ports: policy $INFER_PORT, rollout transport $ZMQ_PORT, weight broadcast $NCCL_PORT"
T0=$SECONDS
CUDA_VISIBLE_DEVICES=$RL_GPUS "$VENV/bin/rl" @ base.toml @ "$VARIANT.toml" \
  --run.name "$EXP_NAME" --output-dir "$PRL_OUTPUT_DIR" --no-dashboard \
  --inference.server.port "$INFER_PORT" --orchestrator.model.client.base-url "http://localhost:$INFER_PORT/v1" \
  --orchestrator.train.algo.reference.base-url "http://localhost:$SVC/v1" \
  --rollout-transport.type zmq --rollout-transport.port "$ZMQ_PORT" \
  --weight-broadcast.type nccl --weight-broadcast.port "$NCCL_PORT" "$@"
echo "[node] training took $(( (SECONDS - T0) / 60 )) min"
echo "[node] peak GPU memory (MiB) by index:"
awk -F', ' '{gsub(/ MiB/,"",$3); if ($3+0 > m[$2]) m[$2]=$3+0} END{for (i in m) print "  gpu " i ": " m[i]}' "$LOGS/gpu_$JOB.csv" | sort

if [ "${EXPORT:-1}" = 1 ]; then
  FINAL=$(ls -d "$RUN_DIR"/checkpoints/step_* | sort -t_ -k2 -n | tail -1)
  OUT=$GLYPH_MODELS/$EXP_NAME
  echo "[node] exporting $FINAL -> $OUT"
  ( cd "$PRL_ROOT" && "$VENV/bin/python" tools/convert_dcp_to_bf16.py "$FINAL" "$OUT" )
fi
echo "[node] TRAIN DONE $EXP_NAME at $(date)"
