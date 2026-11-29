#!/bin/bash
# Proposer RL with prime-rl on ONE 4-GPU node. GPU layout (indices within the allocation):
#   RL_GPUS      ["0,1"]  the rl launcher takes the first for policy rollouts and the second for the trainer;
#                         the frozen reference proposer (KL penalty) shares the rollout GPU
#   SOLVER_GPUS  ["2 3"]  one Qwen3-8B solver replica each; the BM25 retriever runs on CPU
# Called by slurm/train.sbatch and slurm/smoke.sbatch from examples/harness_learning/.
#
# Environment [default]:
#   VARIANT (required: single_step | multistep)   EXP_NAME [$VARIANT]
#   EXPORT [1]  export the final checkpoint to $QA_ROOT/models/prl_$EXP_NAME (HF safetensors)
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

# node-local scratch: chain state (fcntl locks), retriever query cache
export TMPDIR=/tmp/prl_$JOB
STATE_DIR=$TMPDIR/harness_rl/state
mkdir -p "$TMPDIR" "$LOGS"
export HF_HUB_OFFLINE=1
if compgen -G "$STATE_DIR/chain_*.json" > /dev/null || compgen -G "$RUN_DIR/chain_state/chain_*.json" > /dev/null; then
  echo "[node] FATAL: chain state already exists for $EXP_NAME; use a fresh EXP_NAME"; exit 1
fi

SOLVER_DIR=$("$SERVE_ENV/bin/python" -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-8B'))")
echo "[node] job=$JOB host=$(hostname) variant=$VARIANT exp=$EXP_NAME rl GPUs=$RL_GPUS solver GPUs=$SOLVER_GPUS"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
which "$VENV/bin/python"; "$VENV/bin/python" --version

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
# The solver, retriever and reference ports are fixed in the run config, so they must be free here:
# a taken one would mean talking to somebody else's server.
for port in 8001 8002 8010 8011; do
  for _ in $(seq 1 12); do [ "$(free_port $port)" = "$port" ] && break; sleep 10; done   # a job that just ended here may still be exiting
  [ "$(free_port $port)" = "$port" ] || { echo "[node] FATAL: port $port is in use on $(hostname)"; exit 1; }
done

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill -- -"$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true; done
  mkdir -p "$RUN_DIR/chain_state" && cp -r "$STATE_DIR"/chain_*.json "$RUN_DIR/chain_state/" 2>/dev/null || true
  rm -rf "$TMPDIR/retriever_cache"
}
trap cleanup EXIT

# solver replicas (ports 8010+) and retriever (8001), from the serving environment
SVC_LOG=$LOGS/services_$JOB.log
# VLLM_USE_FLASHINFER_SAMPLER=0: vLLM 0.26 would JIT-compile FlashInfer's sampler, which needs nvcc on the node
SOLVER_MODEL_DIR=$SOLVER_DIR SOLVER_GPUS="$SOLVER_GPUS" PYTHON=$SERVE_ENV/bin/python VLLM=$SERVE_ENV/bin/vllm \
  LOGS=$LOGS RETRIEVER_CACHE_DIR=$TMPDIR/retriever_cache/hotpot VLLM_USE_FLASHINFER_SAMPLER=0 \
  setsid bash "$QA_ROOT/scripts/start_services.sh" > "$SVC_LOG" 2>&1 &
PIDS+=($!)
# frozen reference proposer for the KL penalty: prime-rl's inference server (prompt-logprob scoring)
REF_LOG=$LOGS/reference_$JOB.log
CUDA_VISIBLE_DEVICES=${RL_GPUS%%,*} setsid "$VENV/bin/inference" --vllm.model Qwen/Qwen3-4B --server.port 8002 \
  --vllm.max-model-len 18432 --vllm.gpu-memory-utilization 0.3 > "$REF_LOG" 2>&1 &
PIDS+=($!)

up() { curl -sf -o /dev/null "$1"; }
for _ in $(seq 1 240); do
  grep -q "ALL READY" "$SVC_LOG" 2>/dev/null && up http://localhost:8002/v1/models && break
  for pid in "${PIDS[@]}"; do
    kill -0 "$pid" 2>/dev/null || { echo "[node] FATAL: a service died"; tail -n 30 "$SVC_LOG" "$REF_LOG"; exit 1; }
  done
  # the service launcher waits for its solvers forever, so catch a replica that failed to start
  if grep -l "Engine core initialization failed" "$LOGS"/solver_*_"$JOB".log 2>/dev/null; then
    echo "[node] FATAL: a solver replica failed to start"; grep -h "Error" "$LOGS"/solver_*_"$JOB".log | tail -n 5; exit 1
  fi
  sleep 15
done
grep -q "ALL READY" "$SVC_LOG" && up http://localhost:8002/v1/models \
  || { echo "[node] FATAL: services not ready after 60 min"; tail -n 30 "$SVC_LOG" "$REF_LOG"; exit 1; }
echo "[node] services ready at $(date)"

nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 30 > "$LOGS/gpu_$JOB.csv" 2>/dev/null &
PIDS+=($!)
# chain state is node-local; keep a copy next to the run for inspection if the job is cut short
( while sleep 300; do mkdir -p "$RUN_DIR/chain_state"; cp -r "$STATE_DIR"/chain_*.json "$RUN_DIR/chain_state/" 2>/dev/null || true; done ) &
PIDS+=($!)

INFER_PORT=$(free_port 8000 100 21000)   # policy router; its engine listens at +100, its metrics at +21000
ZMQ_PORT=$(free_port 5555)
NCCL_PORT=$(free_port 29501)
echo "[node] ports: policy $INFER_PORT, rollout transport $ZMQ_PORT, weight broadcast $NCCL_PORT"
T0=$SECONDS
CUDA_VISIBLE_DEVICES=$RL_GPUS "$VENV/bin/rl" @ base.toml @ "$VARIANT.toml" \
  --run.name "$EXP_NAME" --output-dir "$PRL_OUTPUT_DIR" --no-dashboard \
  --inference.server.port "$INFER_PORT" --orchestrator.model.client.base-url "http://localhost:$INFER_PORT/v1" \
  --rollout-transport.type zmq --rollout-transport.port "$ZMQ_PORT" \
  --weight-broadcast.type nccl --weight-broadcast.port "$NCCL_PORT" "$@"
echo "[node] training took $(( (SECONDS - T0) / 60 )) min"
echo "[node] peak GPU memory (MiB) by index:"
awk -F', ' '{gsub(/ MiB/,"",$3); if ($3+0 > m[$2]) m[$2]=$3+0} END{for (i in m) print "  gpu " i ": " m[i]}' "$LOGS/gpu_$JOB.csv" | sort

if [ "${EXPORT:-1}" = 1 ]; then
  FINAL=$(ls -d "$RUN_DIR"/checkpoints/step_* | sort -t_ -k2 -n | tail -1)
  OUT=$QA_ROOT/models/prl_$EXP_NAME
  echo "[node] exporting $FINAL -> $OUT"
  ( cd "$PRL_ROOT" && "$VENV/bin/python" tools/convert_dcp_to_bf16.py "$FINAL" "$OUT" )
fi
echo "[node] TRAIN DONE $EXP_NAME at $(date)"
