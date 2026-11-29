#!/bin/bash
# Solver replicas + BM25 retriever for RL training, on THIS node (runs in the foreground until
# killed). Prints "ALL READY" once every service answers; the run config points at them
# (env.taskset.task.solver_base_url, env.taskset.task.retriever_url).
#
#   bash scripts/start_services.sh
#
# Environment [default]:
#   SOLVER_MODEL_DIR [Qwen/Qwen3-8B]   frozen solver: local dir or HF id
#   SOLVER_GPUS ["0 1 2 3"]            one vLLM replica per GPU (ports 8010, 8011, ...)
#   RETRIEVAL_INDEX_DIR [indexes/hotpot]   RETRIEVER_PORT [8001]
#   RETRIEVER_CACHE_DIR [${TMPDIR:-/tmp}/$USER/retriever_cache/hotpot]   keep on a local disk
#   PYTHON [python]  VLLM [vllm]  LOGS [logs]   (serving environment, see requirements-serve.txt)
set -e
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SOLVER_MODEL_DIR=${SOLVER_MODEL_DIR:-Qwen/Qwen3-8B}
SOLVER_NAME="Qwen/Qwen3-8B"          # served model name; must match env.taskset.task.solver_model
SOLVER_GPUS=${SOLVER_GPUS:-"0 1 2 3"}
INDEX=${RETRIEVAL_INDEX_DIR:-$ROOT/indexes/hotpot}
RETRIEVER_PORT=${RETRIEVER_PORT:-8001}
CACHE=${RETRIEVER_CACHE_DIR:-${TMPDIR:-/tmp}/$USER/retriever_cache/hotpot}
PYTHON=${PYTHON:-python}
VLLM=${VLLM:-vllm}
LOGS=${LOGS:-$ROOT/logs}
TAG=${SLURM_JOB_ID:-$$}
HOST=$(hostname)
mkdir -p $LOGS $CACHE
trap 'kill $(jobs -p) 2>/dev/null' EXIT

[ -e $INDEX/bm25s_retriever ] || { echo "[services] FATAL: $INDEX/bm25s_retriever missing (see README, Setup)"; exit 1; }
(cd $ROOT && RETRIEVAL_INDEX_DIR=$INDEX RETRIEVER_CACHE_DIR=$CACHE RETRIEVER_URL= \
   $PYTHON retrieval_server.py --port $RETRIEVER_PORT > $LOGS/retriever_$TAG.log 2>&1) &

URLS=(); PORT=8010
for g in $SOLVER_GPUS; do
  CUDA_VISIBLE_DEVICES=$g $VLLM serve $SOLVER_MODEL_DIR --served-model-name $SOLVER_NAME \
    --max-model-len 16384 --gpu-memory-utilization 0.90 --port $PORT > $LOGS/solver_${PORT}_$TAG.log 2>&1 &
  URLS+=("http://$HOST:$PORT/v1"); PORT=$((PORT + 1))
done

for u in "${URLS[@]}"; do
  until curl -sf $u/models > /dev/null; do sleep 10; done
  echo "[services] solver $u ready"
done
for i in $(seq 1 120); do curl -sf "http://localhost:$RETRIEVER_PORT/search?query=warmup&k=1" > /dev/null 2>&1 && break; sleep 5; done
curl -sf "http://localhost:$RETRIEVER_PORT/search?query=warmup&k=1" > /dev/null 2>&1 \
  || { echo "[services] FATAL: retriever not ready"; tail -5 $LOGS/retriever_$TAG.log; exit 1; }
echo "[services] ALL READY on $HOST"
wait
