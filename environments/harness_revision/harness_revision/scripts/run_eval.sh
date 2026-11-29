#!/bin/bash
# Evaluate one or more proposers on one or more datasets, on ONE 4-GPU node.
# GPU 0 serves the proposer (restarted per model), GPUs 1-3 serve three solver replicas (started
# once), and the retriever is restarted per dataset.
#
#   bash scripts/run_eval.sh base=Qwen/Qwen3-4B single_step=models/single_step multistep=models/multistep
#
# Each argument is TAG=MODEL_DIR (local dir or HF id); results go to $RESULTS/<protocol>/<dataset>/<TAG>/.
# Environment [default]:
#   PROTOCOL [evolve]                 evolve (evolve.py, ten rounds x 4 chains) | single_step (single_step.py)
#   DATASETS ["hotpot musique 2wiki"]
#   EXTRA []                          extra flags for the protocol script, e.g. EXTRA="--n 20 --skip-screen"
#   SOLVER_MODEL_DIR [Qwen/Qwen3-8B]  SOLVER_GPUS ["1 2 3"]  PROPOSER_GPU [0]
#   SOLVER_MEM [0.90]  PROPOSER_MEM [0.90]   vLLM --gpu-memory-utilization; to share one GPU, e.g.
#                                     SOLVER_GPUS=0 PROPOSER_GPU=0 SOLVER_MEM=0.55 PROPOSER_MEM=0.35 (sum <= 0.90)
#   PYTHON [python]  VLLM [vllm]  RESULTS [results]  LOGS [logs]
#   CACHE_ROOT [${TMPDIR:-/tmp}/$USER/retriever_cache]   retrieval query cache; keep it on a local disk
#   SOLVER_WAIT [1800]                seconds to wait for the solver replicas before giving up
# Every readiness probe is a bounded request (connect 5 s, at most 10 s). RETRIEVAL_ID (dataset + a hash of the index
# files) is exported for single_step.py's cache fingerprint.
# Finished (dataset, TAG) pairs are skipped, so an interrupted job can be restarted as is
# (single_step resumes from its result files; a partial evolve run is resumed with evolve.py --start-round).
# Exit status: 0 only if every requested (dataset, TAG) pair is done; otherwise 1, after trying all of them.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROTOCOL=${PROTOCOL:-evolve}
DATASETS=${DATASETS:-"hotpot musique 2wiki"}
EXTRA=${EXTRA:-}
SOLVER_MODEL_DIR=${SOLVER_MODEL_DIR:-Qwen/Qwen3-8B}
SOLVER_GPUS=${SOLVER_GPUS:-"1 2 3"}
PROPOSER_GPU=${PROPOSER_GPU:-0}
SOLVER_MEM=${SOLVER_MEM:-0.90}
PROPOSER_MEM=${PROPOSER_MEM:-0.90}
PYTHON=${PYTHON:-python}
VLLM=${VLLM:-vllm}
RESULTS=${RESULTS:-$ROOT/results}
LOGS=${LOGS:-$ROOT/logs}
CACHE_ROOT=${CACHE_ROOT:-${TMPDIR:-/tmp}/$USER/retriever_cache}
SOLVER_WAIT=${SOLVER_WAIT:-1800}
# ports: solver replicas use SOLVER_PORT, SOLVER_PORT+1, ...; set them per job when jobs can share a node
SOLVER_PORT=${SOLVER_PORT:-8010}
PROPOSER_PORT=${PROPOSER_PORT:-8004}
RETRIEVER_PORT=${RETRIEVER_PORT:-8003}
case $PROTOCOL in
  evolve) SCRIPT=evolve.py; DONE_FILE=DONE ;;
  single_step) SCRIPT=single_step.py; DONE_FILE=summary.json ;;
  *) echo "unknown PROTOCOL=$PROTOCOL (evolve | single_step)"; exit 1 ;;
esac
SPECS=("$@")
[ ${#SPECS[@]} -gt 0 ] || { echo "usage: bash scripts/run_eval.sh TAG=PROPOSER_MODEL_DIR [...]"; exit 1; }
mkdir -p $LOGS $RESULTS
RUN=${SLURM_JOB_ID:-$$}
trap 'kill $(jobs -p) 2>/dev/null' EXIT
# one readiness probe with a bounded request ($2 s, default 10): a service that accepts the connection but never
# answers cannot stall the driver
up() { curl -sf --connect-timeout 5 --max-time "${2:-10}" "$1" > /dev/null 2>&1; }
# content hash of an index directory (every file except a query cache inside it): single_step.py's cache fingerprint
index_id() {
  (cd "$1" && find . -path ./retriever_cache -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum \
    | sha256sum | cut -c1-16)
}

# refuse ports something already listens on: the readiness probes would otherwise reach another job's server
in_use() { (exec 3<>/dev/tcp/127.0.0.1/$1) 2>/dev/null; }
PORTS="$PROPOSER_PORT $RETRIEVER_PORT"; p=$SOLVER_PORT
for g in $SOLVER_GPUS; do PORTS="$PORTS $p"; p=$((p + 1)); done
for p in $PORTS; do in_use $p && { echo "[eval] FAILED: port $p already in use on $(hostname)"; exit 1; }; done
echo "[eval] ports: solvers from $SOLVER_PORT, proposer $PROPOSER_PORT, retriever $RETRIEVER_PORT"

URLS=(); SPIDS=(); PORT=$SOLVER_PORT
for g in $SOLVER_GPUS; do
  CUDA_VISIBLE_DEVICES=$g $VLLM serve $SOLVER_MODEL_DIR --served-model-name "Qwen/Qwen3-8B" \
    --max-model-len 16384 --gpu-memory-utilization $SOLVER_MEM --port $PORT > $LOGS/solver_${PORT}_$RUN.log 2>&1 &
  SPIDS+=($!); URLS+=("http://localhost:$PORT/v1"); PORT=$((PORT + 1))
done
T0=$SECONDS   # one deadline for all replicas; every probe and sleep stays inside it
for j in "${!URLS[@]}"; do
  u=${URLS[$j]}
  while :; do
    left=$((SOLVER_WAIT - (SECONDS - T0)))
    [ $left -gt 0 ] || { echo "[eval] FAILED: solver $u not ready after ${SOLVER_WAIT}s"; exit 1; }
    up $u/models $((left < 10 ? left : 10)) && break
    kill -0 ${SPIDS[$j]} 2>/dev/null || { echo "[eval] FAILED: solver $u exited (see $LOGS)"; exit 1; }
    left=$((SOLVER_WAIT - (SECONDS - T0)))
    [ $left -gt 0 ] && sleep $((left < 10 ? left : 10))
  done
  echo "[eval] solver $u ready"
done
export SOLVER_BASE_URL=$(IFS=,; echo "${URLS[*]}")
export SOLVER_MODEL="Qwen/Qwen3-8B"
export SOLVER_MODEL_DIR   # recorded in single_step.py's cache fingerprint
export PROPOSER_URL=http://localhost:$PROPOSER_PORT/v1
export PROPOSER_MODEL=proposer
export RETRIEVER_URL=http://localhost:$RETRIEVER_PORT
cd $ROOT

NFAIL=0   # requested (dataset, TAG) pairs that failed or stayed incomplete
for DS in $DATASETS; do
  INDEX=$ROOT/indexes/$DS
  [ -f $ROOT/data/${DS}_test300.jsonl ] || { echo "[eval] $DS FAILED: data missing (python scripts/build_data.py --dataset $DS)"; NFAIL=$((NFAIL + ${#SPECS[@]})); continue; }
  [ -e $INDEX/bm25s_retriever ] || { echo "[eval] $DS FAILED: $INDEX/bm25s_retriever missing (see README, Setup)"; NFAIL=$((NFAIL + ${#SPECS[@]})); continue; }
  export RETRIEVAL_ID="$DS:$(index_id $INDEX)"
  mkdir -p $CACHE_ROOT/$DS
  RETRIEVAL_INDEX_DIR=$INDEX RETRIEVER_CACHE_DIR=$CACHE_ROOT/$DS RETRIEVER_URL= $PYTHON retrieval_server.py --port $RETRIEVER_PORT \
    > $LOGS/retriever_${DS}_$RUN.log 2>&1 &
  RPID=$!
  for i in $(seq 1 120); do up "http://localhost:$RETRIEVER_PORT/search?query=warmup&k=1" && break; sleep 5; done
  if ! up "http://localhost:$RETRIEVER_PORT/search?query=warmup&k=1"; then
    echo "[eval] $DS FAILED: retriever not ready"; tail -5 $LOGS/retriever_${DS}_$RUN.log; kill $RPID 2>/dev/null
    NFAIL=$((NFAIL + ${#SPECS[@]})); continue
  fi
  echo "[eval] === dataset $DS: retriever ready ==="

  for spec in "${SPECS[@]}"; do
    TAG=${spec%%=*}; MDIR=${spec#*=}; OUT=$RESULTS/$PROTOCOL/$DS/$TAG
    [ -f $OUT/$DONE_FILE ] && { echo "[eval] $PROTOCOL/$DS/$TAG already done, skipped"; continue; }
    if [ $PROTOCOL = evolve ] && [ -f $OUT/curve.jsonl ]; then
      echo "[eval] $PROTOCOL/$DS/$TAG partial run found, skipped (resume with evolve.py --start-round)"; NFAIL=$((NFAIL + 1)); continue
    fi
    CUDA_VISIBLE_DEVICES=$PROPOSER_GPU $VLLM serve $MDIR --served-model-name proposer \
      --max-model-len 32768 --gpu-memory-utilization $PROPOSER_MEM --port $PROPOSER_PORT > $LOGS/proposer_${TAG}_$RUN.log 2>&1 &
    PPID_=$!
    ok=0
    for i in $(seq 1 90); do
      up http://localhost:$PROPOSER_PORT/v1/models && { ok=1; break; }
      kill -0 $PPID_ 2>/dev/null || break
      sleep 10
    done
    if [ $ok = 1 ]; then
      echo "[eval] proposer $TAG ready -> $OUT"
      if PROPOSER_MODEL_DIR=$MDIR $PYTHON $SCRIPT --dataset $DS --out $OUT $EXTRA; then
        echo "[eval] $PROTOCOL/$DS/$TAG DONE"
      else
        echo "[eval] $PROTOCOL/$DS/$TAG FAILED (exit $?)"; NFAIL=$((NFAIL + 1))
      fi
    else
      echo "[eval] $PROTOCOL/$DS/$TAG FAILED: proposer did not start"; tail -5 $LOGS/proposer_${TAG}_$RUN.log; NFAIL=$((NFAIL + 1))
    fi
    kill $PPID_ 2>/dev/null; wait $PPID_ 2>/dev/null
    for i in $(seq 1 30); do up http://localhost:$PROPOSER_PORT/v1/models || break; sleep 5; done
    sleep 20   # let the proposer GPU free its memory before the next model
  done
  kill $RPID 2>/dev/null; wait $RPID 2>/dev/null
  for i in $(seq 1 30); do up "http://localhost:$RETRIEVER_PORT/search?query=warmup&k=1" || break; sleep 2; done
done
if [ $NFAIL -gt 0 ]; then echo "[eval] FINISHED WITH $NFAIL FAILED OR INCOMPLETE (dataset, TAG) PAIRS"; exit 1; fi
echo "[eval] ALL DONE"
