#!/bin/bash
#SBATCH --job-name=prl-setup-serve
#SBATCH --account=pi_sniekum_umass_edu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# CPU-only: serving/evaluation environment, QA data, BM25 indexes, model snapshots.
# Submit from examples/harness_learning/:  sbatch slurm/setup_serve.sbatch
# Every step is skipped when its output already exists, so the job can be resubmitted as is.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/unity_env.sh
hostname; date
load_module uv/latest
set +u; module list 2>&1; set -u

# data/, indexes/ and friends sit next to the QA scripts and are kept on scratch
mkdir -p "$WS"/qa/{data,indexes,sources,results,models}
for d in indexes sources results models; do [ -e "$QA_ROOT/$d" ] || ln -s "$WS/qa/$d" "$QA_ROOT/$d"; done

if [ ! -x "$SERVE_ENV/bin/python" ]; then
  uv venv --python 3.11 --managed-python "$SERVE_ENV"
fi
# requirements-serve.txt leaves vLLM unpinned; 0.26.0 is the version the released code was tested with
uv pip install --python "$SERVE_ENV/bin/python" -r "$PRL_ROOT/environments/harness_revision/requirements-serve.txt" "vllm==0.26.0"
PY=$SERVE_ENV/bin/python
which "$PY"; "$PY" --version
"$PY" - <<'PYEOF'
import torch, vllm, openai, bm25s
print("torch", torch.__version__, "cuda", torch.version.cuda, "| vllm", vllm.__version__, "| openai", openai.__version__)
PYEOF

cd "$QA_ROOT"
echo "=== data (HotpotQA, MuSiQue, 2Wiki) ==="
if [ "$(ls -L data/*.jsonl 2>/dev/null | wc -l)" = 7 ] && [ -e indexes/musique/bm25s_retriever ] && [ -e indexes/2wiki/bm25s_retriever ]; then
  echo "data already built"
else
  "$PY" scripts/build_data.py
  # keep the question files on scratch, linked from data/ (CHECKSUMS.json stays in the repository)
  for f in data/*.jsonl; do [ -L "$f" ] || { mv "$f" "$WS/qa/data/"; ln -s "$WS/qa/data/$(basename "$f")" "$f"; }; done
fi

echo "=== HotpotQA BM25 index (5.23M abstracts) ==="
"$PY" scripts/build_index.py --dataset hotpot

echo "=== model snapshots -> $HF_HOME ==="
"$PY" - <<'PYEOF'
from huggingface_hub import snapshot_download
for m in ("Qwen/Qwen3-8B", "Qwen/Qwen3-4B"):
    print(m, "->", snapshot_download(m))
PYEOF
du -sh "$WS"/qa/data "$WS"/qa/indexes/* "$HF_HOME" "$SERVE_ENV" 2>/dev/null
date; echo "SETUP-SERVE DONE"
