#!/bin/bash
#SBATCH --job-name=prl-setup
#SBATCH --account=pi_sniekum_umass_edu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# CPU-only: submodules + the prime-rl venv on scratch (prebuilt wheels only, nothing is compiled).
# Submit from examples/harness_learning/:  sbatch slurm/setup_env.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/unity_env.sh
hostname; date
load_module uv/latest
set +u; module list 2>&1; set -u
uv --version
cd "$PRL_ROOT"
# .gitmodules uses SSH URLs; the repositories are public, so fetch them over HTTPS.
GIT_TERMINAL_PROMPT=0 git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --depth 1
git submodule status
# --frozen: install exactly what uv.lock pins (no re-resolution).
# All extras, as prime-rl's own installer does: defaults reach into several of them (the inference
# entrypoint, for one, fronts each engine with the vllm-router binary of `disagg`).
uv sync --frozen --all-extras
PY=$UV_PROJECT_ENVIRONMENT/bin/python
# The harness-revision environment is not a uv workspace member (that would need a relock);
# it has no dependencies beyond prime-rl's own, so install it editable on top of the synced venv.
uv pip install --python "$PY" --no-deps -e "$PRL_ROOT/environments/harness_revision"
which "$PY"; "$PY" --version
PATH=$UV_PROJECT_ENVIRONMENT/bin:$PATH "$PY" - <<'PYEOF'
import shutil, torch, vllm, transformers, verifiers, flash_attn
assert shutil.which("vllm-router"), "vllm-router is not on PATH"
print("torch", torch.__version__, "cuda", torch.version.cuda, "| vllm", vllm.__version__,
      "| transformers", transformers.__version__, "| flash_attn", flash_attn.__version__)
import prime_rl, harness_revision
print("prime_rl", prime_rl.__file__); print("harness_revision", harness_revision.__all__)
PYEOF
du -sh "$UV_PROJECT_ENVIRONMENT"
date; echo "PRL-SETUP DONE"
