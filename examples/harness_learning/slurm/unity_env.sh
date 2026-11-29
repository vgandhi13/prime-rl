# Sourced by the Unity (UMass HPC) job scripts in this directory: code lives in /project, everything
# heavy (venv, caches, run outputs, data, indexes) lives in the `meta-harness` scratch workspace.
export WS=/scratch3/workspace/vgandhi_umass_edu-meta-harness
export PRL_ROOT=/project/pi_sniekum_umass_edu/vgandhi/meta-harness/prime-rl
export HL_DIR=$PRL_ROOT/examples/harness_learning
export UV_PROJECT_ENVIRONMENT=$WS/envs/prime-rl   # the prime-rl venv (Python 3.12)
export PRL_OUTPUT_DIR=$WS/prl/outputs             # run directories: checkpoints, logs, chain state
export QA_ROOT=$PRL_ROOT/environments/harness_revision/harness_revision   # QA scripts; data/, indexes/, models/, results/ link to $WS/qa
export SERVE_ENV=$WS/envs/serve                   # serving env: vLLM solver replicas, BM25 retriever, evaluation
export HF_HOME=$WS/cache/hf
export UV_CACHE_DIR=$WS/cache/uv
export UV_PYTHON_INSTALL_DIR=$WS/python
export XDG_CACHE_HOME=$WS/cache/xdg
export TRITON_CACHE_DIR=$WS/cache/triton
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export TOKENIZERS_PARALLELISM=false
load_module() { set +u; type module >/dev/null 2>&1 || source /etc/profile; module load "$@"; set -u; }
