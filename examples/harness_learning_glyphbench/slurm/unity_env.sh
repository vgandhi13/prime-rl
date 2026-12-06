# Sourced by the Unity (UMass HPC) job scripts in this directory: code lives in /project, everything
# heavy (venv, caches, run outputs, exported models) lives in the `meta-harness` scratch workspace.
export WS=/scratch3/workspace/vgandhi_umass_edu-meta-harness
export PRL_ROOT=/project/pi_sniekum_umass_edu/vgandhi/meta-harness/prime-rl
export HL_DIR=$PRL_ROOT/examples/harness_learning_glyphbench
export UV_PROJECT_ENVIRONMENT=$WS/envs/prime-rl   # the prime-rl venv (Python 3.12), shared with examples/harness_learning
export GLYPH_WS=$WS/glyph
export PRL_OUTPUT_DIR=$GLYPH_WS/outputs           # run directories: checkpoints, logs, chain state
export GLYPH_MODELS=$GLYPH_WS/models              # exported checkpoints (HF safetensors)
# GlyphBench and the glyph-harness-revision environment are used from the checkout, not installed.
export PYTHONPATH=$PRL_ROOT/environments/glyphbench/src:$PRL_ROOT/environments/glyph_harness_revision${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$WS/cache/hf                       # Qwen/Qwen3.5-4B: links to the cluster's copy in /datasets/ai/qwen3
export HF_HUB_OFFLINE=1
export UV_CACHE_DIR=$WS/cache/uv
export UV_PYTHON_INSTALL_DIR=$WS/python
export XDG_CACHE_HOME=$WS/cache/xdg
export TRITON_CACHE_DIR=$WS/cache/triton
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export TOKENIZERS_PARALLELISM=false
load_module() { set +u; type module >/dev/null 2>&1 || source /etc/profile; module load "$@"; set -u; }
