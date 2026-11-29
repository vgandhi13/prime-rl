# Harness Learning

Proposer RL from [Harness Learning Enables Generalizable Test-Time Adaptation](https://arxiv.org/abs/2609.35738), multi-hop QA track, reimplemented on `prime-rl`. The reference is the released code ([AlvinZH04/Harness-Learning](https://github.com/AlvinZH04/Harness-Learning), `multihop_qa/rl`), which trains with verl; this port keeps its algorithm and hyperparameters.

A `Qwen3-4B` proposer revises the Python harness of a frozen `Qwen3-8B` solver from execution feedback. One episode is one revision; its reward is the revised harness's exact match on 64 HotpotQA questions plus 0.1 if it executes, and 0 if it does not.

| | Single-step RL | Multistep RL |
|---|---|---|
| Config | `base.toml` + `single_step.toml` | `base.toml` + `multistep.toml` |
| Chains x depth | 320 x 1 | 32 x 10 |
| Parent harness | always the seed | the best of the previous row's 8 candidates |

Both run 80 updates of 4 rows x 8 candidates.

## What maps to what

| Released code (verl) | Here |
|---|---|
| `rl/revision_loop.py` agent loop and chain state | `environments/harness_revision` (`harness-revision` taskset and env) |
| `adv_estimator=grpo`, std-normalized; `use_kl_loss` | `[orchestrator.train.algo] type = "grpo_ref_kl"` |
| clipped PPO surrogate + `low_var_kl` x 0.001, `token-mean` | `[trainer.loss]` custom loss `prime_rl.trainer.rl.ppo_kl.ppo_clip_kl_loss` |
| reference policy held by the trainer | a frozen `Qwen3-4B` inference server that scores every sample |
| one batch sampled, then one update | `orchestrator.synchronous = true`, `max_staleness = 0` |
| AdamW, lr 1e-6, weight decay 0.01, clip 1.0, fp32 weights | `[trainer.optim]` (the rest are defaults) |
| temperature 1.0, top-p 1.0, 8,192 response tokens, thinking on | `[orchestrator.train.sampling]`, `qwen3` renderer |

Two differences remain. The reference logprobs of the KL term come from a vLLM server instead of a second copy of the model in the trainer. Rollouts and training use separate GPUs.

## Layout

Everything the run needs is in this repository:

| Path | Contents |
|---|---|
| `environments/harness_revision/harness_revision/` | the `harness-revision` taskset and env (`taskset.py`, `chains.py`), and the released QA code they build on: revision prompt, executor, seed harness, solver client, BM25 retriever and its server, the evaluation protocols (`evolve.py`, `single_step.py`) and `scripts/` (data and index builders, service launcher, eval driver) |
| `environments/harness_revision/requirements-serve.txt` | the serving environment (Python 3.11, vLLM 0.26.0): solver replicas, retriever, evaluation |
| `examples/harness_learning/` | run configs and SLURM scripts |

The QA scripts keep the released layout: `data/`, `indexes/`, `results/` and `models/` sit next to them (git-ignored; on Unity they link into the scratch workspace).

## Services

A run needs three services besides the ones `rl` starts:

| Service | Port | Started with |
|---|---|---|
| `Qwen3-8B` solver replicas | 8010, 8011 | `scripts/start_services.sh` (serving environment) |
| BM25 retriever over the HotpotQA abstracts | 8001 | the same script |
| frozen `Qwen3-4B` reference | 8002 | `uv run --no-sync inference --vllm.model Qwen/Qwen3-4B --server.port 8002` |

## Install

Training runs in the prime-rl venv. The environment package is not a uv workspace member, so install it on top of the synced venv and run without re-syncing:

```bash
uv sync --frozen --all-extras
uv pip install --no-deps -e environments/harness_revision
```

The solver, the retriever and the evaluation run in their own environment, which also builds the data (`data/hotpot_train2000.jsonl` and the dev/test files) and the BM25 indexes:

```bash
uv venv --python 3.11 serve-env
uv pip install --python serve-env/bin/python -r environments/harness_revision/requirements-serve.txt "vllm==0.26.0"
cd environments/harness_revision/harness_revision
python scripts/build_data.py && python scripts/build_index.py --dataset hotpot
```

## Run

From this directory, with the services up and 2 GPUs visible (rollouts, then trainer):

```bash
uv run --no-sync rl @ base.toml @ multistep.toml --run.name multistep
```

Chain state is node-local (`$TMPDIR/harness_rl/state`) and must be empty when a run starts.

Export the final checkpoint and evaluate it with the released protocols (ten rounds of best-of-8 revision on HotpotQA, MuSiQue and 2WikiMultihopQA):

```bash
uv run --no-sync python tools/convert_dcp_to_bf16.py outputs/multistep/checkpoints/step_80 \
  environments/harness_revision/harness_revision/models/multistep
bash environments/harness_revision/harness_revision/scripts/run_eval.sh multistep=models/multistep
```

## SLURM (Unity)

`slurm/` holds the job scripts for one 4-GPU A100 node: 1 trainer GPU, 1 GPU for rollouts and the reference, 2 solver replicas (evaluation: 1 proposer GPU, 3 solver replicas). Paths are set in `slurm/unity_env.sh`.

```bash
sbatch slurm/setup_serve.sbatch                                                      # serving env, data, indexes, models (CPU)
sbatch slurm/setup_env.sbatch                                                        # prime-rl venv (CPU)
sbatch slurm/smoke.sbatch                                                            # 2 updates end to end
sbatch --job-name=prl-single_step --export=ALL,VARIANT=single_step slurm/train.sbatch
sbatch --job-name=prl-multistep   --export=ALL,VARIANT=multistep   slurm/train.sbatch
sbatch slurm/eval.sbatch base=BASE single_step=models/prl_single_step multistep=models/prl_multistep
```
