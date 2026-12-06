# Harness Learning on GlyphBench

Proposer RL from [Harness Learning Enables Generalizable Test-Time Adaptation](https://arxiv.org/abs/2609.35738), applied to the games of [GlyphBench](../../environments/glyphbench/README.md). The algorithm and its hyperparameters are those of [`examples/harness_learning`](../harness_learning/README.md) (the paper's multi-hop QA track); the task, the harness and the solver are new.

A `Qwen3.5-4B` proposer revises the Python harness through which a frozen `Qwen3.5-4B` solver plays a game. One episode is one revision. Its reward is `(mean return + 1) / 2 + 0.1` if the revised harness executes, where the mean is over 8 fresh episodes of the game, and 0 if it does not.

| | Single-step RL | Multistep RL |
|---|---|---|
| Config | `base.toml` + `single_step.toml` | `base.toml` + `multistep.toml` |
| Chains x depth | 320 x 1 | 32 x 10 |
| Parent harness | always the seed | the best of the previous row's 8 candidates |
| Games | all 100 of the training mixture, 3 or 4 chains each | the first 32 of the training mixture, one chain each |

Both run 80 updates of 4 rows x 8 candidates.

## How the QA setup maps to games

| Multi-hop QA | GlyphBench |
|---|---|
| a dataset (HotpotQA) | a game: every chain adapts the harness to one task of `hero100_tasks.txt`, GlyphBench's 100-task training mixture |
| a question | an episode: a (game, seed) pair, seeds 42 to 553 as in GlyphBench's training recipes |
| `run(question) -> answer` | `run(game)`: the harness plays the episode through `game.step(action)` |
| `model_call`, `bm25_search` | `model_call(messages)`: one solver call on a chat the harness builds |
| 6 feedback questions with traces | 2 feedback episodes: selected turns (observation, solver reply, action, reward) and what happened |
| exact match on 64 scoring questions | mean return on 8 scoring episodes, between -1 and 1 |
| seed harness: a two-hop retrieve-and-summarize program | seed harness: GlyphBench's own protocol |

The seed harness (`seed_harness.py`) reproduces the protocol of GlyphBench's RL recipes (`glyphbench.verifiers_v1`): the same system prompt and per-turn message, the whole conversation kept with the solver's reasoning, the last `<action>` tag parsed, and the no-op action for an invalid reply. Its prompts are byte-identical to GlyphBench's on the 100 training games.

## Budgets

Native GlyphBench episodes run for up to 500 turns with 4,096 reply tokens each, which is too slow to score 32 candidate harnesses per update. `env.taskset.task` sets:

| Field | Default | Meaning |
|---|---|---|
| `max_turns` | 64 | turn cap of an episode; a game with a shorter horizon keeps it |
| `max_output_tokens` | 1024 | cap of one solver reply (thinking included) |
| `context_limit` | 65536 | the solver's context, as served |
| `calls_per_turn` | 2 | an episode may make this many solver calls per turn of its cap |
| `feedback_size`, `scoring_size` | 2, 8 | episodes per revision context |
| `max_prompt_tokens` | 12000 | the revision prompt's trace detail shrinks until it fits |

Three rules differ from GlyphBench's own rollout:

- The game does not stop when the harness does. If `run()` returns or raises before the episode is over, the remaining turns are played with the no-op action. The seed harness stops when its conversation outgrows the solver's context.
- A harness shares a process with the simulator, so its code may import only a short list of standard modules (`revision.ALLOWED_IMPORTS`) and may not touch interpreter internals; anything else counts as not executing.
- Nothing stops a harness from choosing actions in code without calling the solver. The `solver/model_calls` metric shows when that happens.

## Layout

| Path | Contents |
|---|---|
| `environments/glyph_harness_revision/` | the `glyph-harness-revision` taskset and env (`taskset.py`, `chains.py`), the revision prompt (`revision.py`), the executor that plays episodes with a harness (`executor.py`, `solver.py`) and the seed harness |
| `environments/glyphbench/` | GlyphBench |
| `examples/harness_learning_glyphbench/` | run configs and SLURM scripts |

## Services

A run needs these besides the ones `rl` starts, all from prime-rl's own inference entrypoint:

| Service | Started with |
|---|---|
| frozen `Qwen3.5-4B` solver replicas | `uv run --no-sync inference @ solver.toml --server.port 8010` (and `8011`) |
| frozen `Qwen3.5-4B` reference for the KL term | `uv run --no-sync inference @ solver.toml --server.port 8002 --vllm.max-model-len 20480` |

The solver endpoints are `env.taskset.task.solver_base_url`, a comma-separated list that defaults to `$GLYPH_SOLVER_BASE_URL`, then to ports 8010 and 8011.

## Run

Training runs in the prime-rl venv. GlyphBench and the environment package are used from the checkout:

```bash
uv sync --frozen --all-extras
export PYTHONPATH=$PWD/environments/glyphbench/src:$PWD/environments/glyph_harness_revision
cd examples/harness_learning_glyphbench
uv run --no-sync rl @ base.toml @ multistep.toml --run.name multistep
```

That needs the services up and 2 GPUs visible (rollouts, then trainer). Chain state is node-local (`$TMPDIR/glyph_harness_rl/state`) and must be empty when a run starts.

## SLURM (Unity)

`slurm/` holds the job scripts for one 4-GPU A100 node: 1 trainer GPU, 1 GPU for rollouts and the reference, 2 solver replicas. Paths are set in `slurm/unity_env.sh`; the venv is the one `examples/harness_learning/slurm/setup_env.sbatch` builds.

```bash
sbatch slurm/smoke.sbatch                                                             # solver benchmark + 2 updates end to end
sbatch --job-name=glyph-single_step --export=ALL,VARIANT=single_step slurm/train.sbatch
sbatch --job-name=glyph-multistep   --export=ALL,VARIANT=multistep   slurm/train.sbatch
```

Each job picks its service ports when it starts, so two runs can share a node.

## Evaluation

`glyph_harness_revision.evolve` measures test-time adaptation with a frozen proposer on games it was not trained on. Every game starts from the seed harness. In each of 10 rounds the proposer sees 2 traced episodes of the game's current harness and writes 8 revisions; each is scored on 8 more episodes and the best one is adopted. The harness is scored on 16 episodes from GlyphBench's evaluation seeds (1,000,000 onward) before round 1, after round 5 and after round 10.

`heldout24_tasks.txt` lists 24 games outside the training mixture, 4 drawn at random from each of the 6 suites.

```bash
sbatch slurm/eval.sbatch base=BASE                                      # the untrained proposer
sbatch slurm/eval.sbatch single_step=single_step multistep=multistep    # exported checkpoints in $GLYPH_MODELS
```

Results go to `$GLYPH_WS/results/evolve/heldout24_tasks/<tag>/`: `summary.json` with the mean test return per tested round, and per game `curve.jsonl`, the harness after every round and each round's prompt, replies and scores.
