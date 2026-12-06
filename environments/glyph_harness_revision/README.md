# glyph-harness-revision

Proposer RL environment for [Harness Learning](https://arxiv.org/abs/2609.35738) on [GlyphBench](../glyphbench/README.md). See [`examples/harness_learning_glyphbench`](../../examples/harness_learning_glyphbench/README.md) for the design, configs and how to run it.

| File | Contents |
|---|---|
| `taskset.py` | the `glyph-harness-revision` taskset, task (reward) and env |
| `chains.py` | chain state: which game a chain adapts to, its current parent harness, the feedback and scoring seeds of a row, the best-of-8 commit |
| `revision.py` | the revision prompt built from episode traces, and the checks a proposed harness must pass |
| `executor.py` | subprocess that plays GlyphBench episodes with a harness, with turn, call and time budgets |
| `solver.py` | the solver client: ChatML over `/v1/completions`, so the harness decides what stays in context |
| `harness_runtime.py` | the interface a harness imports (a stub; the executor provides the real one) |
| `seed_harness.py` | the seed harness: GlyphBench's RL-recipe protocol as editable Python |
| `evolve.py` | evaluation: rounds of revision with a frozen proposer on held-out games |

`taskset.py` and `chains.py` follow [`environments/harness_revision`](../harness_revision/README.md), the multi-hop QA environment; the rest is written for GlyphBench. The response-format and observation-convention texts in `seed_harness.py` are GlyphBench's (`glyphbench.verifiers_integration.prompting`, MIT license).

The package is not installed: put this directory and `../glyphbench/src` on `PYTHONPATH`.
