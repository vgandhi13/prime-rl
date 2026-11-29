# harness-revision

Proposer RL environment for [Harness Learning](https://arxiv.org/abs/2609.35738), multi-hop QA track. See [`examples/harness_learning`](../../examples/harness_learning/README.md) for configs and how to run it.

`taskset.py` and `chains.py` port the agent loop of the released code (`multihop_qa/rl/revision_loop.py`) to a verifiers taskset and env.

The other files in `harness_revision/` are copied from [AlvinZH04/Harness-Learning](https://github.com/AlvinZH04/Harness-Learning) (`multihop_qa/`, commit `13946cd`), MIT license, Copyright (c) 2026 Alvin Zhang; the license text is in [`LICENSE.upstream`](LICENSE.upstream):

| Files | Changes |
|---|---|
| `revision.py`, `executor.py`, `harness_runtime.py`, `seed_harness.py`, `multihop/`, `common.py`, `evolve.py`, `single_step.py`, `retrieval_server.py`, `scripts/build_data.py`, `scripts/build_index.py`, `scripts/run_eval.sh`, `data/CHECKSUMS.json` | none |
| `scripts/start_services.sh` | no longer writes `rl/env_config.local.json`; the endpoints are set in the run config |
| `requirements-serve.txt` | the released `requirements.txt` |

No QA questions or corpora are in this repository: `scripts/build_data.py` and `scripts/build_index.py` download them (HotpotQA, MuSiQue, 2WikiMultihopQA and the HotpotQA Wikipedia abstracts), under their own licenses.
