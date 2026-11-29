"""harness-revision: proposer RL for Harness Learning (arXiv 2609.35738), multi-hop QA track.

One episode is one revision of a parent solver harness. The taskset holds `n_chains * depth`
placeholder rows; row i belongs to chain `i % n_chains`. The env builds the row's real prompt
when its first episode starts, from the chain's current harness and its execution traces on a
few feedback questions (`chains.ChainStore.prepare_row`). The group of episodes sampled for a
row are the candidate revisions of that row. Reward:

    EM on the row's scoring slice + validity_bonus   if the revision executes,
    0                                                otherwise (no code block, syntax error, no
                                                     run(), > 200 lines, crash or timeout).

Single-step RL: n_chains = 320, depth = 1 (every row starts from the seed harness).
Multistep RL:   n_chains = 32,  depth = 10 (the best candidate of a row becomes the chain's next parent).

The solver and the retriever are external services (`env.taskset.task.solver_base_url`,
`env.taskset.task.retriever_url`).
"""

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor

from pydantic import Field

import verifiers.v1 as vf
from harness_revision.chains import ChainStore, RevisionTaskConfig
from harness_revision.revision import extract_code

# Locks and executor subprocesses block for minutes: keep them off asyncio's default executor.
POOL = ThreadPoolExecutor(max_workers=256, thread_name_prefix="revision")


@functools.cache
def _chain_store(config_json: str) -> ChainStore:
    return ChainStore(RevisionTaskConfig.model_validate_json(config_json))


def chain_store(config: RevisionTaskConfig) -> ChainStore:
    return _chain_store(config.model_dump_json())


@functools.cache
def tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


async def run_blocking(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(POOL, fn, *args)


class RevisionData(vf.TaskData):
    chain: int
    row: int
    slot: int
    scoring_ids: list[str] = []
    """The row's scoring slice, set with the prompt when the episode starts."""
    parent_em: float | None = None
    """Scoring-slice EM of the parent harness (monitoring only)."""


class RevisionTask(vf.Task[RevisionData, vf.State, RevisionTaskConfig]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward
    async def revision(self, trace: vf.Trace) -> float:
        store = chain_store(self.config)
        (branch,) = trace.branches
        sampled = branch.sampled_mask
        if not sampled.any():
            raise ValueError(f"trace {trace.id!r} carries no sampled token ids")
        # The reply as sampled, thinking included: an unterminated <think> block is searched for code too.
        text = tokenizer(self.config.tokenizer).decode(branch.token_ids[sampled].tolist())
        code = extract_code(text.split("</think>")[-1])

        em = None
        if code is not None:
            tasks = [store.by_id[i] for i in self.data.scoring_ids]
            em, _, _ = await run_blocking(store.eval_tasks, code, tasks, False)
            if em is None:
                code = None  # does not execute: never a commit candidate
        await run_blocking(store.record_candidate, self.data.chain, self.data.row, code, em)

        trace.record_metric("valid", float(code is not None))
        if em is not None:
            trace.record_metric("em", em)
        if self.data.parent_em is not None:
            trace.record_metric("parent_em", self.data.parent_em)
        trace.record_metric("prompt_over_limit", float(int((~sampled).sum()) > self.config.max_prompt_tokens))
        return store.episode_reward(em)


class HarnessRevisionConfig(vf.TasksetConfig):
    n_chains: int = Field(32, ge=1)
    depth: int = Field(10, ge=1)
    task: RevisionTaskConfig = RevisionTaskConfig()


class HarnessRevisionTaskset(vf.Taskset[RevisionTask, HarnessRevisionConfig]):
    def load(self) -> list[RevisionTask]:
        n_chains = self.config.n_chains
        return [
            RevisionTask(
                RevisionData(
                    prompt=f"chain {row % n_chains} slot {row // n_chains}",
                    chain=row % n_chains,
                    row=row,
                    slot=row // n_chains,
                ),
                self.config.task,
            )
            for row in range(n_chains * self.config.depth)
        ]


class HarnessRevisionEnvConfig(vf.EnvConfig):
    agent: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})


class HarnessRevisionEnv(vf.Env[HarnessRevisionEnvConfig]):
    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        store = chain_store(task.config)
        prompt, scoring_ids, parent_em = await run_blocking(store.prepare_row, task.data.chain, task.data.row)
        await agents.agent.run(task.with_data(prompt=prompt, scoring_ids=scoring_ids, parent_em=parent_em))
