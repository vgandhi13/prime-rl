"""glyph-harness-revision: proposer RL for Harness Learning (arXiv 2609.35738) on GlyphBench.

One episode is one revision of a parent solver harness, the Python program that plays a GlyphBench
game through a frozen language model. The taskset holds `n_chains * depth` placeholder rows; row i
belongs to chain `i % n_chains`, and a chain adapts the harness to one game. The env builds the
row's real prompt when its first episode starts, from the chain's current harness and the traces
of a few episodes it played (`chains.ChainStore.prepare_row`). The group of episodes sampled for a
row are the candidate revisions of that row. Reward:

    (mean return on the row's scoring seeds + 1) / 2 + validity_bonus   if the revision executes,
    0                                                                   otherwise (no code block,
                                                                        syntax error, no run(), > 300
                                                                        lines, a disallowed import,
                                                                        crash on load or timeout).

Single-step RL: n_chains = 320, depth = 1 (every row starts from the seed harness).
Multistep RL:   n_chains = 32,  depth = 10 (the best candidate of a row becomes the chain's next parent).

The solver is an external service (`env.taskset.task.solver_base_url`).
"""

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor

from pydantic import Field

import verifiers.v1 as vf
from glyph_harness_revision.chains import ChainStore, GlyphRevisionTaskConfig, load_tokenizer, summarize
from glyph_harness_revision.revision import code_from_sampled

# Locks and executor subprocesses block for many minutes: keep them off asyncio's default executor.
POOL = ThreadPoolExecutor(max_workers=256, thread_name_prefix="revision")


@functools.cache
def _chain_store(config_json: str) -> ChainStore:
    return ChainStore(GlyphRevisionTaskConfig.model_validate_json(config_json))


def chain_store(config: GlyphRevisionTaskConfig) -> ChainStore:
    return _chain_store(config.model_dump_json())


async def run_blocking(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(POOL, fn, *args)


class RevisionData(vf.TaskData):
    chain: int
    row: int
    slot: int
    game: str = ""
    """The GlyphBench task id of the row's chain, set with the prompt when the episode starts."""
    scoring_seeds: list[int] = []
    parent_score: float | None = None
    """Scoring-slice return of the parent harness (monitoring only)."""
    parent_stats: dict[str, float] = {}


class RevisionTask(vf.Task[RevisionData, vf.State, GlyphRevisionTaskConfig]):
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
        # The reply as sampled, reasoning included.
        text = load_tokenizer(self.config.tokenizer).decode(branch.token_ids[sampled].tolist())
        code = code_from_sampled(text)

        score, recs = None, []
        if code is not None:
            score, recs, _ = await run_blocking(store.play, code, self.data.game, self.data.scoring_seeds, False)
            if score is None:
                code = None  # does not execute: never a commit candidate
        await run_blocking(store.record_candidate, self.data.chain, self.data.row, code, score)

        trace.record_metric("valid", float(code is not None))
        if score is not None:
            trace.record_metric("return", score)
            trace.record_metric(f"suite/{self.data.game.split('/')[-1].split('-')[0]}/return", score)
            for name, value in summarize(recs).items():
                trace.record_metric(f"solver/{name}", value)
        if self.data.parent_score is not None:
            trace.record_metric("parent_return", self.data.parent_score)
            for name, value in self.data.parent_stats.items():
                trace.record_metric(f"parent_solver/{name}", value)
            if score is not None:
                trace.record_metric("improvement", score - self.data.parent_score)
        trace.record_metric("prompt_over_limit", float(int((~sampled).sum()) > self.config.max_prompt_tokens))
        return store.episode_reward(score)


class GlyphHarnessRevisionConfig(vf.TasksetConfig):
    n_chains: int = Field(32, ge=1)
    depth: int = Field(10, ge=1)
    task: GlyphRevisionTaskConfig = GlyphRevisionTaskConfig()


class GlyphHarnessRevisionTaskset(vf.Taskset[RevisionTask, GlyphHarnessRevisionConfig]):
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


class GlyphHarnessRevisionEnvConfig(vf.EnvConfig):
    agent: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})


class GlyphHarnessRevisionEnv(vf.Env[GlyphHarnessRevisionEnvConfig]):
    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        store = chain_store(task.config)
        pend = await run_blocking(store.prepare_row, task.data.chain, task.data.row)
        await agents.agent.run(
            task.with_data(
                prompt=pend["prompt"],
                game=pend["task_id"],
                scoring_seeds=pend["scoring_seeds"],
                parent_score=pend["parent_score"],
                parent_stats=pend["parent_stats"],
            )
        )
