from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import verifiers.v1 as vf

from prime_rl.configs.algorithm import GRPORefKLAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantages, assign_reference_logprobs
from prime_rl.orchestrator.trajectories import iter_trainable_branches

if TYPE_CHECKING:
    from prime_rl.orchestrator.clients import InferenceClient


class GRPORefKLAlgorithm(Algorithm):
    """GRPO with a KL penalty to a frozen reference policy, as verl runs it
    (``adv_estimator=grpo``, ``use_kl_loss=True``).

    Credit is the reward minus the group mean, divided by the group's sample
    standard deviation; a group of one gets zero. Every sample is prefill-scored
    under the reference (``ref_logprobs`` on the wire) for the KL term of the
    ``rl`` loss, so zero-advantage samples stay in the batch."""

    prune_zero_advantages = False

    def __init__(self, config: GRPORefKLAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.reference = config.reference
        self.std_eps = config.std_eps
        self.reference_clients: InferenceClient | None = None

    async def setup(self) -> None:
        self.reference_clients = await self.connect(self.reference)

    async def score_episode(self, episode: vf.Episode) -> None:
        reference = self.reference_clients
        assert reference is not None, "reference not connected — Algorithm.setup() must run first"
        branches = [
            branch for _, trace in iter_trainable_traces([episode]) for branch, _ in iter_trainable_branches(trace)
        ]
        scores = await asyncio.gather(*(reference.score(branch.token_ids.tolist()) for branch in branches))
        for branch, logprobs in zip(branches, scores, strict=True):
            assign_reference_logprobs(branch, logprobs)

    async def score_group(self, episodes: list[vf.Episode]) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        # verl's convention for a group of one: mean 0, std 1.
        mean, std = (rewards.mean(), rewards.std()) if len(traces) > 1 else (0.0, 1.0)
        advantages = (rewards - mean) / (std + self.std_eps)
        for trace, advantage in zip(traces, advantages.tolist(), strict=True):
            assign_advantages(trace, advantage)
