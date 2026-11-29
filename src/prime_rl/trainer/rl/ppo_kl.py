"""verl's actor loss as a custom rl loss: clipped PPO surrogate plus a KL penalty to a frozen reference.

    [trainer.loss]
    type = "custom"
    import_path = "prime_rl.trainer.rl.ppo_kl.ppo_clip_kl_loss"

Needs reference logprobs on every rl token (the ``grpo_ref_kl`` algorithm ships them).
"""

import torch

from prime_rl.trainer.rl.loss import LossInputs, LossOutputs


def ppo_clip_kl_loss(
    inputs: LossInputs, clip_ratio: float = 0.2, clip_ratio_c: float = 3.0, kl_coef: float = 0.001
) -> LossOutputs:
    """``compute_policy_loss_vanilla`` + ``kl_penalty("low_var_kl")`` of verl, summed over the
    sequence's rl tokens; the trainer divides by the global rl token count (verl's ``token-mean``).

    The old policy of the PPO ratio is the trainer's own policy before the update, as in verl, which
    recomputes old logprobs with the actor instead of reusing the sampler's. With one gradient step
    per batch that is the current policy: the ratio is 1, its gradient is the policy gradient, and
    the clip only acts on later passes over the same batch.
    """
    if not bool(inputs.loss_mask.any()):
        # A sequence without rl tokens trains nothing; the trainer's warmup batches are such sequences,
        # and they carry no reference logprobs.
        return LossOutputs(loss=inputs.trainer_logprobs.sum() * 0.0, metrics={})
    if inputs.ref_logprobs is None:
        raise ValueError("ppo_clip_kl_loss requires ref_logprobs — use the 'grpo_ref_kl' algorithm.")
    logprobs = inputs.trainer_logprobs[inputs.loss_mask]
    ref_logprobs = inputs.ref_logprobs[inputs.loss_mask]
    advantages = inputs.advantages[inputs.loss_mask]

    negative_approx_kl = torch.clamp(logprobs - logprobs.detach(), min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)
    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio)
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    # Dual clip (arXiv:1912.09729): bound the surrogate of negative-advantage tokens from below.
    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)

    # Low-variance KL estimator k3 (http://joschu.net/blog/kl-approx.html).
    kl = torch.clamp(ref_logprobs - logprobs, min=-20, max=20)
    kld = torch.clamp(torch.exp(kl) - kl - 1, min=-10, max=10)

    per_token_loss = pg_losses + kl_coef * kld
    if inputs.loss_weights is not None:
        per_token_loss = per_token_loss * inputs.loss_weights[inputs.loss_mask]
    return LossOutputs(
        loss=per_token_loss.sum(),
        metrics={"pg_loss": pg_losses.detach(), "kl_loss": kld.detach()},
    )
