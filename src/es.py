"""Mirrored evolution strategies for a minibatch loss closure."""
import math
from statistics import pstdev

import torch


@torch.no_grad()
def _mirrored_reward_sum(params, loss_fn, directions, sigma, generator):
    """Return the reward-ascent sum and its population z-score denominator."""
    if directions < 1 or sigma <= 0:
        raise ValueError("directions and sigma must be positive")
    if not params:
        raise ValueError("ES needs at least one trainable parameter")
    center = [p.clone() for p in params]
    update = [torch.zeros_like(p) for p in params]
    rewards = []
    try:
        for _ in range(directions):
            noise = [torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=generator) for p in params]
            for sign in (1, -1):
                for p, original, eps in zip(params, center, noise):
                    torch.add(original, eps, alpha=sign * sigma, out=p)
                reward = -float(loss_fn())
                if not math.isfinite(reward):
                    raise ValueError("Non-finite ES reward")
                rewards.append(reward)
            # Subtracting paired rewards cancels the population mean.
            difference = rewards[-2] - rewards[-1]
            for delta, eps in zip(update, noise):
                delta.add_(eps, alpha=difference)
    finally:
        for p, original in zip(params, center):
            p.copy_(original)

    return update, len(rewards) * pstdev(rewards)


@torch.no_grad()
def es_step(parameters, loss_fn, *, directions, sigma, lr, generator, weight_decay=0.0):
    """Minimize loss using paired Gaussian perturbations and population z-scores.

    lr scales standardized rewards directly (the 1/sigma factor is absorbed
    into lr). Each loss evaluation must use the same batch and dropout mask.
    """
    params = [p for p in parameters if p.requires_grad]
    update, denominator = _mirrored_reward_sum(params, loss_fn, directions, sigma, generator)
    scale = lr / denominator if denominator else 0.0
    for p, delta in zip(params, update):
        p.mul_(1 - lr * weight_decay).add_(delta, alpha=scale)


@torch.no_grad()
def es_adamw_step(optimizer, loss_fn, *, directions, sigma, generator):
    """Give a persistent AdamW optimizer the mirrored ES estimate; it handles decay and step size."""
    params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
    update, denominator = _mirrored_reward_sum(params, loss_fn, directions, sigma, generator)
    optimizer.zero_grad(set_to_none=True)
    # AdamW descends loss, so negate the direction that increases reward.
    scale = -1.0 / denominator if denominator else 0.0
    for p, delta in zip(params, update):
        p.grad = delta.mul_(scale)
    optimizer.step()
