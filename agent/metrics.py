"""Exactness, the agent's need (CLAUDE.md, Exactness).

E_t = (H(softmax(s_without / tau)) - H(softmax(s_with / tau))) / log(n), 0 when n < 2.
Computed on the regulator's raw priorities, before the learned weights, so the
weights cannot feed back into the measure that trains them.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from agent import config


def entropy_of_softmax(scores: Sequence[float], tau: float) -> float:
    logits = [s / tau for s in scores]
    top = max(logits)
    exps = [math.exp(x - top) for x in logits]
    total = sum(exps)
    probs = [e / total for e in exps]
    return -sum(p * math.log(p) for p in probs if p > 0)


def exactness(s_with: Sequence[float], s_without: Sequence[float], tau: float = config.TAU) -> float:
    n = len(s_with)
    if n != len(s_without):
        raise ValueError("both scorings must cover the same bids")
    if n < 2:
        return 0.0
    return (entropy_of_softmax(s_without, tau) - entropy_of_softmax(s_with, tau)) / math.log(n)


def learn_world_proportion(p: float, dE: float, rate: float = config.WORLD_PROPORTION_LEARNING_RATE) -> float:
    """Rise with a met need: the more exact the report becomes, the more the agent
    wants to know the world; the less exact, the more it turns inward."""
    return min(config.WORLD_PROPORTION_MAX, max(config.WORLD_PROPORTION_MIN, p + rate * dE))


def learn_weights(weights: dict[str, float], items: Iterable[dict[str, Any]],
                  rate: float = config.WEIGHT_LEARNING_RATE) -> dict[str, float]:
    """One weight per specialist: w = clip(w + rate * (realized - predicted), WEIGHT_MIN, WEIGHT_MAX),
    once for each credited item, in order. Items from a source with no weight
    (the observer's notes) teach nothing."""
    new = dict(weights)
    for item in items:
        source = item["source"]
        if source not in new:
            continue
        step = rate * (item["realized_dE"] - item["predicted_dE"])
        new[source] = min(config.WEIGHT_MAX, max(config.WEIGHT_MIN, new[source] + step))
    return new
