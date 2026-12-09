"""Exactness, the agent's need (CLAUDE.md, Exactness).

E_t = (H(softmax(s_without / tau)) - H(softmax(s_with / tau))) / log(n), 0 when n < 2.
Computed on the regulator's raw priorities, before the learned weights, so the
weights cannot feed back into the measure that trains them.
"""
from __future__ import annotations

import math
from typing import Sequence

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
