"""The regulator as attention: scores bids by priority and admits the top K.

Priority means one thing: the estimate of how much admitting a bid will help
build the report's exactness. Each tick it scores twice, with the report and
with the slot blank; admission uses the with-report scores times the weights.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from agent import config
from agent.llm import LLM, Usage
from agent.schemas import RegulatorOut, Score

PROMPT = "regulator_v1"


@dataclass(frozen=True)
class Scoring:
    condition: str  # "with_report" or "blank"
    scores: tuple[Score, ...]  # one per bid, in bid order
    missing: tuple[str, ...]  # bid ids the model left out (scored 0)
    usage: Usage


def _align(out: RegulatorOut, bids: list[dict[str, Any]]) -> tuple[tuple[Score, ...], tuple[str, ...]]:
    by_id = {s.bid_id: s for s in out.scores}
    aligned, missing = [], []
    for b in bids:
        s = by_id.get(b["id"])
        if s is None:
            missing.append(b["id"])
            s = Score(bid_id=b["id"], priority=0.0, predicted_dE=0.0, why="not scored")
        aligned.append(s)
    return tuple(aligned), tuple(missing)


async def score_twice(llm: LLM, bids: list[dict[str, Any]], slot_view: dict[str, Any] | None) -> tuple[Scoring, Scoring]:
    async def one(condition: str, report: dict[str, Any] | None) -> Scoring:
        res = await llm.call("regulator", PROMPT, {"bids": bids, "report": report}, RegulatorOut)
        scores, missing = _align(res.output, bids)
        return Scoring(condition, scores, missing, res.usage)

    with_report, blank = await asyncio.gather(one("with_report", slot_view), one("blank", None))
    return with_report, blank


@dataclass(frozen=True)
class Ranked:
    bid: dict[str, Any]
    priority: float
    weight: float
    weighted: float
    predicted_dE: float


def rank(bids: list[dict[str, Any]], scoring: Scoring, weights: dict[str, float]) -> list[Ranked]:
    ranked = []
    for order, (bid, s) in enumerate(zip(bids, scoring.scores)):
        priority = s.priority
        if config.USER_PRIORITY_FLOOR is not None and bid["source"] == "user_in":
            priority = max(priority, config.USER_PRIORITY_FLOOR)
        w = weights.get(bid["source"], 1.0)
        ranked.append((order, Ranked(bid, priority, w, priority * w, s.predicted_dE)))
    ranked.sort(key=lambda pair: (-pair[1].weighted, pair[0]))
    return [r for _, r in ranked]


def admit(ranked: list[Ranked], k: int = config.K) -> list[Ranked]:
    return ranked[:k]
