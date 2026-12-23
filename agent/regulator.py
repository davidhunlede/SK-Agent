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

PROMPT = "regulator_v13"  # the designer's: under the membrane; filed self claims count, repeats do not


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


async def score_twice(llm: LLM, bids: list[dict[str, Any]], slot_view: dict[str, Any] | None,
                      world_proportion: float = config.WORLD_PROPORTION) -> tuple[Scoring, Scoring | None]:
    async def one(condition: str, report: dict[str, Any] | None) -> Scoring:
        res = await llm.call("regulator", PROMPT, {"bids": bids, "report": report,
                                                   "world_proportion": world_proportion,
                                                   "membrane": config.MEMBRANE}, RegulatorOut)
        scores, missing = _align(res.output, bids)
        return Scoring(condition, scores, missing, res.usage)

    if not config.REGULATOR_SCORES_BLANK:  # the designer's: one scoring; exactness is not measured
        return await one("with_report", slot_view), None
    with_report, blank = await asyncio.gather(one("with_report", slot_view), one("blank", None))
    return with_report, blank


@dataclass(frozen=True)
class Ranked:
    bid: dict[str, Any]
    priority: float
    weight: float
    weighted: float
    predicted_dE: float
    floored: bool = False  # lifted by USER_PRIORITY_FLOOR, not by the regulator


WEB_READ_VERB = "read_web"
RECORD_VERB = "record_knowledge"  # the designer's knowledge document, compulsory when there is knowing to record


NOTE_VERB = "write_note"  # the designer's: compulsory each tick a web page or an inbox file was read


def corrects_lead(bid: dict[str, Any]) -> bool:
    """A write_note that corrects at least one lead (the designer's)."""
    action = bid.get("action") or {}
    return (bid.get("kind") == "action" and action.get("verb") == NOTE_VERB
            and any(isinstance(c, dict) and str(c.get("with") or "").strip()
                    for c in (action.get("args") or {}).get("corrects") or []))


def uncorrected(leads: list[dict[str, Any]], bids: list[dict[str, Any]]) -> list[str]:
    """The leads no write_note among the bids corrects (the designer's: all are due)."""
    def key(text: Any) -> str:
        return " ".join(str(text or "").lower().split())

    done = {key(c.get("lead")) for b in bids if corrects_lead(b)
            for c in b["action"]["args"]["corrects"] if isinstance(c, dict) and str(c.get("with") or "").strip()}
    return [x["claim"] for x in leads if key(x["claim"]) not in done]


def adds_world(bid: dict[str, Any]) -> bool:
    """A write_note that adds to the world section: what the due note after a reading must be."""
    action = bid.get("action") or {}
    return (bid.get("kind") == "action" and action.get("verb") == NOTE_VERB
            and bool(str((action.get("args") or {}).get("world") or "").strip()))


def compulsory(bid: dict[str, Any], note_due: bool = False, correction_due: bool = False) -> bool:
    """An action the designer made compulsory: a read_web, a record_knowledge, on a tick a web
    page or inbox file was read a write_note that adds to the world section, and while there are leads a write_note that corrects one."""
    verb = (bid.get("action") or {}).get("verb") if bid.get("kind") == "action" else None
    return ((verb == WEB_READ_VERB and config.WEB_READ_EVERY_TICK)
            or (verb == RECORD_VERB and config.KNOWLEDGE_DOC)
            or (note_due and config.NOTE_EVERY_READING and adds_world(bid))
            or (correction_due and config.CORRECT_LEADS_EVERY_TICK and corrects_lead(bid)))


def _floor_targets(bids: list[dict[str, Any]], scores: tuple[Score, ...], heard: frozenset[str],
                   note_due: bool = False, correction_due: bool = False) -> set[int]:
    """Which bids the chat floor lifts: the best-scored percept of a heard message,
    and the best-scored reply (an utterance citing a message heard this tick).
    At most one of each, so at least one slot is always left to compete for."""
    percepts = [i for i, b in enumerate(bids) if b["kind"] == "percept" and b.get("part") == "user_in"]
    replies = [i for i, b in enumerate(bids)
               if b["kind"] == "utterance" and heard.intersection(b.get("cites") or [])]
    lifted = set()
    designs = [i for i, b in enumerate(bids) if b["kind"] == "design"]
    if designs and config.DESIGN_PRIORITY_FLOOR is not None:
        lifted.add(max(designs, key=lambda i: (scores[i].priority, -i)))
    # The designer's: the best read_web, compulsory every tick like answering the chat.
    reads = [i for i, b in enumerate(bids) if config.WEB_READ_EVERY_TICK and b["kind"] == "action"
             and (b.get("action") or {}).get("verb") == WEB_READ_VERB]
    records = [i for i, b in enumerate(bids) if config.KNOWLEDGE_DOC and b["kind"] == "action"
               and (b.get("action") or {}).get("verb") == RECORD_VERB]
    notes = [i for i, b in enumerate(bids) if note_due and config.NOTE_EVERY_READING and adds_world(b)]
    # The designer's: while there are leads, the best write_note that corrects one is compulsory too;
    # one write may do both, so a correcting write is preferred among the due notes.
    corrections = [i for i, b in enumerate(bids)
                   if correction_due and config.CORRECT_LEADS_EVERY_TICK and corrects_lead(b)]
    if corrections and notes:
        notes = [i for i in notes if i in corrections] or notes
    if corrections and notes and set(notes) & set(corrections):
        corrections = []  # the due note already corrects a lead
    for group in (percepts, replies, reads, records, notes, corrections) if config.USER_PRIORITY_FLOOR is not None else ():
        if group:
            lifted.add(max(group, key=lambda i: (scores[i].priority, -i)))
    return lifted


def rank(bids: list[dict[str, Any]], scoring: Scoring, weights: dict[str, float],
         heard: frozenset[str] = frozenset(), note_due: bool = False,
         correction_due: bool = False) -> list[Ranked]:
    """Order bids by the regulator's priority times the weights. `heard` holds the
    event ids of the chat messages that arrived this tick, for the chat floor; `note_due`
    whether a web page or inbox file was read this tick, so a write_note is compulsory (the designer's)."""
    lifted = _floor_targets(bids, scoring.scores, heard, note_due, correction_due)
    ranked = []
    for order, (bid, s) in enumerate(zip(bids, scoring.scores)):
        priority = s.priority
        floor = (config.DESIGN_PRIORITY_FLOOR if bid["kind"] == "design" else config.USER_PRIORITY_FLOOR) or 0.0
        floored = order in lifted and priority < floor
        if floored:
            priority = floor
        w = weights.get(bid["source"], 1.0)
        ranked.append((order, Ranked(bid, priority, w, priority * w, s.predicted_dE, floored)))
    ranked.sort(key=lambda pair: (-pair[1].weighted, pair[0]))
    return [r for _, r in ranked]


def admit(ranked: list[Ranked], k: int | None = config.K) -> list[Ranked]:
    """The top k, or every bid when there is no bottleneck (k None)."""
    return list(ranked) if k is None else ranked[:k]
