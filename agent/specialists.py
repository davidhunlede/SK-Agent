"""Specialist processors. Each is a model call on the broadcast plus its own input,
returning up to MAX_BIDS_PER_SPECIALIST bids. Components never touch files, the
log or the body; `memory` is given a read-only search function.

Own inputs:
- `user_in` hears the chat: the messages that arrived since the last tick.
- `speech` gets who it may address and the recent exchange, so it can answer in
  the tick a message arrives. Messages are input from the world, not another
  specialist's output, so the bottleneck (invariant 1) is untouched.
- `memory` searches what was broadcast and what crossed the boundary.
- `social` gets who is present and the recent exchange.

Stage 5 adds `perception`, `action` and `morphology`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from agent import config
from agent.schemas import BidDraft

Search = Callable[[str], list[dict[str, Any]]]

ACTING_KINDS = frozenset({"action", "utterance", "design"})
DESIGN_VERBS = frozenset({"grow", "prune", "tune"})


@dataclass(frozen=True)
class GatherContext:
    """What the machinery offers a specialist to build its own input."""

    tick: int
    broadcast: dict[str, Any]
    search: Search
    heard: tuple[dict[str, Any], ...] = ()  # messages since the last tick
    present: tuple[str, ...] = ("user",)  # "user" and any guest in the chat
    recent: tuple[dict[str, Any], ...] = ()  # the last messages and utterances


@dataclass(frozen=True)
class Specialist:
    name: str
    prompt: str
    gather: Callable[[GatherContext], dict[str, Any]]
    every: int = 1  # runs on ticks where tick % every == 0

    def active(self, tick: int) -> bool:
        return tick % self.every == 0


def _memory_query(broadcast: dict[str, Any]) -> str:
    words: list[str] = []
    for item in broadcast["items"]:
        for w in re.findall(r"[a-z_]{4,}", item["content"].lower()):
            if w not in words:
                words.append(w)
    return " ".join(words[:6])


def gather_memory(ctx: GatherContext) -> dict[str, Any]:
    query = _memory_query(ctx.broadcast)
    return {"query": query, "results": ctx.search(query)}


def gather_social(ctx: GatherContext) -> dict[str, Any]:
    return {"present": list(ctx.present), "recent": list(ctx.recent)}


def gather_user_in(ctx: GatherContext) -> dict[str, Any]:
    return {"messages": list(ctx.heard)}


def gather_speech(ctx: GatherContext) -> dict[str, Any]:
    may_address = ["user"] + (["guest"] if len(ctx.present) > 1 else [])
    return {"may_address": may_address, "present": list(ctx.present), "recent": list(ctx.recent)}


USER_IN = Specialist("user_in", "user_in_v1", gather_user_in)
SPEECH = Specialist("speech", "speech_v1", gather_speech)
MEMORY = Specialist("memory", "memory_v1", gather_memory)
SOCIAL = Specialist("social", "social_v1", gather_social)
STAGE_2: tuple[Specialist, ...] = (MEMORY, SOCIAL)
STAGE_3: tuple[Specialist, ...] = (USER_IN, SPEECH, MEMORY, SOCIAL)


def own_input_record(name: str, own: dict[str, Any]) -> dict[str, Any]:
    """How a specialist's own input is logged: search results by reference."""
    if name == "memory":
        return {"query": own["query"], "results": [r["id"] for r in own["results"]]}
    return own


def validate(drafts: list[BidDraft]) -> tuple[list[BidDraft], list[dict[str, Any]]]:
    """Keep well-formed bids, at most MAX_BIDS_PER_SPECIALIST; report the rest."""
    kept: list[BidDraft] = []
    dropped: list[dict[str, Any]] = []
    for i, d in enumerate(drafts):
        problem = None
        if d.kind in ACTING_KINDS and d.action is None:
            problem = f"{d.kind} bid without an action"
        elif d.kind not in ACTING_KINDS and d.action is not None:
            problem = f"{d.kind} bid with an action"
        elif d.kind == "utterance" and d.action is not None and d.action.verb != "say":
            problem = "utterance verb must be say"
        elif d.kind == "design" and d.action is not None and d.action.verb not in DESIGN_VERBS:
            problem = "design verb must be grow, prune or tune"
        elif len(kept) >= config.MAX_BIDS_PER_SPECIALIST:
            problem = f"more than {config.MAX_BIDS_PER_SPECIALIST} bids"
        if problem:
            dropped.append({"index": i, "reason": problem})
        else:
            kept.append(d)
    return kept, dropped


def to_bid(draft: BidDraft, bid_id: str, source: str) -> dict[str, Any]:
    return {
        "id": bid_id,
        "source": source,
        "part": draft.part,
        "kind": draft.kind,
        "content": draft.content,
        "action": draft.action.model_dump() if draft.action else None,
        "cites": list(draft.cites),
    }
