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

- `perception` gets this tick's readings from the body's senses, and what an
  action read last tick (a web page, a file). It runs only when there are some.
- `action` gets the effectors the body has besides speech, and the alarms set.
  It runs only when the body has such a part.
- `morphology` gets the palette, the never-allowed list, the body plan, realized
  dE per part, and past requests, refusals, declines and wishes. It runs every
  MORPHOLOGY_EVERY ticks.
The body (body.py, machinery) gathers these; the specialists only read them.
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
ACTION_VERBS = frozenset({"alarm", "write_outbox", "read_web", "read_file"})


@dataclass(frozen=True)
class GatherContext:
    """What the machinery offers a specialist to build its own input."""

    tick: int
    broadcast: dict[str, Any]
    search: Search
    heard: tuple[dict[str, Any], ...] = ()  # messages since the last tick
    present: tuple[str, ...] = ("user",)  # "user" and any guest in the chat
    recent: tuple[dict[str, Any], ...] = ()  # the last messages and utterances
    readings: tuple[dict[str, Any], ...] = ()  # sense events for perception
    effectors: dict[str, Any] | None = None  # for action: what the body can do besides speak
    morphology: dict[str, Any] | None = None  # for morphology: palette, plan, history


@dataclass(frozen=True)
class Specialist:
    name: str
    prompt: str
    gather: Callable[[GatherContext], dict[str, Any]]
    every: int = 1  # runs on ticks where tick % every == 0
    wants: Callable[[GatherContext], bool] | None = None  # runs only when this says so

    def active(self, tick: int, ctx: GatherContext | None = None) -> bool:
        if tick % self.every != 0:
            return False
        return self.wants is None or ctx is None or self.wants(ctx)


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


def gather_perception(ctx: GatherContext) -> dict[str, Any]:
    return {"readings": [{"event": e["id"], "part": e["payload"]["part"], "reading": e["payload"]["reading"]}
                         for e in ctx.readings]}


def gather_action(ctx: GatherContext) -> dict[str, Any]:
    return dict(ctx.effectors or {})


def gather_morphology(ctx: GatherContext) -> dict[str, Any]:
    return dict(ctx.morphology or {})


USER_IN = Specialist("user_in", "user_in_v5", gather_user_in)
SPEECH = Specialist("speech", "speech_v5", gather_speech)
MEMORY = Specialist("memory", "memory_v5", gather_memory)
SOCIAL = Specialist("social", "social_v5", gather_social)
PERCEPTION = Specialist("perception", "perception_v5", gather_perception,
                        wants=lambda ctx: bool(ctx.readings))
ACTION = Specialist("action", "action_v5", gather_action,
                    wants=lambda ctx: bool((ctx.effectors or {}).get("effectors")))
MORPHOLOGY = Specialist("morphology", "morphology_v5", gather_morphology, every=config.MORPHOLOGY_EVERY)
STAGE_2: tuple[Specialist, ...] = (MEMORY, SOCIAL)
STAGE_3: tuple[Specialist, ...] = (USER_IN, SPEECH, MEMORY, SOCIAL)
STAGE_5: tuple[Specialist, ...] = (USER_IN, SPEECH, MEMORY, SOCIAL, PERCEPTION, ACTION, MORPHOLOGY)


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
        elif d.kind == "action" and d.action is not None and d.action.verb not in ACTION_VERBS:
            problem = "action verb must be one of " + ", ".join(sorted(ACTION_VERBS))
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
        "action": _action(draft),
        "cites": list(draft.cites),
    }


def _action(draft: BidDraft) -> dict[str, Any] | None:
    """The action as the interface spells it: a design's params as an object."""
    if draft.action is None:
        return None
    action = draft.action.model_dump()
    if action["verb"] in DESIGN_VERBS:
        action["args"]["params"] = {p["name"]: p["value"] for p in action["args"]["params"]}
    return action
