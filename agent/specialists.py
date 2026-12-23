"""Specialist processors. Each is a model call on the broadcast plus its own input,
returning up to MAX_BIDS_PER_SPECIALIST bids. Components never touch files, the
log or the body. No specialist recalls the agent's past: `memory` was removed.

The agent's body is its architecture. `user_in` is its born sense and `speech` its
born effector; neither is a specialist (the designer's choice). The chat is part of
the world: user_in hears it, speech says things in it.

Own inputs:
- `personal` (the designer's, in place of `social`) gets the body's architecture, born and
  grown, and proposes what the agent itself is drawn to: observing that architecture rather
  than its internal metrics.
- `perception` gets this tick's readings from the senses: what user_in heard (each
  new message, once), the grown senses' readings, and what an action read last
  tick (a web page, a file). It runs only when there are some.
- `action` gets the effectors, speech included, with whom speech may address; the
  messages user_in heard this tick (once, so a reply can come in the same tick);
  the alarms set; and the self module's thoughts, which no other part receives.
- `morphology` gets the palette, the never-allowed list, the body plan, realized
  dE per part, and past requests, refusals, declines and wishes. It runs every
  MORPHOLOGY_EVERY ticks.
The body (body.py, machinery) gathers these; the specialists only read them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from agent import config
from agent.schemas import BidDraft


ACTING_KINDS = frozenset({"action", "utterance", "design"})
DESIGN_VERBS = frozenset({"grow", "prune", "tune"})
ACTION_VERBS = frozenset({"alarm", "write_outbox", "read_web", "read_file", "use", "write_note",
                          "record_knowledge"})  # use: an invented effector
PROCESSOR_VERB = "set_thinking"  # the processor's own, by its rule; not offered to action


@dataclass(frozen=True)
class GatherContext:
    """What the machinery offers a specialist to build its own input."""

    tick: int
    broadcast: dict[str, Any]
    heard: tuple[dict[str, Any], ...] = ()  # messages since the last tick
    present: tuple[str, ...] = ("user",)  # "user" and any guest in the chat
    grown: tuple[dict[str, Any], ...] = ()  # for personal: the parts grown onto the architecture
    born: tuple[dict[str, Any], ...] = ()  # for personal: the architecture it is born with
    readings: tuple[dict[str, Any], ...] = ()  # sense events for perception
    effectors: dict[str, Any] | None = None  # for action: what the body can do, speech included
    morphology: dict[str, Any] | None = None  # for morphology: palette, plan, history
    code: dict[str, str] | None = None  # for morphology only (the designer's): the body's code in full
    self_thoughts: tuple[dict[str, Any], ...] = ()  # for action only: the self module's slot
    thinking: dict[str, Any] | None = None  # for action only (the designer's): the thoughts' connected thinking
    plan: tuple[dict[str, Any], ...] = ()  # for action only: the awareness module's slot
    orientation: tuple[dict[str, Any], ...] = ()  # for action only: the consciousness module's slot
    served: dict[str, Any] | None = None  # for perception: how its actions served its need and want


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


def gather_personal(ctx: GatherContext) -> dict[str, Any]:
    """The designer's, in place of social: the agent's architecture, born and grown, for it to
    observe. Rebuilt from the body plan each tick, nothing accumulates (invariant 6); the chat
    is unreadable to it."""
    return {"architecture": [dict(b) for b in ctx.born], "grown": [dict(g) for g in ctx.grown],
            "interest": config.INTEREST}


def _perceived(ctx: GatherContext) -> list[dict[str, Any]]:
    return [e for e in ctx.readings if e["payload"]["part"] not in config.PERCEPTION_SKIPS]


def gather_perception(ctx: GatherContext) -> dict[str, Any]:
    """The senses' readings; user_in's are the messages heard this tick, each once."""
    heard = [{"event": m["event"], "part": "user_in", "reading": {"from": m["from"], "text": m["text"]}}
             for m in ctx.heard]
    return {"readings": heard + [{"event": e["id"], "part": e["payload"]["part"], "reading": e["payload"]["reading"]}
                                 for e in _perceived(ctx)], "interest": config.INTEREST,
            **({"served": ctx.served} if ctx.served is not None else {})}


def gather_action(ctx: GatherContext) -> dict[str, Any]:
    """The effectors, speech included. The chat is unreadable to the agent: action
    hears what came this tick, once, so speech can answer it."""
    may_address = ["user"] + (["guest"] if len(ctx.present) > 1 else [])
    return {**dict(ctx.effectors or {}), "may_address": may_address, "present": list(ctx.present),
            "heard": list(ctx.heard), "self": list(ctx.self_thoughts), "self_thinking": ctx.thinking, "plan": list(ctx.plan),
            "orientation": list(ctx.orientation), "interest": config.INTEREST,
            **({"parts": [{k: x[k] for k in ("part", "kind", "does")} for x in (*ctx.born, *ctx.grown)]}
               if config.ACTION_KNOWS_PARTS else {})}


def gather_morphology(ctx: GatherContext) -> dict[str, Any]:
    return ({"membrane": config.MEMBRANE, "interest": config.INTEREST, **(ctx.morphology or {}),
             **({"code": dict(ctx.code)} if ctx.code else {})}
            if ctx.morphology else {})


PERSONAL = Specialist("personal", "personal_v3", gather_personal)
PERCEPTION = Specialist("perception", "perception_v21", gather_perception,
                        wants=lambda ctx: bool(_perceived(ctx) or ctx.heard))
ACTION = Specialist("action", "action_v44", gather_action)  # speech is always there
MORPHOLOGY = Specialist("morphology", "morphology_v23", gather_morphology,
                       every=config.MORPHOLOGY_EVERY, wants=lambda ctx: ctx.morphology is not None)
STAGE_2: tuple[Specialist, ...] = (PERSONAL,)
STAGE_3: tuple[Specialist, ...] = (PERSONAL, PERCEPTION, ACTION)  # hearing and speaking
STAGE_5: tuple[Specialist, ...] = (PERSONAL, PERCEPTION, ACTION, MORPHOLOGY)


def own_input_record(name: str, own: dict[str, Any]) -> dict[str, Any]:
    """How a specialist's own input is logged."""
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
        elif d.kind == "design" and d.action is not None and d.action.verb not in DESIGN_VERBS | {"invent"}:
            problem = "design verb must be grow, prune, tune or invent"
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
    action = draft.action.model_dump(by_alias=True)
    if action["verb"] in DESIGN_VERBS:
        action["args"]["params"] = {p["name"]: p["value"] for p in action["args"]["params"]}
    return action
