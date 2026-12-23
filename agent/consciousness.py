"""The supermodule's second run, its judgment (once the consciousness module; the designer made
the self, awareness and consciousness modules one supermodule: supermodule.py).

It orients the agent's actions towards its need and its want, told in words only (never
the measures: exactness, its changes and the world proportion stay with the machinery).
Each tick, after the specialists have bid and alongside the regulator, it reads the items
in focus, the self module's thoughts concluded this tick, what the specialist personal bid
this tick (by the designer's choice its direction: it orients the agent's actions towards
what the agent is drawn to), its own last orientation, and action's proposals this tick as
the trace shows them (an utterance: whom it is for and what it cites, never its words: the
chat stays unreadable). By the designer's choice it gets no plan.

It writes two things:
- an orientation: claims, each citing events, of what the agent's actions should be
  turned towards; it sits in a slot of its own, never competing, and only action
  receives it, next tick. Only its latest orientation is kept (invariant 6).
- a verdict on each of action's proposals this tick: it serves the need, the want, both,
  or neither. This is a condition on action, enforced by the machinery (the designer's
  rule beside integrity, invariant 8): a proposal judged "neither" is still admitted, but
  not carried out; it is logged as held, and the agent can see it. The reply the chat
  floor lifts (the best reply to a message heard this tick) is always carried out. A
  proposal with no verdict is carried out, and that is logged.

The orientation is audited by the machinery (it cites only events it was given), logged,
never blocked. It runs on the specialists' model and settings.
"""
from __future__ import annotations

import copy
from typing import Any

from agent import config
from agent.bookmark import EventLog
from agent.llm import LLM, LLMResult
from agent.schemas import ConsciousnessOut
from agent.supermodule import (SOURCE as SUPERMODULE, changes, changes_events, learning,
                               learning_events, process, process_events, recent)

PROMPT = "supermodule_judge_v10"  # after the conclude run, with its fresh thoughts (the designer's)
ROLE = "consciousness"  # runs on the specialists' model and takes their tuning
SOURCE = SUPERMODULE
TYPE = "consciousness"

# The designer's: the need and the want are measured by amount (knowledge.py); the agent is
# told what they are, in words, never the measure or how it is counted.
NEED = ("The agent's need: to know itself, and to know more of itself. Its environment is its body: its "
        "parts, what each does, and its process, which the supermodule follows through every tick. What it "
        "knows of itself is what it has come to know of its body and its process, and holds.")
WANT = ("The agent's want: to know the world, and to know more of it, in proportion to how much it knows of "
        "itself. The world is whatever its parts reach outward: its designer and the guests the designer lets "
        "into the chat, and whatever its outward senses read. Its knowledge of the world is what has reached it "
        "from there, and holds.")


def consciousness_input(log: EventLog, items: list[dict[str, Any]], thoughts: list[dict[str, Any]],
                        proposals: list[tuple[str, dict[str, Any]]],
                        environment: dict[str, Any] | None = None,
                        agent_is: dict[str, Any] | None = None,
                        personal: list[dict[str, Any]] | None = None, tick: int | None = None) -> dict[str, Any]:
    """proposals: (bid event id, bid) for action's bids this tick, muted as the trace shows them."""
    return {
        "need": NEED,
        "want": WANT,
        "interest": config.INTEREST,
        "membrane": config.MEMBRANE,  # the designer's: it judges need and want under the membrane
        **({"what_the_agent_is": agent_is} if agent_is is not None else {}),  # the designer's
        "focus": items,
        "self": thoughts,
        "process": process(log, without=("plan",)),  # its last judgment and conclusion; no plan (the designer's)
        "learning": learning(log),  # the designer's: signs of its learning, read from the log
        "proposals": [{"event": ev, **bid} for ev, bid in proposals],
        **({"personal": personal} if personal is not None else {}),  # the designer's: what it is drawn to
        **({"changed": changes(log, tick)} if config.CHANGES and tick is not None else {}),  # what is new
        **({"environment": environment} if environment is not None else {}),
    }


async def orient(llm: LLM, payload: dict[str, Any]) -> LLMResult:
    return await llm.call(ROLE, PROMPT, {"own": payload}, ConsciousnessOut)


def served_tally(log: EventLog, ticks: int | None = None) -> dict[str, Any] | None:
    """How the agent's actions served its need and want: the consciousness module's own
    verdicts over the last `ticks` ticks, counted, and how many were held back. Counts of
    judged acts, never a measure. None when off or before any verdict."""
    ticks = config.SERVED_TALLY_TICKS if ticks is None else ticks
    if not ticks:
        return None
    events = log._events
    last = next((e["tick"] for e in reversed(events) if e["tick"] is not None), None)
    if last is None:
        return None
    since = last - ticks + 1
    counts = {"need": 0, "want": 0, "both": 0, "neither": 0}
    held = 0
    judged_ticks = 0
    for e in events:
        if e["tick"] is None or e["tick"] < since:
            continue
        if e["type"] == TYPE:
            judged_ticks += 1
            for v in e["payload"].get("verdicts", []):
                if v.get("serves") in counts:
                    counts[v["serves"]] += 1
        elif e["type"] == "held" and e["payload"].get("held"):
            held += 1
    if not judged_ticks:
        return None
    return {"over_last_ticks": ticks, "actions_judged": sum(counts.values()),
            "served": counts, "held_back": held}


def given_events(payload: dict[str, Any]) -> set[str]:
    """Every event id the module was given, to check its citations against."""
    ids: set[str] = set()
    for p in payload["proposals"]:
        ids.add(p["event"])
        ids.update(p.get("cites") or [])
    for x in payload["self"]:
        ids.update(x.get("cites") or [])
    for b in payload.get("personal") or []:  # the designer's: personal's bids, its direction
        ids.add(b["event"])
        ids.update(b.get("cites") or [])
    for b in payload["focus"]:
        ids.update(b.get("cites") or [])
    ids |= changes_events(payload.get("changed") or [])
    ids |= process_events(payload["process"]) | learning_events(payload.get("learning") or {})
    return ids


def record(log: EventLog, out: ConsciousnessOut, payload: dict[str, Any], exempt: set[str],
           tick: int) -> tuple[str, tuple[dict[str, Any], ...], dict[str, str]]:
    """Log the orientation and the verdicts, then the audit (logged, never blocked).
    Returns the event id, the orientation, and the bids held back (id -> why)."""
    orientation = [c.model_dump() for c in out.orientation[: config.CONSCIOUSNESS_MAX_CLAIMS]]
    exempt_reasons = {p["id"]: {"read_web": "web", "record_knowledge": "knowledge"}[verb]
                      for p in payload["proposals"] if p["id"] in exempt
                      and (verb := (p.get("action") or {}).get("verb")) in ("read_web", "record_knowledge")}
    asked = {p["id"] for p in payload["proposals"]}
    verdicts = [v.model_dump() for v in out.verdicts if v.bid_id in asked]
    ev = log.append(TYPE, SOURCE, {"orientation": orientation, "verdicts": verdicts}, tick)
    held: dict[str, str] = {}
    for v in verdicts:
        if v["serves"] == "neither" and v["bid_id"] not in exempt:
            held[v["bid_id"]] = v["why"]
    judged = {v["bid_id"] for v in verdicts}
    for bid_id in sorted(asked - judged):
        log.append("held", "machinery", {"bid_id": bid_id, "held": False,
                                         "why": "no verdict from the consciousness module: carried out"}, tick)
    for bid_id, why in held.items():
        log.append("held", SOURCE, {"bid_id": bid_id, "held": True, "verdict": ev["id"],
                                    "why": f"serves neither the need nor the want: {why}"}, tick)
    for v in verdicts:
        if v["serves"] == "neither" and v["bid_id"] in exempt:
            log.append("held", "machinery", {"bid_id": v["bid_id"], "held": False, "verdict": ev["id"],
                                             "why": "a read_web is always carried out" if exempt_reasons.get(v["bid_id"]) == "web"
                                             else "a record_knowledge is always carried out"
                                             if exempt_reasons.get(v["bid_id"]) == "knowledge" else "the reply to a message heard this tick is always carried out"}, tick)
    given = given_events(payload)
    problems = []
    if len(out.orientation) > config.CONSCIOUSNESS_MAX_CLAIMS:
        problems.append(f"{len(out.orientation)} claims, more than {config.CONSCIOUSNESS_MAX_CLAIMS}; the rest were dropped")
    for i, c in enumerate(orientation, 1):
        stray = [x for x in c["cites"] if x not in given]
        if stray:
            problems.append(f"claim {i} cites events it wasn't given: {', '.join(stray)}")
        if not c["cites"]:
            problems.append(f"claim {i} cites no event")
    if config.CHANGES:  # the designer's: orient by what is new
        problems += [f"claim {i} cites nothing from this tick or the last"
                     for i, c in enumerate(orientation, 1) if c["cites"] and not recent(log, c["cites"], tick)]
        last = (payload["process"].get("judgment") or {}).get("orientation")
        if orientation and last and [c["text"] for c in orientation] == [c.get("text") for c in last]:
            problems.append("the orientation is unchanged from the last")
    log.append("audit", "machinery", {"of": ev["id"], "kind": "consciousness", "supported": not problems,
                                      "problems": problems}, tick)
    return ev["id"], tuple(copy.deepcopy(orientation)), held
