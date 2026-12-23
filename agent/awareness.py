"""The supermodule's first run, its plan (once the awareness module; the designer made the
self, awareness and consciousness modules one supermodule: supermodule.py).

Each tick, alongside the specialists, it reads the body sorted the way the agent can act
with it: born and grown parts, each a sense, an effector or part of the architecture,
with what it does; the senses' readings this tick (a message from the chat only as the
fact that one came: the chat stays unreadable); and its own last plan, with what the
effectors have done since (the verb and whether the gate allowed it, never words).

It writes a plan: steps that coordinate the body's parts by their use, each naming a
part, whether it is used as a sense or an effector, and what for, citing the events it
draws on. Only its latest plan is kept (invariant 6: nothing accumulates). The plan sits
in a slot of its own, never competing, and only action receives it, next tick; the
monitor and the self module see it in the next trace. The plan is audited by the
machinery, logged, never blocked: each step's part must be in the body, used as what it
is, and cite only events it was given.
"""
from __future__ import annotations

import re

from typing import Any

from agent import config
from agent.body import spec_of
from agent.bookmark import EventLog
from agent.anatomy import what_the_agent_is
from agent.llm import LLM, LLMResult
from agent.schemas import AwarenessOut
from agent.supermodule import (SOURCE as SUPERMODULE, changes, changes_events, learning,
                               learning_events, process, process_events, recent)

PROMPT = "supermodule_plan_v13"  # the runs in the designer's order: plan, conclude, judge
ROLE = "awareness"  # runs on the specialists' model and takes their tuning
SOURCE = SUPERMODULE
TYPE = "awareness"
OWN_RULE = ("every tick, before anything else acts, from the share of today's token budget left; "
            "no other part uses or proposes it")


def body_view(parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The body sorted into born and grown, and senses, effectors and the architecture."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {
        "born": {"senses": [], "effectors": [], "architecture": []},
        "grown": {"senses": [], "effectors": []},
    }
    for part, params in parts.items():
        spec = spec_of(part)
        origin = "born" if spec.reach == "born" else "grown"
        use = {"sense": "senses", "act": "effectors"}.get(spec.kind, "architecture")
        entry = {"part": part, "does": spec.does, **({"verb": spec.verb} if spec.verb else {}),
                 **({"params": params} if params else {})}
        if part == "processor":  # the designer's: it acts by its own rule, never by a plan or by action
            entry["acts_by_its_own_rule"] = OWN_RULE
        out[origin].setdefault(use, []).append(entry)
    return out


def _a(use: str | None) -> str:
    return {"effector": "an effector", "sense": "a sense"}.get(use or "", f"part of the {use}")


def use_of(part: str) -> str | None:
    spec = spec_of(part)
    if spec is None:
        return None
    return {"sense": "sense", "act": "effector"}.get(spec.kind, "architecture")


def awareness_input(log: EventLog, parts: dict[str, dict[str, Any]], readings: list[dict[str, Any]],
                    messages: list[str], tick: int, environment: dict[str, Any] | None = None) -> dict[str, Any]:
    events = log._events
    last = next((e for e in reversed(events) if e["type"] == TYPE), None)
    since = events.index(last) + 1 if last is not None else 0
    done = [{"event": e["id"], "tick": e["tick"], "verb": e["payload"]["verb"],
             "allowed": e["payload"]["allowed"], **({"reason": e["payload"]["reason"]} if e["payload"].get("reason") else {})}
            for e in events[since:] if e["type"] == "effector"]
    return {
        "body": body_view(parts),
        "readings": [{"event": r["id"], "part": r["payload"]["part"], "reading": r["payload"]["reading"]}
                     for r in readings],
        "messages_arrived": [{"event": m, "part": "user_in"} for m in messages],
        "process": process(log, thinking=True),  # its own latest runs, its last plan and thinking among them
        "learning": learning(log),  # the designer's: signs of its learning, read from the log
        "done_since": done,
        **({"changed": changes(log, tick)} if config.CHANGES else {}),  # the designer's: what is new
        "interest": config.INTEREST,
        "membrane": config.MEMBRANE,  # the designer's: its job follows the membrane
        **({"what_the_agent_is": what_the_agent_is(parts)} if config.SUPERMODULE_KNOWS_AGENT else {}),
        **({"environment": environment} if environment is not None else {}),
    }


# "correct" is left out since the designer's leads: a lead may be corrected.
_REWRITE = re.compile(r"\b(updat\w*|rewrit\w*|re-writ\w*|revis\w*|overwrit\w*|refresh\w*)\b",
                      re.IGNORECASE)


def reads_itself(part: str) -> bool:
    """A sense with nothing for action to do: it reads whether planned or not."""
    spec = spec_of(part)
    return spec is not None and spec.kind == "sense" and not spec.verb


def rewrites(what: str) -> str:
    """The first word in a writer step that says the note is to be changed rather than added to."""
    m = _REWRITE.search(what)
    return m.group(1).lower() if m else ""


async def plan(llm: LLM, payload: dict[str, Any]) -> LLMResult:
    return await llm.call(ROLE, PROMPT, {"own": payload}, AwarenessOut)


def record(log: EventLog, out: AwarenessOut, payload: dict[str, Any], parts: dict[str, dict[str, Any]],
           tick: int) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Log the plan, then audit it (logged, never blocked)."""
    steps = [s.model_dump() for s in out.steps[: config.AWARENESS_MAX_STEPS]]
    sensed = [s["part"] for s in steps if config.PLAN_ACTIONS_ONLY and s["part"] in parts and reads_itself(s["part"])]
    steps = [s for s in steps if s["part"] not in sensed]
    given = {r["event"] for r in payload["readings"]} | {m["event"] for m in payload["messages_arrived"]}
    given |= {d["event"] for d in payload["done_since"]}
    given |= changes_events(payload.get("changed") or [])
    given |= process_events(payload["process"]) | learning_events(payload.get("learning") or {})
    ev = log.append(TYPE, SOURCE, {"steps": steps}, tick)
    problems = ([f"{len(out.steps)} steps, more than {config.AWARENESS_MAX_STEPS}; the rest were dropped"]
                if len(out.steps) > config.AWARENESS_MAX_STEPS else [])
    problems += [f"{p} reads by itself; its step was dropped" for p in sensed]
    for i, s in enumerate(steps, 1):
        if s["part"] not in parts:
            problems.append(f"step {i}: {s['part']} is not in the body")
        elif use_of(s["part"]) != s["use"]:
            problems.append(f"step {i}: {s['part']} is {_a(use_of(s['part']))}, not {_a(s['use'])}")
        if s["part"] == "writer":
            said = rewrites(s["what"])
            if said:
                problems.append(f"step {i}: the writer only adds to its note; this step says \"{said}\"")
        stray = [c for c in s["cites"] if c not in given]
        if stray:
            problems.append(f"step {i} cites events it wasn't given: {', '.join(stray)}")
    if config.CHANGES:  # the designer's: plan from what is new
        problems += [f"step {i} cites nothing from this tick or the last"
                     for i, s in enumerate(steps, 1) if not recent(log, s["cites"], tick)]
        last = (payload["process"].get("plan") or {}).get("steps")
        if steps and last and [(s["part"], s["what"]) for s in steps] == [(s.get("part"), s.get("what")) for s in last]:
            problems.append("the plan is unchanged from the last")
    log.append("audit", "machinery", {"of": ev["id"], "kind": "awareness", "supported": not problems,
                                      "problems": problems}, tick)
    return ev["id"], tuple(steps)
