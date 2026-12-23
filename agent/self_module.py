"""The supermodule's third run, its conclusion (once the self module; the designer made the
self, awareness and consciousness modules one supermodule: supermodule.py).

It is given a live view of the monitor: the full trace the monitor is reading, at the
same moment the monitor reads it. It never sees the monitor's report, an integrity
notice that replaced one, or anything it concluded before (each tick fresh: invariant 6).
From that view it concludes itself in a few thoughts, each citing events.

Its thoughts sit in a slot of their own in the shared state, beside the monitor's, and
never compete. Only `action` receives them (it proposes what speech says); the monitor sees them in the next trace. They
are audited against their cited events and the verdict logged, never blocked.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from agent import config
from agent.bookmark import REPORT_TYPES, EventLog, component_view
from agent.consciousness import NEED, WANT
from agent.integrity import VERIFIER_PROMPT
from agent.llm import LLM, LLMResult, Usage
from agent.schemas import SelfOut, VerifierOut
from agent.supermodule import SOURCE as SUPERMODULE

PROMPT = "supermodule_conclude_v12"  # the full trace, under the survival membrane (the designer's)
SHORT_PROMPT = "supermodule_conclude_short_v12"  # the same, told its inputs are shortened, readings whole
THOUGHTS_TYPE = "self_thoughts"


def self_view(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The trace as the self module sees it: everything the monitor reads, except the
    report, a notice that replaced one, and its own earlier thoughts (also where action
    received them)."""
    out = []
    for e in trace:
        if e["type"] in REPORT_TYPES or e["type"] in (THOUGHTS_TYPE, "self_knowing", "knowing"):
            continue
        if e["type"] == "integrity" and e["payload"].get("kind") == "report_rejected":
            continue
        if e["type"] == "specialist_input" and "self" in (e["payload"].get("own") or {}):
            e = copy.deepcopy(e)
            del e["payload"]["own"]["self"]
        out.append(e)
    return out


async def conclude(llm: LLM, trace: list[dict[str, Any]], record: dict[str, Any] | None = None,
                   signs: dict[str, Any] | None = None, agent_is: dict[str, Any] | None = None,
                   leads: list[dict[str, Any]] | None = None,
                   built: dict[str, Any] | None = None) -> LLMResult:
    # The designer's: the self module is told the agent's need and want, in the same words
    # the consciousness module is told, so they can be among what the agent knows of itself.
    payload: dict[str, Any] = {"trace": self_view(trace), "membrane": config.MEMBRANE}  # under the membrane (the designer's)
    if config.SELF_KNOWS_NEED_AND_WANT:
        payload |= {"need": NEED, "want": WANT}
    if record is not None:  # the supermodule's own latest runs (the designer's): its whole process
        payload["process"] = record
    if signs is not None:  # the designer's: signs of its learning, read from the log
        payload["learning"] = signs
    if agent_is is not None:  # the designer's: what the agent is, its whole architecture
        payload["what_the_agent_is"] = agent_is
    if leads is not None:  # the designer's: the claims about itself its process has not shown, to evaluate
        payload["leads"] = leads
    payload.update(built or {})  # the designer's: its knowings, and the claims not yet built into them
    # The designer's: no tally of how its actions served them (perception still gets it).
    return await llm.call("self", SHORT_PROMPT if config.SHORT_TRACE else PROMPT, payload, SelfOut)


@dataclass(frozen=True)
class Thoughts:
    event_id: str
    thoughts: tuple[dict[str, Any], ...]  # {"text", "cites"}
    usage: Usage | None
    thinking: dict[str, Any] | None = None  # the designer's: the thoughts worked into connected thinking


async def audit_and_log(log: EventLog, llm: LLM, out: SelfOut, seen: list[dict[str, Any]],
                        tick: int | None, also: set[str] | frozenset[str] = frozenset()) -> Thoughts:
    """Log the thoughts, then audit them: audited, never blocked."""
    thoughts = [t.model_dump() for t in out.thoughts[: config.SELF_THOUGHTS]]
    problems = []
    if len(out.thoughts) > config.SELF_THOUGHTS:
        problems.append(f"{len(out.thoughts)} thoughts, more than {config.SELF_THOUGHTS}; the rest were dropped")
    elif len(out.thoughts) < (1 if config.SELF_THOUGHTS_UP_TO else config.SELF_THOUGHTS):
        problems.append(f"{len(out.thoughts)} thoughts, fewer than {config.SELF_THOUGHTS}")
    thinking = out.thinking.model_dump() if out.thinking is not None else None
    if thinking is None:
        problems.append("no thinking")
    seen_ids = {e["id"] for e in seen} | set(also)  # and its own record
    for i, t in enumerate(thoughts):
        if not t["cites"]:
            problems.append(f"thought {i + 1} cites no event")
        elif any(c not in seen_ids for c in t["cites"]):
            problems.append(f"thought {i + 1} cites an event outside what it was given")
    if thinking is not None and any(c not in seen_ids for c in thinking["cites"]):
        problems.append("the thinking cites an event outside what it was given")
    ev = log.append(THOUGHTS_TYPE, SUPERMODULE, {"thoughts": thoughts, "read": [e["id"] for e in seen],
                                                 **({"thinking": thinking} if thinking is not None else {})}, tick)
    usage = None
    unsupported: list[int] = []
    thinking_supported: bool | None = None
    if thoughts:
        claims = thoughts + ([thinking] if thinking is not None else [])  # the thinking is checked as one more claim
        shown = {e["id"]: e for e in seen} if config.VERIFY_WHAT_WAS_SEEN else {}
        cited = {c: shown.get(c) or component_view(log.get(c))
                 for t in claims for c in t["cites"] if log.get(c) is not None}
        res = await llm.call("verifier", VERIFIER_PROMPT, {
            "report": " ".join(t["text"] for t in claims), "claims": claims, "cited_events": cited,
        }, VerifierOut)
        usage = res.usage
        verdict: VerifierOut = res.output
        judged = {v.index for v in verdict.claims}
        unsupported = sorted({v.index for v in verdict.claims if not v.supported and v.index < len(thoughts)}
                             | {i for i in range(len(thoughts)) if i not in judged})
        if thinking is not None:
            thinking_supported = any(v.index == len(thoughts) and v.supported for v in verdict.claims)
    log.append("audit", "machinery", {
        "of": ev["id"], "kind": "self",
        "supported": not problems and not unsupported and thinking_supported is not False,
        "unsupported_thoughts": [i + 1 for i in unsupported], "problems": problems,
        **({"thinking_supported": thinking_supported} if thinking is not None else {}),
    }, tick)
    return Thoughts(ev["id"], tuple(thoughts), usage, thinking)
