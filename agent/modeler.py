"""The central modeler (the designer's addition), inside the survival membrane.

`morphology` proposes changes to the body (grow, prune or tune a part) as design bids.
They no longer compete for the regulator's attention: each tick that has proposals,
they are sent here. The central modeler reads them with every past proposal and its
own past decisions (all from the log), the whole architecture (palette, body plan,
what no part may do, the recent history of changes and refusals, realized dE per part)
and the body's recent effects, under the membrane's condition (`config.MEMBRANE`).

It writes an analysis of the body's capacity to interact with the world and manage its
internal processes, each claim citing events, and decides at most one change to a
palette part. Its decision is a design bid from "central_modeler": it is listed in the
tick's token and acted on first, through the builder, like any body change (invariants
9, 12, 13). The born architecture can't be pruned or tuned; the builder refuses it.
Its analysis is audited against its cited events and the verdict logged, never blocked.
It runs on the monitor's model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent import config
from agent.bookmark import EventLog, component_view
from agent.integrity import VERIFIER_PROMPT
from agent.llm import LLM, LLMResult, Usage
from agent.schemas import ModelerOut, VerifierOut

PROMPT = "modeler_v2"
ROLE = "modeler"
SOURCE = "central_modeler"
TYPE = "modeler"
EFFECT_TYPES = ("effector", "effector_result", "refusal", "wish", "body", "body_request",
                "approval", "decline", "integrity", "sense")


def modeler_input(log: EventLog, architecture: dict[str, Any], proposals: list[dict[str, Any]],
                  bid_events: dict[str, str]) -> dict[str, Any]:
    events = log._events
    past = [{"event": e["id"], "tick": e["tick"], "id": e["payload"]["id"],
             "content": e["payload"]["content"], "action": e["payload"]["action"]}
            for e in events if e["type"] == "bid" and e["source"] == "morphology"
            and e["payload"]["kind"] == "design" and e["payload"]["id"] not in bid_events]
    decisions = [{"event": e["id"], "tick": e["tick"], "decision": e["payload"]["decision"]}
                 for e in events if e["type"] == TYPE]
    effects = [component_view(e) for e in events if e["type"] in EFFECT_TYPES][-config.MODELER_RECENT_EFFECTS:]
    return {
        "membrane": config.MEMBRANE,
        "proposals": [{"event": bid_events[b["id"]], "id": b["id"], "content": b["content"],
                       "action": b["action"], "cites": b["cites"]} for b in proposals],
        "past_proposals": past[-config.MODELER_PAST_PROPOSALS:],
        "past_decisions": decisions[-config.MODELER_PAST_PROPOSALS:],
        "architecture": architecture,
        "recent_effects": effects,
    }


async def decide(llm: LLM, payload: dict[str, Any]) -> LLMResult:
    return await llm.call(ROLE, PROMPT, {"own": payload}, ModelerOut)


@dataclass(frozen=True)
class Decision:
    event_id: str
    bid: dict[str, Any] | None  # the design bid it makes, or None
    usage: Usage | None
    analysis: tuple[dict[str, Any], ...] = ()  # to audit, later in the tick


async def record(log: EventLog, llm: LLM, out: ModelerOut, payload: dict[str, Any],
                 bid_id: str, tick: int, audit: bool = True) -> Decision:
    """Log the analysis and decision, make the decision a design bid, and audit the
    analysis against its cited events (logged, never blocked). With audit=False the
    audit is left to `audit_analysis`, so the loop can run it later, alongside the
    monitor (the designer's change: the tick waits for no audit before it acts)."""
    analysis = [c.model_dump() for c in out.analysis]
    d = out.decision
    ev = log.append(TYPE, SOURCE, {"analysis": analysis, "decision": d.model_dump(),
                                   "read": [p["event"] for p in payload["proposals"]]}, tick)
    bid = None
    if d.verb != "none" and d.part.strip():
        cites = [p["event"] for p in payload["proposals"] if p["id"] in d.proposals] or [ev["id"]]
        bid = {"id": bid_id, "source": SOURCE, "part": None, "kind": "design",
               "content": f"{d.verb} {d.part}",
               "action": {"verb": d.verb, "args": {"part": d.part, "reason": d.reason,
                                                   "params": {p.name: p.value for p in d.params}}},
               "cites": cites}
        log.append("bid", SOURCE, bid, tick)
    if not audit:
        return Decision(ev["id"], bid, None, tuple(analysis))
    usage = await audit_analysis(log, llm, analysis, ev["id"], tick)
    return Decision(ev["id"], bid, usage)


async def audit_analysis(log: EventLog, llm: LLM, analysis: list[dict[str, Any]] | tuple[dict[str, Any], ...],
                         event_id: str, tick: int | None) -> Usage | None:
    """Check the central modeler's analysis against its cited events; log the verdict."""
    analysis = list(analysis)
    usage = None
    problems = [f"claim {i + 1} cites no event" for i, c in enumerate(analysis) if not c["cites"]]
    unsupported: list[int] = []
    if analysis:
        cited = {c: component_view(log.get(c)) for a in analysis for c in a["cites"] if log.get(c) is not None}
        res = await llm.call("verifier", VERIFIER_PROMPT, {
            "report": " ".join(a["text"] for a in analysis), "claims": analysis, "cited_events": cited,
        }, VerifierOut)
        usage = res.usage
        verdict: VerifierOut = res.output
        judged = {v.index for v in verdict.claims}
        unsupported = sorted({v.index for v in verdict.claims if not v.supported}
                             | {i for i in range(len(analysis)) if i not in judged})
    log.append("audit", "machinery", {
        "of": event_id, "kind": "modeler", "supported": not problems and not unsupported,
        "unsupported_claims": [i + 1 for i in unsupported], "problems": problems,
    }, tick)
    return usage
