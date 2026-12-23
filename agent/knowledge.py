"""The designer's measure of the agent's need and want, by amount.

The need is to know itself; how much it knows of itself is how many of the claims about
itself, in the section about itself of its own note (the writer's), hold against what its
own process shows. The want is to know the world; how much it knows of the world is how
many of the claims in the section about the world hold against what has reached it from
the world (its world input: what its parts reach outward). Each time the note changes, the
verifier's model lists the claims in each section and checks each against its evidence.
The amounts stand until the note changes again.

Machinery-only (a `knowledge` event): the agent is told what its need and want are, in
words, never the amounts or how they are counted. Nothing is stored but the counts and the
verdicts, in the log; the note itself is the designer's one exception (invariant 6).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent import config
from agent.supermodule import learning
from agent.bookmark import PRIVATE_TYPES, EventLog, component_view, is_world_input
from agent.llm import LLM, Usage
from agent.schemas import KnowledgeOut

PROMPT = "knowledge_v5"  # the designer's: marks compiled claims circular; its own writing is not evidence
ROLE = "knowledge"  # on the verifier's model and settings
TYPE = "knowledge"
# Never evidence of its process: the monitor's report (hidden from the agent) and its bookkeeping.
_NOT_PROCESS = frozenset({"report", "monitor_begin"})
_INPUTS = ("specialist_input", "awareness_input", "consciousness_input")


@dataclass(frozen=True)
class Amounts:
    need: int  # claims about itself that hold and are not already compiled as knowledge
    want: int  # claims about the world that hold and are not already compiled as knowledge


def amounts(log: EventLog) -> Amounts:
    """How much it knows now: the latest measure, or nothing before the first note."""
    e = next((e for e in reversed(log._events) if e["type"] == TYPE), None)
    return Amounts(0, 0) if e is None else Amounts(e["payload"]["need"], e["payload"]["want"])


# The designer's: the agent's own writing (its note, the knowledge document, the writer's acts, the
# note read back) is not evidence for a claim about itself. It is kept as leads, not proof.
WRITER_VERBS = frozenset({"write_note", "record_knowledge"})


def own_writing(log: EventLog, e: dict[str, Any]) -> bool:
    """Whether an event is the agent's own writing: the note, the knowledge document, a writer act
    (its bid, the gate's record, the result) or perception reading the note back."""
    p = e["payload"] if isinstance(e.get("payload"), dict) else {}
    if e["type"] in ("note", "knowledge_doc", "self_knowledge_doc", "self_knowing", "knowing"):
        return True
    if e["type"] == "sense":
        return p.get("part") == "writer"
    if e["type"] == "bid":
        return p.get("part") == "writer" or (p.get("action") or {}).get("verb") in WRITER_VERBS
    if e["type"] == "effector":
        return p.get("verb") in WRITER_VERBS
    if e["type"] == "effector_result":
        return any(x["type"] == "effector" and x["payload"].get("bid_id") == p.get("bid_id")
                   and x["payload"].get("verb") in WRITER_VERBS for x in log._events)
    return False


def leads(log: EventLog) -> list[dict[str, Any]]:
    """The designer's: the claims about itself in its latest checked note that its process has not
    shown: subjects it must verify and correct."""
    if not config.SELF_EVIDENCE_NOT_OWN_WRITING:
        return []
    at = next((i for i in range(len(log._events) - 1, -1, -1) if log._events[i]["type"] == TYPE), -1)
    checked = log._events[at]["payload"].get("self_claims", []) if at >= 0 else []
    # Claims the designer restored since that check are leads at once: deleted, never replaced.
    restored = [{"text": t, "holds": False, "why": "an earlier correction deleted it without a replacement"}
                for e in log._events[at + 1:] if e["type"] == "note"
                for t in e["payload"].get("restored_leads", [])]
    # Only those the note still says: a lead corrected or taken out since the measure is no longer one.
    note = next((e for e in reversed(log._events) if e["type"] == "note"), None)
    said = " ".join(str((note or {}).get("payload", {}).get("self", "")).lower().split())
    return [{"claim": c["text"], "not_shown_because": c.get("why", "")}
            for c in checked + restored if not c.get("holds")
            and (note is None or " ".join(c["text"].lower().split()) in said)]


def evidence(log: EventLog, note_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Its process (the recent events of its own loop, inputs listed by name) and its
    world input (the recent events that reached it from the world), up to the note."""
    upto = log.index_of(note_id)
    process: list[dict[str, Any]] = []
    world: list[dict[str, Any]] = []
    for e in reversed(log._events[:upto]):  # newest first, and only as many as are kept
        if len(process) >= config.KNOWLEDGE_PROCESS_EVENTS and len(world) >= config.AUDIT_WORLD_EVENTS:
            break
        if is_world_input(e):  # the chat and the outward senses: the world
            if len(world) < config.AUDIT_WORLD_EVENTS:
                world.append(component_view(e))
            continue
        if e["type"] in PRIVATE_TYPES or e["type"] in _NOT_PROCESS:
            continue
        if len(process) >= config.KNOWLEDGE_PROCESS_EVENTS:
            continue
        if config.SELF_EVIDENCE_NOT_OWN_WRITING and own_writing(log, e):
            continue  # the designer's: its own writing is a lead, never evidence
        e = component_view(e)
        if e["type"] in _INPUTS and isinstance(e["payload"].get("own"), dict):
            e["payload"] = {**{k: v for k, v in e["payload"].items() if k != "own"},
                            "input": sorted(e["payload"]["own"])}
        process.append(e)
    return process[::-1], world[::-1]


async def measure(log: EventLog, llm: LLM, note: dict[str, Any], tick: int | None) -> Usage:
    """Check the note's claims and log the amounts (machinery-only)."""
    process, world = evidence(log, note["id"])
    res = await llm.call(ROLE, PROMPT, {
        "about_itself": note["payload"]["self"], "its_process": process, "its_learning": _learning(log),
        "about_the_world": note["payload"]["world"], "world_input": world,
        **({"compiled": [{"claim": x["claim"], "knowledge": x["knowledge"]} for x in compiled(log)]}
           if config.KNOWLEDGE_DOC and config.KNOWLEDGE_DOC_NO_CIRCULAR else {}),
    }, KnowledgeOut)
    out: KnowledgeOut = res.output
    selfc = [c.model_dump() for c in out.self_claims]
    worldc = [c.model_dump() for c in out.world_claims]
    log.append(TYPE, "machinery", {
        # the designer's: a claim already compiled as knowledge (circular) is not counted
        "note": note["id"], "need": need_of(log, selfc), "want": want_of(log, worldc),
        "self_claims": selfc, "world_claims": worldc,
    }, tick)
    return res.usage


def _learning(log: EventLog) -> dict[str, Any]:
    """The signs of its learning, as evidence: without the note's own claims (its writing)."""
    signs = learning(log)
    if config.SELF_EVIDENCE_NOT_OWN_WRITING and signs.get("knowledge"):
        signs = {**signs, "knowledge": {k: v for k, v in signs["knowledge"].items()
                                        if k not in ("self_claims", "world_claims")}}
    return signs


def counted(claims: list[dict[str, Any]]) -> int:
    """How many claims hold and are not circular (already compiled as knowledge)."""
    return sum(1 for c in claims if c["holds"] and not c.get("circular"))


def need_of(log: EventLog, claims: list[dict[str, Any]]) -> int:
    """The designer's: what it knows of itself is every claim filed in the self-knowledge document,
    with those newly shown in the note, so the need does not fall when shown claims move out."""
    e = next((e for e in reversed(log._events) if e["type"] == "self_knowledge_doc"), None)
    if not config.SELF_KNOWLEDGE_DOC or e is None:
        return counted(claims)
    filed = {_plain(x["claim"]) for x in e["payload"]["entries"]}
    return len(filed) + counted([c for c in claims if _plain(c.get("text", "")) not in filed])


def want_of(log: EventLog, claims: list[dict[str, Any]]) -> int:
    """The same for the world: every claim in the knowledge document, with those newly shown."""
    e = next((e for e in reversed(log._events) if e["type"] == "knowledge_doc"), None)
    if not (config.KNOWLEDGE_DOC and config.KNOWLEDGE_FILED_BY_MACHINERY) or e is None:
        return counted(claims)
    filed = {_plain(x["claim"]) for x in e["payload"]["entries"]}
    return len(filed) + counted([c for c in claims if _plain(c.get("text", "")) not in filed])


def _plain(text: str) -> str:
    return " ".join(str(text).lower().split()).strip(" .!?;:")


def compiled(log: EventLog) -> list[dict[str, Any]]:
    """The knowledge document as it stands (the latest knowledge_doc event's entries)."""
    e = next((e for e in reversed(log._events) if e["type"] == "knowledge_doc"), None)
    world = [] if e is None else list(e["payload"]["entries"])
    mine = next((e for e in reversed(log._events) if e["type"] == "self_knowledge_doc"), None)
    return world + [{"claim": x["claim"], "knowledge": x["claim"]}
                    for x in ([] if mine is None else mine["payload"]["entries"])]


def proportion(a: Amounts) -> float:
    """The designer's: the proportion follows need against want, (need + 1) / (want + 1),
    within the bounds; 1 while both are nothing."""
    p = (a.need + 1) / (a.want + 1)
    return min(config.WORLD_PROPORTION_MAX, max(config.WORLD_PROPORTION_MIN, p))
