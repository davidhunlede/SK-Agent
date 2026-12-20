"""The knowledge document (the designer's): world/outbox/knowledge.md.

After each checked note, the claims that held (the designer's `knowledge` measure) are the
knowing the note details. The agent records, through its writer's `record_knowledge`, the
knowledge that composes each: in its own words, quoting what its sources say. The document
grows; past KNOWLEDGE_DOC_MAX_CHARS it is full and may be condensed. It is read back from the
log (the latest `knowledge_doc` event), so it survives a restart, and action and perception
get it each tick with the note (the designer's widening of invariant 6's exception). Each
addition is audited against its cited events alongside the next monitor, logged, never blocked.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent import config
from agent.bookmark import PRIVATE_TYPES, EventLog, component_view
from agent.integrity import VERIFIER_PROMPT
from agent.llm import LLM, Usage
from agent.schemas import VerifierOut

TYPE = "knowledge_doc"
VERB = "record_knowledge"
FILE = "knowledge.md"
_CHAT = frozenset({"user_message", "guest_message", "utterance"})


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def entries(log: EventLog) -> list[dict[str, Any]]:
    """The document as it stands: the latest knowledge_doc event's entries, or none."""
    e = next((e for e in reversed(log._events) if e["type"] == TYPE), None)
    return [] if e is None else list(e["payload"]["entries"])


def size(items: list[dict[str, Any]]) -> int:
    return sum(len(x["claim"]) + len(x["knowledge"]) for x in items)


def _excerpt(log: EventLog, eid: str) -> dict[str, Any] | None:
    e = log.get(eid)
    if e is None or e["type"] in PRIVATE_TYPES:
        return None
    if e["type"] in _CHAT:  # the chat stays unreadable: only that it was said
        return {"type": e["type"]}
    view = component_view(e)
    text = json.dumps(view["payload"], ensure_ascii=False)
    cut = config.KNOWLEDGE_DOC_QUOTE_CHARS
    return {"type": view["type"], "source": view["source"],
            "says": text if len(text) <= cut else text[:cut] + "…"}


# The designer's: knowing that rests only on the agent's own writing (its note, this document,
# the writer's acts, or reading them back) is circular. It shows only that something was
# written, not the knowledge behind it, so it is not offered for recording and can't be recorded.
WRITER_VERBS = frozenset({"write_note", VERB})


def circular(log: EventLog, eid: str) -> bool:
    """Whether an event is the agent's own writing: the note, this document, a writer act (its
    bid, the gate's record, the result) or the writer's reading of them back."""
    e = log.get(eid)
    if e is None:
        return False
    p = e["payload"] if isinstance(e["payload"], dict) else {}
    if e["type"] in ("note", TYPE):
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


def only_own_writing(log: EventLog, sources: list[str]) -> bool:
    """A claim is circular when it has sources and every one is the agent's own writing."""
    return bool(sources) and all(circular(log, s) for s in sources)


def _held(log: EventLog) -> list[tuple[str, dict[str, Any]]]:
    """The claims of the latest checked note that held and have no entry yet."""
    k = next((e for e in reversed(log._events) if e["type"] == "knowledge"), None)
    if k is None:
        return []
    done = {_norm(x["claim"]) for x in entries(log)}
    return [(section, c) for section, key in (("self", "self_claims"), ("world", "world_claims"))
            for c in k["payload"].get(key, []) if c.get("holds") and _norm(c["text"]) not in done]


def circular_claims(log: EventLog) -> list[dict[str, Any]]:
    """The claims that held but rest only on the agent's own writing: not offered."""
    if not config.KNOWLEDGE_DOC_NO_CIRCULAR:
        return []
    return [{"claim": c["text"], "section": section, "sources": list(c.get("sources", []))}
            for section, c in _held(log) if only_own_writing(log, list(c.get("sources", [])))]


def to_record(log: EventLog) -> list[dict[str, Any]]:
    """The knowing not yet recorded: each claim of the latest checked note that held and has no
    entry, with what its sources say; with the designer's KNOWLEDGE_DOC_NO_CIRCULAR, not a
    claim that rests only on the agent's own writing."""
    pending = []
    for section, c in _held(log):
        if config.KNOWLEDGE_DOC_NO_CIRCULAR and only_own_writing(log, list(c.get("sources", []))):
            continue
        sources = {s: x for s in c.get("sources", []) if (x := _excerpt(log, s)) is not None}
        pending.append({"claim": c["text"], "section": section, "why_it_holds": c.get("why", ""),
                        "sources": sources})
    return pending


def offer(log: EventLog) -> dict[str, Any]:
    """What action is given with the writer: the document and the knowing still to record."""
    items = entries(log)
    return {"knowledge_document": {"entries": items, "chars": size(items),
                                   "max_chars": config.KNOWLEDGE_DOC_MAX_CHARS},
            "to_record": to_record(log),
            **({"not_offered_circular": [x["claim"] for x in circ]} if (circ := circular_claims(log)) else {})}


def render(items: list[dict[str, Any]], event_id: str, tick: int | None) -> str:
    out = [f"# What the agent knows ({event_id}, tick {tick})", "",
           "The knowledge behind each claim of its note that held, in its own words, with its sources.", ""]
    for x in items:
        out += [f"## {x['claim']}", "", x["knowledge"], "",
                f"Sources: {', '.join(x['cites']) or 'none'} (recorded at tick {x.get('tick')})", ""]
    return "\n".join(out)


def record(log: EventLog, outbox: Path, args: dict[str, Any], tick: int | None) -> str:
    """The effector: add entries (or, with condense, replace them all with a shorter set)."""
    given = args.get("entries") or []
    if not isinstance(given, list) or not given:
        raise ValueError('give "entries": [{"claim", "knowledge", "cites"}]')
    condense = args.get("condense") in (True, "true", "True", 1, "1")
    new = []
    for g in given:
        g = g if isinstance(g, dict) else {}
        claim, knowledge = str(g.get("claim", "")).strip(), str(g.get("knowledge", "")).strip()
        cites = [str(c) for c in (g.get("cites") or [])]
        if not claim or not knowledge:
            raise ValueError("each entry needs a claim and the knowledge behind it")
        if not cites:
            raise ValueError(f"the entry for {claim[:60]!r} cites no source")
        missing = [c for c in cites if log.get(c) is None]
        if missing:
            raise ValueError(f"no such event: {', '.join(missing)}")
        if config.KNOWLEDGE_DOC_NO_CIRCULAR and only_own_writing(log, cites):
            raise ValueError(f"the entry for {claim[:60]!r} cites only the agent's own writing (its note, this "
                             "document or the writer's acts): that shows something was written, not the "
                             "knowledge behind it; cite what it was learned from")
        new.append({"claim": claim, "knowledge": knowledge, "cites": cites, "tick": tick})
    old = entries(log)
    if condense:
        full_at = int(config.KNOWLEDGE_DOC_MAX_CHARS * config.WRITER_CONDENSE_AT)
        if size(old) < full_at:
            raise ValueError(f"the document holds {size(old)} characters: it can be condensed only once it "
                             f"holds {full_at}; add to it instead")
        if size(new) >= size(old):
            raise ValueError(f"condensing must make it shorter than its {size(old)} characters")
        items, added = new, new
    else:
        done = {_norm(x["claim"]) for x in old}
        added = [x for x in new if _norm(x["claim"]) not in done]
        if not added:
            raise ValueError("the document already records each of these")
        items = old + added
        if size(items) > config.KNOWLEDGE_DOC_MAX_CHARS:
            raise ValueError(f"the document is full ({size(old)} of {config.KNOWLEDGE_DOC_MAX_CHARS} characters): "
                             'condense it first, with "condense": true and shorter entries')
    e = log.append(TYPE, "writer", {"entries": items, "added": added,
                                    "how": "condensed" if condense else "added"}, tick)
    outbox.mkdir(parents=True, exist_ok=True)
    (outbox / FILE).write_text(render(items, e["id"], tick), encoding="utf-8")
    return f"{FILE} {e['id']}: {'condensed to' if condense else 'added'} {len(added)} entr{'y' if len(added) == 1 else 'ies'}"


async def audit(log: EventLog, llm: LLM, doc: dict[str, Any], tick: int | None) -> Usage | None:
    """Check each added entry's knowledge against its cited events: logged, never blocked."""
    added = doc["payload"]["added"]
    claims = [{"text": x["knowledge"], "cites": x["cites"]} for x in added]
    cited = {c: component_view(log.get(c)) for x in claims for c in x["cites"] if log.get(c) is not None}
    res = await llm.call("verifier", VERIFIER_PROMPT, {
        "report": " ".join(x["text"] for x in claims), "claims": claims, "cited_events": cited,
    }, VerifierOut)
    out: VerifierOut = res.output
    judged = {v.index: v.supported for v in out.claims}
    unsupported = [i + 1 for i in range(len(claims)) if not judged.get(i, False)]
    log.append("audit", "machinery", {"of": doc["id"], "kind": "knowledge_doc", "supported": not unsupported,
                                      "entries": len(claims), "unsupported_entries": unsupported}, tick)
    return res.usage
