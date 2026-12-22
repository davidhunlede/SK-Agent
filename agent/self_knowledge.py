"""The self-knowledge document (the designer's): world/outbox/self_knowledge.md.

A corrected claim about the agent stays in the note until the check finds its process shows it;
then it moves out of the note into this document, so what is shown never mixes with what is not.
The claim is the agent's own words; the machinery only moves it. The document is read back from
the log (the latest `self_knowledge_doc` event) by action and perception (the designer's widening
of invariant 6's exception), and it holds at most SELF_KNOWLEDGE_MAX_CHARS, the oldest going first.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from agent import config
from agent.bookmark import EventLog

TYPE = "self_knowledge_doc"
FILE = "self_knowledge.md"


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split()).strip(" .!?;:")


def entries(log: EventLog) -> list[dict[str, Any]]:
    e = next((e for e in reversed(log._events) if e["type"] == TYPE), None)
    return [] if e is None else list(e["payload"]["entries"])


def verified(log: EventLog, note_self: str) -> list[dict[str, Any]]:
    """The corrected claims still in the note that the latest check found to hold, not filed yet."""
    check = next((e for e in reversed(log._events) if e["type"] == "knowledge"), None)
    if check is None:
        return []
    claims = check["payload"].get("self_claims", [])
    held = [c for c in claims if c.get("holds") and _norm(c["text"])]
    failed = [_norm(c["text"]) for c in claims if not c.get("holds") and _norm(c["text"])]
    done = {_norm(x["claim"]) for x in entries(log)}
    said, found = _norm(note_self), []
    for e in log._events:
        if e["type"] != "note":
            continue
        for c in e["payload"].get("corrected", []):
            w, key = c.get("with", "").strip(), _norm(c.get("with", ""))
            if not key or key in done or key not in said or any(f in key for f in failed):
                continue
            covering = [h for h in held if key in _norm(h["text"]) or _norm(h["text"]) in key]
            if covering:
                done.add(key)
                found.append({"claim": w, "why": covering[0].get("why", ""),
                              "cites": list(covering[0].get("sources", []))})
    return found


def add(log: EventLog, outbox: Path, found: list[dict[str, Any]], tick: int | None) -> str:
    """Add the claims to the document and write the file; returns the event id."""
    added = [{**x, "tick": tick} for x in found]
    items, dropped = entries(log) + added, []
    while len(items) > len(added) and sum(len(x["claim"]) for x in items) > config.SELF_KNOWLEDGE_MAX_CHARS:
        dropped.append(items.pop(0)["claim"])
    e = log.append(TYPE, "machinery", {"entries": items, "added": added,
                                       **({"dropped": dropped} if dropped else {})}, tick)
    out = [f"# What the agent knows of itself ({e['id']}, tick {tick})", "",
           "Each claim it corrected that its process was then found to show, in its own words.", ""]
    for x in items:
        out += [f"## {x['claim']}", "", x["why"], "",
                f"Sources: {', '.join(x['cites']) or 'none'} (shown at tick {x.get('tick')})", ""]
    outbox.mkdir(parents=True, exist_ok=True)
    (outbox / FILE).write_text("\n".join(out), encoding="utf-8")
    return e["id"]
