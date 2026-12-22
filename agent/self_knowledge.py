"""The self-knowledge document (the designer's): world/outbox/self_knowledge.md.

A claim about the agent that the check finds its process shows goes straight here and leaves the
note, so what is shown never mixes with what is not. The claim is the agent's own words; the
machinery only moves it. The document is read back from the log (the latest `self_knowledge_doc`
event) by action and perception (the designer's widening of invariant 6's exception), and it holds
at most SELF_KNOWLEDGE_MAX_CHARS, the oldest going first.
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


def verified(log: EventLog, note_self: str, circular_too: bool = False) -> list[dict[str, Any]]:
    """The claims in the note's self section that the latest check found to hold. A circular one
    says what is compiled already, so it is not filed again (`circular_too` for the first filing,
    when what it repeated has just left the knowledge document)."""
    check = next((e for e in reversed(log._events) if e["type"] == "knowledge"), None)
    if check is None:
        return []
    done = {_norm(x["claim"]) for x in entries(log)}
    lines, found = note_self.split("\n"), []
    for c in check["payload"].get("self_claims", []):
        text, key = str(c.get("text", "")).strip(), _norm(c.get("text", ""))
        if not c.get("holds") or not key or key in done or (c.get("circular") and not circular_too):
            continue
        if any(text in line or _norm(line) == key for line in lines):  # in the note, so it can leave it
            done.add(key)
            found.append({"claim": text, "why": c.get("why", ""), "cites": list(c.get("sources", []))})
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
           "Each claim about itself that its process was found to show, in its own words.", ""]
    for x in items:
        out += [f"## {x['claim']}", "", x["why"], "",
                f"Sources: {', '.join(x['cites']) or 'none'} (shown at tick {x.get('tick')})", ""]
    outbox.mkdir(parents=True, exist_ok=True)
    (outbox / FILE).write_text("\n".join(out), encoding="utf-8")
    return e["id"]
