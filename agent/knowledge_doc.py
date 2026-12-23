"""The knowledge document (the designer's): world/outbox/knowledge.md.

After each checked note, the claims that held (the designer's `knowledge` measure) are the
knowing the note details. The agent records, through its writer's `record_knowledge`, the
knowledge that composes each: in its own words, quoting what its sources say. The document
grows; past KNOWLEDGE_DOC_MAX_CHARS new entries remove as many characters from the oldest as they need. It is read back from the
log (the latest `knowledge_doc` event), so it survives a restart, and action and perception
get it each tick with the note (the designer's widening of invariant 6's exception). Each
addition is audited against its cited events alongside the next monitor, logged, never blocked.
"""
from __future__ import annotations

import json
import re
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


# The designer's: a claim that speaks of the user, the designer or the agent itself is not about the
# world, whichever section of the note it stood in. ("type I" and "World War I" are not the agent.)
_ABOUT_US = re.compile(r"\b(?:[Tt]he (?:user|designer|agent)|[Tt]his agent|[Mm]y|[Mm]yself|me|"
                       r"(?<![Tt]ype )(?<!War )I(?=['\u2019 ][a-z]))\b")


def about_us(claim: str) -> bool:
    return _ABOUT_US.search(str(claim)) is not None


def entries(log: EventLog) -> list[dict[str, Any]]:
    """The document as it stands: the latest knowledge_doc event's entries, or none."""
    e = next((e for e in reversed(log._events) if e["type"] == TYPE), None)
    return [] if e is None else list(e["payload"]["entries"])


def size(items: list[dict[str, Any]]) -> int:
    return sum(len(x["claim"]) + len(x["knowledge"]) + sum(map(len, x.get("quotes", []))) for x in items)


def _web_text(log: EventLog, eid: str) -> str | None:
    """The text a web_read or inbox event read (NOTE_SENSES), or None if the event is no such reading."""
    from agent.body import read_sections

    e = log.get(eid)
    return "\n".join(x["text"] for x in read_sections(e)) or None if e is not None else None


def _reading(log: EventLog, eid: str) -> dict[str, Any]:
    from agent.body import read_sections

    sections = read_sections(log.get(eid))
    where = "url" if "url" in sections[0] else "file"
    return {where: ", ".join(str(x[where]) for x in sections), "text": _web_text(log, eid)}


def _quote_problem(log: EventLog, claim: str, cites: list[str], quotes: list[str]) -> str | None:
    """Why the entry's quotes do not quote the pages and inbox files it references, or None."""
    read = {c: _norm(t) for c in cites if (t := _web_text(log, c)) is not None}
    if not read:  # a claim held from readings must cite, and so quote, at least one of them
        held = next((c for _, c in _held(log, recorded_too=True) if _norm(c["text"]) == _norm(claim)), {})
        if any(_web_text(log, s) is not None for s in held.get("sources", [])):
            return "it rests on a page or file it read: cite that reading and quote it"
        return None
    for q in map(_norm, quotes):
        if len(q) > config.KNOWLEDGE_DOC_WEB_QUOTE_MAX:
            return f"a quote is over {config.KNOWLEDGE_DOC_WEB_QUOTE_MAX} characters"
        if not any(q in t and len(q) >= min(config.KNOWLEDGE_DOC_WEB_QUOTE_MIN, len(t)) for t in read.values()):
            return (f"{q[:60]!r} is not {config.KNOWLEDGE_DOC_WEB_QUOTE_MIN} characters or more, word for word, "
                    "of a section it cites")
    unquoted = [c for c, t in read.items() if not any(_norm(q) in t for q in quotes)]
    return f"no quote from {', '.join(unquoted)}" if unquoted else None


def _excerpt(log: EventLog, eid: str) -> dict[str, Any] | None:
    e = log.get(eid)
    if e is None or e["type"] in PRIVATE_TYPES:
        return None
    if e["type"] in _CHAT:  # the chat stays unreadable: only that it was said
        return {"type": e["type"]}
    if config.KNOWLEDGE_DOC_QUOTE_WEB and _web_text(log, eid) is not None:
        return {"type": "sense", "source": log.get(eid)["payload"]["part"], "quote_from": f'readings["{eid}"]'}
    view = component_view(e)
    text = json.dumps(view["payload"], ensure_ascii=False)
    cut = config.KNOWLEDGE_DOC_QUOTE_CHARS
    return {"type": view["type"], "source": view["source"],
            "says": text if len(text) <= cut else text[:cut] + "…"}


def _held(log: EventLog, recorded_too: bool = False) -> list[tuple[str, dict[str, Any]]]:
    """The claims of the latest checked note that held (and have no entry yet, unless recorded_too)."""
    k = next((e for e in reversed(log._events) if e["type"] == "knowledge"), None)
    if k is None:
        return []
    done = set() if recorded_too else {_norm(x["claim"]) for x in entries(log)}
    sections = (("self", "self_claims"), ("world", "world_claims"))
    if config.KNOWLEDGE_DOC_WORLD_ONLY and not recorded_too:
        sections = sections[1:]
    world_only = config.KNOWLEDGE_DOC_WORLD_ONLY and not recorded_too
    return [(section, c) for section, key in sections
            for c in k["payload"].get(key, []) if c.get("holds") and _norm(c["text"]) not in done
            if not (world_only and about_us(c.get("text", "")))]


def circular_claims(log: EventLog) -> list[dict[str, Any]]:
    """The claims that held but the check marked circular, already compiled as knowledge: not offered."""
    if not config.KNOWLEDGE_DOC_NO_CIRCULAR:
        return []
    return [{"claim": c["text"], "section": section, "sources": list(c.get("sources", []))}
            for section, c in _held(log, recorded_too=True)
            if c.get("circular") and not (config.KNOWLEDGE_DOC_WORLD_ONLY and section == "self")]


def to_record(log: EventLog) -> list[dict[str, Any]]:
    """The knowing not yet recorded: each claim of the latest checked note that held and has no
    entry, with what its sources say; with the designer's KNOWLEDGE_DOC_NO_CIRCULAR, not a
    claim the check marked circular, already compiled as knowledge."""
    pending = []
    for section, c in _held(log):
        if config.KNOWLEDGE_DOC_NO_CIRCULAR and c.get("circular"):
            continue
        sources = {s: x for s in c.get("sources", []) if (x := _excerpt(log, s)) is not None}
        pending.append({"claim": c["text"], "section": section, "why_it_holds": c.get("why", ""),
                        "sources": sources})
    return pending


def to_file(log: EventLog, note_world: str, circular_too: bool = False) -> list[dict[str, Any]]:
    """The claims in the note's world section that the latest check found to hold, to move into the
    document (`circular_too` for the first filing, when the document may not yet hold them)."""
    lines, done, found = note_world.split("\n"), {_plain(x["claim"]) for x in entries(log)}, []
    for section, c in _held(log):
        text, key = str(c.get("text", "")).strip(), _plain(c.get("text", ""))
        if section != "world" or not key or key in done or (c.get("circular") and not circular_too):
            continue
        if any(text in line or _plain(line) == key for line in lines):  # in the note, so it can leave it
            done.add(key)
            found.append({"claim": text, "knowledge": c.get("why", ""),
                          "cites": [s for s in c.get("sources", []) if log.get(s) is not None]})
    return found


def left_in_note(log: EventLog, note_world: str, found: list[dict[str, Any]]) -> str:
    """The note's world section without what is in the document, and without repeated lines."""
    lines = note_world.split("\n")
    for x in found:
        lines = [line.replace(x["claim"], "").strip() if x["claim"] in line else
                 ("" if _plain(line) == _plain(x["claim"]) else line) for line in lines]
    seen = {_plain(x["claim"]) for x in [*entries(log), *found]}
    kept = []
    for line in lines:
        key = _plain(line)
        if key and key not in seen:
            kept.append(line)
            seen.add(key)
    return "\n".join(kept)


def add(log: EventLog, outbox: Path, found: list[dict[str, Any]], tick: int | None) -> str:
    """The machinery files the claims; the oldest entries make room, as for any entry."""
    old = entries(log)
    added = [{**x, "tick": tick} for x in found]
    items, dropped = _make_room(old + added, len(old))
    e = log.append(TYPE, "machinery", {"entries": items, "added": added, "how": "filed",
                                       **({"dropped": dropped} if dropped else {})}, tick)
    outbox.mkdir(parents=True, exist_ok=True)
    (outbox / FILE).write_text(render(items, e["id"], tick), encoding="utf-8")
    return e["id"]


def _plain(text: str) -> str:
    return _norm(text).strip(" .!?;:")


def offer(log: EventLog) -> dict[str, Any]:
    """What action is given with the writer: the document and the knowing still to record."""
    items = entries(log)
    pending = to_record(log)
    readings = {s: _reading(log, s)
                for x in pending for s in x["sources"] if config.KNOWLEDGE_DOC_QUOTE_WEB and _web_text(log, s)}
    return {**({"readings": readings} if readings else {}),
            "knowledge_document": {"entries": items, "chars": size(items),
                                   "max_chars": config.KNOWLEDGE_DOC_MAX_CHARS},
            "to_record": pending,
            **({"not_offered_circular": [x["claim"] for x in circ]} if (circ := circular_claims(log)) else {})}


def render(items: list[dict[str, Any]], event_id: str, tick: int | None) -> str:
    out = [f"# What the agent knows ({event_id}, tick {tick})", "",
           "The knowledge behind each claim of its note that held, with its sources.", ""]
    for x in items:
        out += [f"## {x['claim']}", "", x["knowledge"], "",
                *[line for q in x.get("quotes", []) for line in (f"> {' '.join(q.split())}", "")],
                f"Sources: {', '.join(x['cites']) or 'none'} (recorded at tick {x.get('tick')})", ""]
    return "\n".join(out)


def _make_room(items: list[dict[str, Any]], old: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove from the oldest entries only as many sentences as the new ones need room for: from an
    entry's knowledge, then its quotes; an entry with too little left goes whole. `old`: how many of the
    items were there before (the new ones are never cut)."""
    from agent.body import trim_oldest

    items, dropped = [dict(x) for x in items], []
    while old and (excess := size(items) - config.KNOWLEDGE_DOC_MAX_CHARS) > 0:
        x = items[0]
        if excess >= size([x]) - len(x["claim"]):  # nothing would be left behind its claim
            items.pop(0)
            old -= 1
            dropped.append({"claim": x["claim"], "removed": size([x]), "whole": True})
            continue
        x["knowledge"], gone = trim_oldest(x["knowledge"], excess)
        removed = gone
        left = excess - len(gone)
        quotes = []
        for q in x.get("quotes", []):
            if left > 0:
                q, cut = trim_oldest(q, left)
                removed, left = f"{removed} {cut}".strip(), left - len(cut)
            if q:
                quotes.append(q)
        if "quotes" in x:
            x["quotes"] = quotes
        if not x["knowledge"] and not quotes:  # its last sentence went: the whole entry goes
            items.pop(0)
            old -= 1
            dropped.append({"claim": x["claim"], "removed": len(removed), "text": removed, "whole": True})
            continue
        dropped.append({"claim": x["claim"], "removed": len(removed), "text": removed, "whole": False})
    return items, dropped


def self_claims(log: EventLog) -> set[str]:
    """Every claim a check has read as being about the agent, and never as about the world."""
    mine: set[str] = set()
    world: set[str] = set()
    for e in log._events:
        if e["type"] == "knowledge":
            mine |= {_norm(c["text"]) for c in e["payload"].get("self_claims", [])}
            world |= {_norm(c["text"]) for c in e["payload"].get("world_claims", [])}
    return mine - world


def remove_self_entries(log: EventLog, outbox: Path, tick: int | None) -> None:
    """The designer's: the document keeps claims about the world only: none a check read as about
    the agent, and none that speaks of the user or the agent."""
    mine, items = self_claims(log), entries(log)
    gone = [x["claim"] for x in items if _norm(x["claim"]) in mine or about_us(x["claim"])]
    kept = [x for x in items if x["claim"] not in gone]
    if len(kept) == len(items):
        return
    e = log.append(TYPE, "machinery", {
        "entries": kept, "added": [], "how": "pruned_self", "by": "designer",
        "removed": gone}, tick)
    outbox.mkdir(parents=True, exist_ok=True)
    (outbox / FILE).write_text(render(kept, e["id"], tick), encoding="utf-8")


def record(log: EventLog, outbox: Path, args: dict[str, Any], tick: int | None) -> str:
    """The effector: add entries (or, with condense, replace them all with a shorter set)."""
    given = args.get("entries") or []
    if not isinstance(given, list) or not given:
        raise ValueError('give "entries": [{"claim", "knowledge", "cites"}]')
    condense = args.get("condense") in (True, "true", "True", 1, "1")
    circular_now = {_norm(x["claim"]) for x in circular_claims(log)}
    new: list[dict[str, Any]] = []
    refused: list[dict[str, str]] = []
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
        if config.KNOWLEDGE_DOC_NO_CIRCULAR and _norm(claim) in circular_now:
            raise ValueError(f"the claim {claim[:60]!r} is circular: it has already been compiled as knowledge")
        raw = g.get("quotes") or []
        quotes = [t for q in (raw if isinstance(raw, list) else [raw]) if (t := str(q).strip().strip('"\u201c\u201d').strip())]
        if config.KNOWLEDGE_DOC_QUOTE_WEB and (why := _quote_problem(log, claim, cites, quotes)):
            refused.append({"claim": claim, "why": why})
            continue
        new.append({"claim": claim, "knowledge": knowledge, "cites": cites, "tick": tick,
                    **({"quotes": quotes} if quotes else {})})
    if refused and (condense or not new):  # a condensed set replaces everything: all of it must stand
        raise ValueError("; ".join(f"the entry for {x['claim'][:60]!r}: {x['why']}" for x in refused))
    if condense and not config.WRITER_CONDENSE:
        raise ValueError("condensing is off: add entries, and the oldest characters make room")
    old = entries(log)
    dropped: list[dict[str, Any]] = []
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
        if config.WRITER_DROP_OLDEST and size(added) <= config.KNOWLEDGE_DOC_MAX_CHARS:
            items, dropped = _make_room(items, len(old))
        if size(items) > config.KNOWLEDGE_DOC_MAX_CHARS:
            raise ValueError(f"the document is full ({size(old)} of {config.KNOWLEDGE_DOC_MAX_CHARS} characters): "
                             'condense it first, with "condense": true and shorter entries')
    e = log.append(TYPE, "writer", {"entries": items, "added": added,
                                    "how": "condensed" if condense else "added",
                                    **({"refused": refused} if refused else {}),
                                    **({"dropped": dropped} if dropped else {})}, tick)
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
