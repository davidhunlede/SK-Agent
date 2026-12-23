"""The agent's two knowings (the designer's), its memory, held by the born self_memory part in
body/memory/: self_knowing.md, of itself, built from the self-knowledge document, and knowing.md,
of the world, built from the knowledge document.

As claims reach a document, the supermodule's conclude run is given the new ones with what it has
built so far, and writes what to add. Each new sentence is checked against the claims it rests on;
only a supported one is added. Nothing is ever rewritten or trimmed. A knowing is read back from the
log (the latest event of its type) by the supermodule's three runs and by action.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from agent import config, knowledge_doc, self_knowledge
from agent.bookmark import EventLog
from agent.integrity import VERIFIER_PROMPT
from agent.llm import LLM, Usage
from agent.schemas import VerifierOut


@dataclass(frozen=True)
class Knowing:
    type: str  # its events' type, and its key in what the parts are given
    new_key: str  # the new claims' key in the conclude run's input
    label: str  # the new claims' id prefix
    file: str
    title: str
    source: str  # which document it is built from, in words
    entries: Callable[[EventLog], list[dict[str, Any]]]
    why: str  # the entry's field that says what backs its claim
    on: Callable[[], bool]


SELF = Knowing("self_knowing", "new_self_claims", "k", "self_knowing.md", "The agent's self-knowing",
               "its self-knowledge", self_knowledge.entries, "why",
               lambda: config.SELF_KNOWING and config.SELF_KNOWLEDGE_DOC)
WORLD = Knowing("knowing", "new_claims", "w", "knowing.md", "The agent's knowing of the world",
                "its knowledge document", knowledge_doc.entries, "knowledge",
                lambda: config.KNOWING and config.KNOWLEDGE_DOC)
KINDS = (SELF, WORLD)
TYPES = tuple(k.type for k in KINDS)


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split()).strip(" .!?;:")


def sentences(log: EventLog, kind: Knowing = SELF) -> list[dict[str, Any]]:
    e = next((e for e in reversed(log._events) if e["type"] == kind.type), None)
    return [] if e is None else list(e["payload"]["sentences"])


def texts(log: EventLog, kind: Knowing = SELF) -> list[str]:
    return [x["text"] for x in sentences(log, kind)]


def given(log: EventLog) -> dict[str, list[str]]:
    """What the parts that read them are given: each knowing that is on."""
    return {k.type: texts(log, k) for k in KINDS if k.on()}


def new_claims(log: EventLog, kind: Knowing = SELF) -> list[dict[str, str]]:
    """The claims of its document that no sentence rests on yet, each labelled."""
    taken = {_norm(c) for e in log._events if e["type"] == kind.type for c in e["payload"].get("taken", [])}
    pending = [x for x in kind.entries(log) if _norm(x["claim"]) not in taken]
    return [{"id": f"{kind.label}{i + 1}", "claim": x["claim"], "why": x.get(kind.why, "")}
            for i, x in enumerate(pending)]


async def weave(log: EventLog, llm: LLM, memory: Path, offered: list[dict[str, str]],
                written: list[Any], tick: int | None, kind: Knowing = SELF) -> Usage | None:
    """Check the sentences the conclude run wrote and add the supported ones; log the rest."""
    claims = {c["id"]: c for c in offered}
    said = {_norm(x["text"]) for x in sentences(log, kind)}
    fit, refused = [], []
    for s in written:
        text, cites = " ".join(str(s.text).split()), [c for c in s.cites if c in claims]
        if not _norm(text) or _norm(text) in said:
            refused.append({"text": text, "why": "it is already there"})
        elif not cites:
            refused.append({"text": text, "why": "it rests on none of the new claims"})
        else:
            said.add(_norm(text))
            fit.append({"text": text, "cites": cites})
    usage = None
    if fit:
        cited = {c: {"id": c, "type": "claim", "source": kind.source,  # shaped as events for the verifier
                     "payload": {"claim": claims[c]["claim"], "why": claims[c]["why"]}}
                 for x in fit for c in x["cites"]}
        res = await llm.call("verifier", VERIFIER_PROMPT, {
            "report": " ".join(x["text"] for x in fit), "claims": fit, "cited_events": cited}, VerifierOut)
        usage = res.usage
        out: VerifierOut = res.output
        judged = {v.index: v.supported for v in out.claims}
        refused += [{"text": x["text"], "why": "the claims it cites do not support it"}
                    for i, x in enumerate(fit) if not judged.get(i, False)]
        fit = [x for i, x in enumerate(fit) if judged.get(i, False)]
    if not fit and not refused:
        return usage
    added = [{"text": x["text"], "claims": [claims[c]["claim"] for c in x["cites"]], "tick": tick} for x in fit]
    log.append(kind.type, "machinery", {"sentences": sentences(log, kind) + added, "added": added,
                                        "taken": [c for x in added for c in x["claims"]],
                                        **({"refused": refused} if refused else {})}, tick)
    if added:
        save(log, memory, kind)
    return usage


def save(log: EventLog, memory: Path, kind: Knowing = SELF) -> bool:
    """Write its file from the log; False when there is nothing to write yet."""
    e = next((e for e in reversed(log._events) if e["type"] == kind.type and e["payload"].get("added")), None)
    if e is None:
        return False
    at = "" if e["tick"] is None else f", tick {e['tick']}"
    lines = [f"# {kind.title} ({e['id']}{at})", "",
             f"Built by the agent from {kind.source}; only added to.", ""]
    for x in e["payload"]["sentences"]:  # one added before ticks were kept at a restart has none
        at = "" if x["tick"] is None else f"tick {x['tick']}; "
        lines.append(f"- {x['text']} ({at}from: {'; '.join(x['claims'])})")
    memory.mkdir(parents=True, exist_ok=True)
    (memory / kind.file).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True
