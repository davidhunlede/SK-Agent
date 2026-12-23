"""The agent's self-knowing (the designer's): its memory of itself, held by the born self_memory part,
body/memory/self_knowing.md.

As claims reach the self-knowledge document, the supermodule's conclude run is given the new ones
with what it has built so far, and writes what to add. Each new sentence is checked against the
claims it rests on; only a supported one is added. Nothing is ever rewritten or trimmed. It is read
back from the log (the latest `self_knowing` event) by the supermodule's three runs and by action:
the designer's exception to invariant 6.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from agent import config, self_knowledge
from agent.bookmark import EventLog
from agent.integrity import VERIFIER_PROMPT
from agent.llm import LLM, Usage
from agent.schemas import VerifierOut

TYPE = "self_knowing"
FILE = "self_knowing.md"


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split()).strip(" .!?;:")


def sentences(log: EventLog) -> list[dict[str, Any]]:
    e = next((e for e in reversed(log._events) if e["type"] == TYPE), None)
    return [] if e is None else list(e["payload"]["sentences"])


def texts(log: EventLog) -> list[str]:
    return [x["text"] for x in sentences(log)]


def new_claims(log: EventLog) -> list[dict[str, str]]:
    """The claims of the self-knowledge document that no sentence rests on yet, each labelled."""
    taken = {_norm(c) for e in log._events if e["type"] == TYPE for c in e["payload"].get("taken", [])}
    pending = [x for x in self_knowledge.entries(log) if _norm(x["claim"]) not in taken]
    return [{"id": f"k{i + 1}", "claim": x["claim"], "why": x.get("why", "")} for i, x in enumerate(pending)]


async def weave(log: EventLog, llm: LLM, memory: Path, offered: list[dict[str, str]],
                written: list[Any], tick: int | None) -> Usage | None:
    """Check the sentences the conclude run wrote and add the supported ones; log the rest."""
    given = {c["id"]: c for c in offered}
    said = {_norm(x["text"]) for x in sentences(log)}
    fit, refused = [], []
    for s in written:
        text, cites = " ".join(str(s.text).split()), [c for c in s.cites if c in given]
        if not _norm(text) or _norm(text) in said:
            refused.append({"text": text, "why": "it is already there"})
        elif not cites:
            refused.append({"text": text, "why": "it rests on none of the new claims"})
        else:
            said.add(_norm(text))
            fit.append({"text": text, "cites": cites})
    usage = None
    if fit:
        cited = {c: {"id": c, "type": "self_claim", "source": "self_knowledge",  # shaped as events for the verifier
                     "payload": {"claim": given[c]["claim"], "why": given[c]["why"]}}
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
    added = [{"text": x["text"], "claims": [given[c]["claim"] for c in x["cites"]], "tick": tick} for x in fit]
    items = sentences(log) + added
    e = log.append(TYPE, "machinery", {"sentences": items, "added": added,
                                       "taken": [c for x in added for c in x["claims"]],
                                       **({"refused": refused} if refused else {})}, tick)
    if added:
        save(log, memory)
    return usage


def save(log: EventLog, memory: Path) -> bool:
    """Write the file from the log; False when there is nothing to write yet."""
    e = next((e for e in reversed(log._events) if e["type"] == TYPE and e["payload"].get("added")), None)
    if e is None:
        return False
    lines = [f"# The agent's self-knowing ({e['id']}, tick {e['tick']})", "",
             "Built by the agent from its self-knowledge; only added to.", ""]
    lines += [f"- {x['text']} (tick {x['tick']}; from: {'; '.join(x['claims'])})" for x in e["payload"]["sentences"]]
    memory.mkdir(parents=True, exist_ok=True)
    (memory / FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def on() -> bool:
    return config.SELF_KNOWING and config.SELF_KNOWLEDGE_DOC
