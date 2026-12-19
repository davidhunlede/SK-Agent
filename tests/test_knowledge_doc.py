"""The designer's knowledge document: after each checked note, action records the knowledge
behind each claim that held, in world/outbox/knowledge.md; it grows, is read back with the
note, is compulsory while there is knowing to record, and each addition is audited."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent import config, knowledge_doc
from agent.regulator import compulsory
from tests.test_stage5_body import Harness
from tests.test_writer import write


@pytest.fixture(autouse=True)
def no_standing_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {})


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


NOTE_QUOTE = 'My note says "I answer when spoken to."'


def record(entries: list[dict[str, Any]], condense: bool = False) -> dict[str, Any]:
    return {"kind": "action", "content": "record what I know", "cites": [],
            "action": {"verb": "record_knowledge", "args": {"entries": entries,
                                                            **({"condense": True} if condense else {})}}}


def checked_note(h: Harness) -> dict[str, Any]:
    """Write a note, then a tick to measure it; returns the knowledge event."""
    h.ticks(1)
    h.actions[:] = [write("I answer when spoken to.", "Wikipedia has a page on knowledge.")]
    h.ticks(2)
    return h.of("knowledge")[-1]


def test_action_is_offered_the_document_and_what_is_left_to_record(h: Harness) -> None:
    k = checked_note(h)
    offer = {e["verb"]: e for e in h.loop.body.action_input()["effectors"]}["record_knowledge"]
    assert offer["part"] == "writer" and offer["knowledge_document"]["entries"] == []
    held = [c["text"] for c in k["payload"]["self_claims"] + k["payload"]["world_claims"] if c["holds"]]
    assert [x["claim"] for x in offer["to_record"]] == held
    assert held, "the mock's check should find a claim that holds"


def test_a_record_grows_the_document_is_read_back_and_audited(h: Harness) -> None:
    checked_note(h)
    pending = knowledge_doc.to_record(h.bm.log)
    src = h.of("note")[-1]["id"]
    h.actions[:] = [record([{"claim": pending[0]["claim"], "knowledge": NOTE_QUOTE, "cites": [src]}])]
    h.ticks(1)
    doc = h.of("knowledge_doc")[-1]
    assert doc["source"] == "writer" and doc["payload"]["how"] == "added" and len(doc["payload"]["entries"]) == 1
    text = (h.root / "world" / "outbox" / "knowledge.md").read_text(encoding="utf-8")
    assert pending[0]["claim"] in text and NOTE_QUOTE in text and src in text
    assert pending[0]["claim"] not in [x["claim"] for x in knowledge_doc.to_record(h.bm.log)]
    h.ticks(1)
    audit = [e for e in h.of("audit") if e["payload"].get("kind") == "knowledge_doc"][-1]
    assert audit["payload"]["of"] == doc["id"] and audit["payload"]["entries"] == 1
    reading = [e for e in h.of("sense") if e["payload"]["part"] == "writer"][-1]
    assert reading["payload"]["reading"]["knowledge_document"][0]["knowledge"] == NOTE_QUOTE
    # It grows: a second entry keeps the first; the same claim again fails.
    h.actions[:] = [record([{"claim": "Something else I know.", "knowledge": 'It says "Wikipedia has a page on knowledge."', "cites": [src]}])]
    h.ticks(1)
    assert len(h.of("knowledge_doc")[-1]["payload"]["entries"]) == 2
    h.actions[:] = [record([{"claim": pending[0]["claim"], "knowledge": NOTE_QUOTE + " Again.", "cites": [src]}])]
    h.ticks(1)
    assert len(h.of("knowledge_doc")[-1]["payload"]["entries"]) == 2
    assert "already records" in [e["payload"] for e in h.of("effector_result") if not e["payload"]["ok"]][-1]["detail"]


@pytest.mark.parametrize("entry", [{"claim": "x", "knowledge": "y", "cites": []},
                                   {"claim": "x", "knowledge": "y", "cites": ["e-999999"]},
                                   {"claim": "", "knowledge": "y", "cites": ["e-1"]}])
def test_an_entry_without_a_real_source_or_a_claim_fails(h: Harness, entry: dict[str, Any]) -> None:
    h.ticks(1)
    h.actions[:] = [record([entry])]
    h.ticks(1)
    assert not h.of("knowledge_doc")


def test_a_full_document_fails_to_grow_and_may_then_be_condensed(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "KNOWLEDGE_DOC_MAX_CHARS", 100)
    monkeypatch.setattr(config, "KNOWLEDGE_DOC_MIN_QUOTE", 0)  # the quote check has its own test
    h.ticks(1)
    src = h.of("tick_begin")[-1]["id"]
    h.actions[:] = [record([{"claim": "a" * 30, "knowledge": "b" * 50, "cites": [src]}], condense=True)]
    h.ticks(1)
    assert not h.of("knowledge_doc")  # nothing to condense yet
    h.actions[:] = [record([{"claim": "a" * 30, "knowledge": "b" * 50, "cites": [src]}])]
    h.ticks(1)
    h.actions[:] = [record([{"claim": "c" * 30, "knowledge": "d" * 50, "cites": [src]}])]
    h.ticks(1)
    assert len(h.of("knowledge_doc")[-1]["payload"]["entries"]) == 1  # full
    h.actions[:] = [record([{"claim": "a" * 10, "knowledge": "b" * 10, "cites": [src]}], condense=True)]
    h.ticks(1)
    doc = h.of("knowledge_doc")[-1]["payload"]
    assert doc["how"] == "condensed" and doc["entries"][0]["claim"] == "a" * 10


def test_record_knowledge_is_compulsory_like_read_web(monkeypatch: pytest.MonkeyPatch) -> None:
    bid = {"kind": "action", "action": {"verb": "record_knowledge", "args": {}}}
    assert compulsory(bid)
    monkeypatch.setattr(config, "KNOWLEDGE_DOC", False)
    assert not compulsory(bid)


def test_a_tick_that_leaves_knowing_unrecorded_is_logged(h: Harness) -> None:
    checked_note(h)
    h.ticks(1)
    assert h.of("missed_knowledge_record")[-1]["payload"]["pending"] >= 1


def test_chat_sources_are_given_without_their_words(h: Harness) -> None:
    h.ticks(1)
    msg = h.bm.log.append("user_message", "user", {"text": "SECRET-WORDS"}, None)
    assert knowledge_doc._excerpt(h.bm.log, msg["id"]) == {"type": "user_message"}


@pytest.mark.parametrize("knowledge", ["I answer when spoken to, as my note says.",  # no quote marks
                                       'It says "I answer whenever I am asked."',  # not in the source
                                       'It says "I answer"'])  # too short
def test_an_entry_must_quote_its_source_word_for_word(h: Harness, knowledge: str) -> None:
    checked_note(h)
    src = h.of("note")[-1]["id"]
    h.actions[:] = [record([{"claim": "I answer.", "knowledge": knowledge, "cites": [src]}])]
    h.ticks(1)
    assert not h.of("knowledge_doc")
    assert "must quote" in [e["payload"] for e in h.of("effector_result") if not e["payload"]["ok"]][-1]["detail"]
    assert knowledge_doc.quotes_a_source(h.bm.log, "\u201cI answer when spoken to.\u201d", [src])  # curly quotes count


def test_action_is_told_to_record_lasting_knowledge_and_to_quote() -> None:
    from agent.prompts import system_prompt
    from agent.specialists import ACTION
    text = system_prompt(ACTION.prompt)
    assert ACTION.prompt == "action_v26" and "lasting knowledge" in text and "word for word" in text
