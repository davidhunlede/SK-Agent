"""The designer's: knowing that rests only on the agent's own writing (its note, the knowledge
document, the writer's acts, or reading them back) is circular. It is not offered for
recording, an entry citing only such events is refused, and the checked note's circular
claims are logged."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent import config, knowledge_doc
from tests.test_knowledge_doc import checked_note, record
from tests.test_stage5_body import Harness


@pytest.fixture(autouse=True)
def no_standing_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {})


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def knowledge_with(h: Harness, sources: list[str]) -> None:
    """A checked note whose one self claim holds on these sources."""
    note = h.of("note")[-1]["id"]
    h.bm.log.append("knowledge", "machinery", {
        "note": note, "need": 1, "want": 0, "world_claims": [],
        "self_claims": [{"text": "I learned something.", "sources": sources, "holds": True, "why": "test"}]})


def test_what_counts_as_its_own_writing(h: Harness) -> None:
    checked_note(h)
    log = h.bm.log
    own = [h.of("note")[-1]["id"]]
    own += [e["id"] for e in h.of("bid") if (e["payload"].get("action") or {}).get("verb") == "write_note"][:1]
    own += [e["id"] for e in h.of("effector") if e["payload"]["verb"] == "write_note"][:1]
    write_bid = next(e["payload"]["bid_id"] for e in h.of("effector") if e["payload"]["verb"] == "write_note")
    own += [e["id"] for e in h.of("effector_result") if e["payload"]["bid_id"] == write_bid][:1]
    assert len(own) == 4 and all(knowledge_doc.circular(log, x) for x in own)
    other = log.append("sense", "web_read", {"part": "web_read", "via": "action", "reading": {"text": "x"}})
    assert not knowledge_doc.circular(log, other["id"])
    assert knowledge_doc.only_own_writing(log, own)
    assert not knowledge_doc.only_own_writing(log, own + [other["id"]])  # one outside source is enough
    assert not knowledge_doc.only_own_writing(log, [])


def test_circular_knowing_is_not_offered_and_is_logged(h: Harness) -> None:
    checked_note(h)
    note = h.of("note")[-1]["id"]
    knowledge_with(h, [note])
    assert knowledge_doc.to_record(h.bm.log) == []
    offer = {e["verb"]: e for e in h.loop.body.action_input()["effectors"]}["record_knowledge"]
    assert offer["not_offered_circular"] == ["I learned something."] and offer["to_record"] == []
    reading = h.bm.log.append("sense", "web_read", {"part": "web_read", "via": "action", "reading": {"text": "x"}})
    knowledge_with(h, [note, reading["id"]])
    assert [x["claim"] for x in knowledge_doc.to_record(h.bm.log)] == ["I learned something."]


def test_each_measure_logs_its_circular_claims(h: Harness) -> None:
    checked_note(h)  # the mock's check cites the note itself
    logged = h.of("circular_knowledge")
    assert logged and logged[-1]["payload"]["note"] == h.of("note")[-1]["id"]
    assert all(c["sources"] for c in logged[-1]["payload"]["claims"])


def test_an_entry_citing_only_its_own_writing_is_refused(h: Harness) -> None:
    checked_note(h)
    note = h.of("note")[-1]["id"]
    h.actions[:] = [record([{"claim": "I answer when spoken to.", "knowledge": "I said so in my note.",
                             "cites": [note]}])]
    h.ticks(1)
    failed = [e for e in h.of("effector_result") if not e["payload"]["ok"]]
    assert failed and "only the agent's own writing" in failed[-1]["payload"]["detail"]
    assert not h.of("knowledge_doc")


def test_it_can_be_turned_off(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "KNOWLEDGE_DOC_NO_CIRCULAR", False)
    checked_note(h)
    knowledge_with(h, [h.of("note")[-1]["id"]])
    assert [x["claim"] for x in knowledge_doc.to_record(h.bm.log)] == ["I learned something."]
    assert knowledge_doc.circular_claims(h.bm.log) == []
