"""The designer's: the knowledge check is given the knowledge document and marks a note claim
circular when it has already been compiled as knowledge. A circular claim is not offered for
recording, recording it is refused, each measure's circular claims are logged, and they
are not counted in the need or the want."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent import config, knowledge_doc
from agent.knowledge import PROMPT, ROLE
from agent.prompts import system_prompt
from tests.test_knowledge_doc import checked_note, record
from tests.test_stage5_body import Harness
from tests.test_writer import write


@pytest.fixture(autouse=True)
def any_claim_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    """These test the document's mechanics on whichever claims hold; the world-only rule has its own tests."""
    monkeypatch.setattr(config, "KNOWLEDGE_DOC_WORLD_ONLY", False)


@pytest.fixture(autouse=True)
def no_standing_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {})


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def compile_first_claim(h: Harness) -> str:
    """Check a note, then record its first held claim; returns that claim."""
    checked_note(h)
    claim = knowledge_doc.to_record(h.bm.log)[0]["claim"]
    src = h.of("note")[-1]["id"]
    h.actions[:] = [record([{"claim": claim, "knowledge": "what my note rests on", "cites": [src]}])]
    h.ticks(1)
    assert h.of("knowledge_doc")
    return claim


def test_the_check_is_given_the_document_and_told_what_circular_is(h: Harness) -> None:
    claim = compile_first_claim(h)
    h.actions[:] = [write(f"{claim} I read about epistemology.", None)]
    h.ticks(2)
    call = [c for c in h.llm.calls if c.role == ROLE][-1]
    assert [x["claim"] for x in call.payload["compiled"]] == [claim]
    assert "already been compiled as knowledge" in system_prompt(PROMPT) and PROMPT == "knowledge_v5"


def test_a_claim_already_compiled_is_marked_not_offered_and_logged(h: Harness) -> None:
    claim = compile_first_claim(h)
    h.actions[:] = [write("I read about epistemology.", None)]  # the old line stays; a new one is added
    h.ticks(2)
    k = h.of("knowledge")[-1]["payload"]
    marks = {c["text"]: c["circular"] for c in k["self_claims"]}
    assert marks[claim] is True and marks["I read about epistemology."] is False
    assert k["need"] == sum(c["holds"] and not c["circular"] for c in k["self_claims"])  # not counted
    assert k["need"] < sum(c["holds"] for c in k["self_claims"])
    pending = [x["claim"] for x in knowledge_doc.to_record(h.bm.log)]
    assert claim not in pending and "I read about epistemology." in pending
    offer = {e["verb"]: e for e in h.loop.body.action_input()["effectors"]}["record_knowledge"]
    logged = h.of("circular_knowledge")[-1]["payload"]
    assert [c["claim"] for c in logged["claims"]] == [claim] == offer["not_offered_circular"]


def test_recording_a_circular_claim_is_refused(h: Harness) -> None:
    claim = compile_first_claim(h)
    h.actions[:] = [write("I read about epistemology.", None)]
    h.ticks(2)
    src = h.of("note")[-1]["id"]
    h.actions[:] = [record([{"claim": claim.upper(), "knowledge": "again", "cites": [src]}])]
    h.ticks(1)
    failed = [e for e in h.of("effector_result") if not e["payload"]["ok"]]
    assert failed and "already been compiled as knowledge" in failed[-1]["payload"]["detail"]


def test_it_can_be_turned_off(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "KNOWLEDGE_DOC_NO_CIRCULAR", False)
    compile_first_claim(h)
    h.actions[:] = [write("I read about epistemology.", None)]
    h.ticks(2)
    assert "compiled" not in [c for c in h.llm.calls if c.role == ROLE][-1].payload
    assert knowledge_doc.circular_claims(h.bm.log) == [] and not h.of("circular_knowledge")


def test_the_regulator_and_the_supermodule_are_told_circular_claims_do_not_count() -> None:
    from agent.anatomy import NEED_AND_LEARNING
    from agent.regulator import PROMPT as REGULATOR_PROMPT
    assert REGULATOR_PROMPT == "regulator_v12"
    assert "not already compiled as knowledge" in system_prompt(REGULATOR_PROMPT)  # the world
    assert "repeating one already there adds nothing" in system_prompt(REGULATOR_PROMPT)
    assert "is circular and adds nothing" in NEED_AND_LEARNING
