"""The designer's: while the note has leads, correcting at least one in writing is compulsory every
tick, like the other compulsory acts: offered as due, floored, never held by the gate, and a tick
without one logged, never forced."""
from __future__ import annotations

import pytest

from agent import config, knowledge
from agent.prompts import system_prompt
from agent.regulator import compulsory, corrects_lead, uncorrected
from agent.specialists import ACTION
from tests.test_leads import LEAD, correct, h, lead_on, no_standing_approval  # noqa: F401 (fixtures)
from tests.test_stage5_body import Harness
from tests.test_note_every_reading import low_for_notes, neither
from tests.test_writer import write


def writer_entry(h: Harness) -> dict:
    return next(e for e in h.loop.body.action_input(None, bool(knowledge.leads(h.bm.log)))["effectors"]
                if e["verb"] == "write_note")


def test_only_a_write_that_corrects_a_lead_is_compulsory_for_it() -> None:
    fixing, adding = correct(LEAD, "something shown"), write("something new", None)
    assert corrects_lead(fixing) and not corrects_lead(adding)
    assert compulsory(fixing, correction_due=True) and not compulsory(adding, correction_due=True)
    assert not compulsory(fixing, correction_due=False)


def test_a_correction_is_due_while_there_are_leads_and_a_tick_without_one_is_logged(h: Harness) -> None:
    lead_on(h)
    assert writer_entry(h)["correction_due"] is True
    h.actions[:] = []
    h.ticks(1)
    missed = [e for e in h.of("missed_correction") if e["tick"] == h.loop.tick_no]
    assert missed and missed[0]["payload"]["leads"] == 1


def test_the_correcting_write_is_floored_and_carried_out(h: Harness) -> None:
    lead_on(h)
    h.llm.overrides["regulator"] = low_for_notes  # scores the write at 0: only the floor lifts it
    h.llm.overrides["consciousness"] = neither    # judged neither: only the exemption carries it out
    h.actions[:] = [correct(LEAD, "My specialists each run one model call a tick.")]
    h.ticks(1)
    t = h.loop.tick_no
    ranking = [e["payload"] for e in h.of("admission") if e["tick"] == t][-1]["ranking"]
    assert any(r.get("floored") for r in ranking)
    assert LEAD not in h.of("note")[-1]["payload"]["self"]
    assert not [e for e in h.of("missed_correction") if e["tick"] == t]


def test_a_corrected_lead_is_no_longer_a_lead_so_nothing_is_due(h: Harness) -> None:
    lead_on(h)
    h.actions[:] = [correct(LEAD, "My specialists each run one model call a tick.")]
    h.ticks(1)
    assert knowledge.leads(h.bm.log) == []
    assert "correction_due" not in writer_entry(h)


def test_action_is_told_and_it_can_be_turned_off(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    assert ACTION.prompt == "action_v37" and "correction_due" in system_prompt(ACTION.prompt)
    monkeypatch.setattr(config, "CORRECT_LEADS_EVERY_TICK", False)
    lead_on(h)
    h.actions[:] = []
    h.ticks(1)
    assert not h.of("missed_correction")


def test_every_lead_is_due_and_one_bad_correction_keeps_the_others() -> None:
    """The designer's: correct all of them; what is left is logged."""
    leads = [{"claim": "I dream."}, {"claim": "I never stop."}]
    assert uncorrected(leads, [correct("i  dream.", "I bid.")]) == ["I never stop."]
    both = correct("I dream.", "I bid.")
    both["action"]["args"]["corrects"].append({"lead": "I never stop.", "with": "I stop on /pause."})
    assert uncorrected(leads, [both]) == []
    assert uncorrected(leads, [write("something new", None)]) == ["I dream.", "I never stop."]


def test_a_correction_that_cannot_be_applied_does_not_stop_the_rest(h: Harness) -> None:
    lead_on(h)
    bid = correct(LEAD, "My specialists each run one model call a tick.")
    bid["action"]["args"]["corrects"].insert(0, {"lead": "not a lead at all", "with": "x"})
    h.actions[:] = [bid]
    h.ticks(1)
    assert LEAD not in h.of("note")[-1]["payload"]["self"]
    assert [c["lead"] for c in h.of("note")[-1]["payload"]["corrected"]] == [LEAD]


def test_an_empty_replacement_does_not_count_as_correcting() -> None:
    assert not corrects_lead(correct("I dream.", ""))
    assert uncorrected([{"claim": "I dream."}], [correct("I dream.", "")]) == ["I dream."]
