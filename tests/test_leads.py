"""The designer's: the agent's own writing is not evidence for a claim about itself. The knowledge
check leaves out its note, the writer's bids and acts, the note read back and the knowledge document;
the self claims its process has not shown are leads, given to the self module to evaluate itself by
and to action, whose writer may correct each. And the invented stats senses are pruned."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from agent import config, knowledge
from agent.awareness import PROMPT as PLAN_PROMPT
from agent.knowledge import PROMPT as CHECK_PROMPT
from agent.prompts import system_prompt
from agent.self_module import PROMPT as CONCLUDE_PROMPT, SHORT_PROMPT
from agent.specialists import ACTION
from tests.test_knowledge_doc import checked_note
from tests.test_stage5_body import Harness
from tests.test_writer import write

LEAD = "My modules correspond to levels of cognitive analysis."


@pytest.fixture(autouse=True)
def no_standing_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {})


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def checks(h: Harness) -> list[Any]:
    return [c for c in h.llm.calls if c.role == knowledge.ROLE]


def lead_on(h: Harness, text: str = LEAD) -> None:
    """A checked note whose self section says `text`, which its process has not shown."""
    h.ticks(1)
    h.actions[:] = [write(text, None)]
    h.ticks(2)  # written, then measured
    note = h.of("note")[-1]["id"]
    h.bm.log.append("knowledge", "machinery", {
        "note": note, "need": 0, "want": 0, "world_claims": [],
        "self_claims": [{"text": text, "sources": [], "holds": False, "why": "nothing in its process shows it"}]})


def test_its_own_writing_is_left_out_of_the_evidence(h: Harness) -> None:
    checked_note(h)
    h.actions[:] = [write("I read about epistemology.", None)]
    h.ticks(2)
    payload = checks(h)[-1].payload
    process = payload["its_process"]
    assert process and not any(knowledge.own_writing(h.bm.log, e) for e in process)
    assert not [e for e in process if e["type"] in ("note", "knowledge_doc")]
    assert not [e for e in process if e["type"] == "bid" and (e["payload"].get("action") or {}).get("verb")
                in ("write_note", "record_knowledge")]
    signs = payload["its_learning"]["knowledge"]
    assert signs and "self_claims" not in signs and "world_claims" not in signs  # the note's claims are not evidence
    assert "is not evidence for a claim about itself" in system_prompt(CHECK_PROMPT) and CHECK_PROMPT == "knowledge_v5"


def test_what_counts_as_its_own_writing(h: Harness) -> None:
    checked_note(h)
    log = h.bm.log
    own = [h.of("note")[-1]]
    own += [e for e in h.of("bid") if (e["payload"].get("action") or {}).get("verb") == "write_note"][:1]
    own += [e for e in h.of("effector") if e["payload"]["verb"] == "write_note"][:1]
    bid = own[-1]["payload"]["bid_id"]
    own += [e for e in h.of("effector_result") if e["payload"]["bid_id"] == bid][:1]
    own.append(log.append("sense", "writer", {"part": "writer", "via": "tick", "reading": {"self": "x"}}))
    assert len(own) == 5 and all(knowledge.own_writing(log, e) for e in own)
    page = log.append("sense", "web_read", {"part": "web_read", "via": "action", "reading": {"text": "x"}})
    assert not knowledge.own_writing(log, page)


def test_the_leads_reach_action_and_the_self_module(h: Harness) -> None:
    lead_on(h)
    assert knowledge.leads(h.bm.log) == [{"claim": LEAD, "not_shown_because": "nothing in its process shows it"}]
    writer = next(e for e in h.loop.body.action_input()["effectors"] if e["verb"] == "write_note")
    assert writer["leads"] == knowledge.leads(h.bm.log) and "corrects" in writer["args"]
    h.ticks(1)
    concluded = [c for c in h.llm.calls if c.role == "self"][-1]
    assert concluded.payload["leads"] == knowledge.leads(h.bm.log)
    assert "subject to evaluate the agent by" in system_prompt(CONCLUDE_PROMPT)
    assert CONCLUDE_PROMPT == "supermodule_conclude_v11" and SHORT_PROMPT == "supermodule_conclude_short_v11"
    assert "leads" in system_prompt(ACTION.prompt) and ACTION.prompt == "action_v42"
    assert "correct the lead" in system_prompt(PLAN_PROMPT) and PLAN_PROMPT == "supermodule_plan_v12"


def correct(lead: str, with_: str) -> dict[str, Any]:
    return {"kind": "action", "content": "correct a lead", "cites": [],
            "action": {"verb": "write_note", "args": {"corrects": [{"lead": lead, "with": with_}]}}}


def test_a_lead_is_corrected_in_place(h: Harness) -> None:
    lead_on(h)
    h.actions[:] = [correct(LEAD, "My specialists each run one model call a tick.")]
    h.ticks(1)
    note = h.of("note")[-1]["payload"]
    assert LEAD not in note["self"] and "My specialists each run one model call a tick." in note["self"]
    assert note["how"] == "corrected" and note["corrected"][0]["lead"] == LEAD


def test_a_lead_is_replaced_never_just_taken_out(h: Harness) -> None:
    """The designer's: correcting a lead means replacing it with a corrected claim."""
    lead_on(h)
    for empty in ("", LEAD):
        h.actions[:] = [correct(LEAD, empty)]
        h.ticks(1)
        assert LEAD in h.of("note")[-1]["payload"]["self"]
        failed = [e["payload"] for e in h.of("effector_result") if not e["payload"]["ok"]]
        assert "means replacing it" in failed[-1]["detail"]


def test_only_a_lead_may_be_corrected(h: Harness) -> None:
    lead_on(h)
    h.actions[:] = [write("I answer when spoken to.", None)]
    h.ticks(1)
    h.actions[:] = [correct("I answer when spoken to.", "I never answer.")]
    h.ticks(1)
    failed = [e for e in h.of("effector_result") if not e["payload"]["ok"]]
    assert failed and "is not one of the leads" in failed[-1]["payload"]["detail"]
    assert "I answer when spoken to." in h.of("note")[-1]["payload"]["self"]


def test_it_can_be_turned_off(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "SELF_EVIDENCE_NOT_OWN_WRITING", False)
    lead_on(h)
    assert knowledge.leads(h.bm.log) == []
    writer = next(e for e in h.loop.body.action_input()["effectors"] if e["verb"] == "write_note")
    assert "leads" not in writer and "corrects" not in writer["args"]


STATS = ("note_stats", "outbox_stats", "disk_stats", "event_stats", "library_stats", "outbox_count")


def test_the_stats_senses_are_pruned_and_cannot_be_invented_again(h: Harness) -> None:
    h.ticks(1)
    code = "def sense(ctx):\n    return {'n': 0}\n"
    for part in STATS:
        h.bm.log.append("invention", "machinery", {"part": part, "kind": "sense", "does": "stats", "code": code,
                                                   "code_hash": "x", "reason": "r", "bid_id": "b-0-0", "revises": None})
    plan = copy.deepcopy(h.loop.body.plan)
    plan["parts"] += [{"part": p, "params": {"code": "x"}} for p in STATS]
    h.bm.log.append("body", "machinery", {"plan": plan, "change": {"verb": "grow", "part": "note_stats"}})
    h.close()
    h.open()
    assert not set(STATS) & set(h.parts)
    aligned = [e["payload"]["change"] for e in h.of("body") if e["payload"]["change"]["verb"] == "align"][-1]
    assert set(aligned["removed"]) == set(STATS)
    from agent.body import INVENTED, palette_view
    assert not set(STATS) & set(INVENTED) and not set(STATS) & {p["part"] for p in palette_view()}
    bid = {"id": "b-9-9", "action": {"verb": "invent", "args": {
        "part": "note_stats", "kind": "sense", "does": "stats", "code": code, "reason": "r"}}}
    assert h.loop.body.invent(bid, h.loop.tick_no) == "refused"
    refused = [e["payload"] for e in h.of("refusal") if e["payload"].get("part") == "note_stats"]
    assert refused and "off the palette" in refused[-1]["reason"]


def test_removed_parts_are_registered_once_as_pruned_by_the_agent(h: Harness) -> None:
    """The designer's: so it learns from their removal; a new body registers nothing."""
    assert not h.of("designer_mark")
    h.ticks(1)
    for _ in range(2):
        h.close()
        h.open()
    mark = h.of("designer_mark")
    assert len(mark) == 1 and set(mark[0]["payload"]["registered"]) == set(config.REGISTERED_AS_PRUNED)
    prunes = [e["payload"]["change"] for e in h.of("body") if e["payload"]["change"]["verb"] == "prune"]
    assert sorted(c["part"] for c in prunes) == sorted(config.REGISTERED_AS_PRUNED)
    assert all("by" not in c and c["reason"] for c in prunes)
    seen = h.loop.body.morphology_input(h.loop.tick_no)["pruned"]
    assert {p["part"] for p in seen} == set(config.REGISTERED_AS_PRUNED) and all(p["why"] for p in seen)
    h.ticks(1)


def test_claims_a_correction_deleted_come_back_once_to_be_replaced(h: Harness) -> None:
    lead_on(h)
    last = h.of("note")[-1]["payload"]
    gone = "I dream at night."
    h.bm.log.append("note", "machinery", {"self": last["self"], "world": last["world"], "changed": ["self"],
                                          "how": "corrected", "corrected": [{"lead": gone, "with": ""}]},
                    h.loop.tick_no)
    for _ in range(2):
        h.close()
        h.open()
    restored = [e["payload"] for e in h.of("note") if "restored_leads" in e["payload"]]
    assert len(restored) == 1 and restored[0]["restored_leads"] == [gone]
    assert restored[0]["self"].startswith(gone) and last["self"] in restored[0]["self"]
    assert gone in [x["claim"] for x in knowledge.leads(h.bm.log)]  # due from the first tick
    h.actions[:] = []
    h.ticks(1)  # the harness closes without a pause, so effectors come back after one complete tick
    h.actions[:] = [correct(gone, "My specialists each run one model call a tick.")]
    h.ticks(1)
    assert gone not in h.of("note")[-1]["payload"]["self"]
