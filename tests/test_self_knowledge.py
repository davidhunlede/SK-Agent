"""The designer's: the knowledge document keeps claims about the world only; a corrected claim about
the agent that is then found shown moves out of the note into the self-knowledge document."""
from __future__ import annotations

from agent import config, knowledge, knowledge_doc, self_knowledge
from agent.prompts import system_prompt
from agent.specialists import ACTION
from tests.test_knowledge_doc import checked_note
from tests.test_leads import LEAD, correct, h, lead_on, no_standing_approval  # noqa: F401 (fixtures)
from tests.test_stage5_body import Harness
from tests.test_writer import write

FIXED = "My specialists each run one model call a tick."


def test_only_claims_about_the_world_are_offered_and_old_self_entries_go(h: Harness) -> None:
    k = checked_note(h)["payload"]
    offered = [x["claim"] for x in knowledge_doc.to_record(h.bm.log)]
    assert offered == [c["text"] for c in k["world_claims"] if c["holds"]]
    mine = k["self_claims"][0]["text"]
    h.bm.log.append("knowledge_doc", "writer", {"entries": [
        {"claim": mine, "knowledge": "x", "cites": []}, {"claim": "Water boils.", "knowledge": "y", "cites": []}],
        "added": [], "how": "added"}, h.loop.tick_no)
    h.close()
    h.open()
    assert [x["claim"] for x in knowledge_doc.entries(h.bm.log)] == ["Water boils."]
    assert mine not in (h.root / "world" / "outbox" / "knowledge.md").read_text()


def shown(h: Harness, claim: str, holds: bool) -> None:
    h.bm.log.append("knowledge", "machinery", {
        "note": h.of("note")[-1]["id"], "need": 0, "want": 0, "world_claims": [],
        "self_claims": [{"text": claim, "sources": ["e-1"], "holds": holds, "why": "its process shows it"}]})


def test_a_correction_moves_to_the_document_only_once_shown(h: Harness) -> None:
    h.llm.overrides["knowledge"] = lambda p: {"self_claims": [], "world_claims": []}  # nothing shown yet
    lead_on(h)
    h.actions[:] = [correct(LEAD, FIXED)]
    h.ticks(1)
    shown(h, FIXED, False)
    h.loop.body.file_self_knowledge(h.loop.tick_no)
    assert self_knowledge.entries(h.bm.log) == [] and FIXED in h.loop.body.note()["self"]
    shown(h, FIXED, True)
    h.loop.body.file_self_knowledge(h.loop.tick_no)
    h.loop.body.file_self_knowledge(h.loop.tick_no)  # once
    assert [x["claim"] for x in self_knowledge.entries(h.bm.log)] == [FIXED]
    assert FIXED not in h.loop.body.note()["self"]
    assert FIXED in (h.root / "world" / "outbox" / "self_knowledge.md").read_text()
    assert len([e for e in h.of("note") if e["payload"]["how"] == "filed"]) == 1
    assert {"claim": FIXED, "knowledge": FIXED} in knowledge.compiled(h.bm.log)  # re-adding it is circular
    writer = next(e for e in h.loop.body.action_input()["effectors"] if e["verb"] == "write_note")
    assert writer["self_knowledge_document"] == [FIXED]
    assert h.loop.body.sense(h.loop.tick_no) is not None
    assert h.loop.body._sense_writer({}, h.loop.tick_no)["self_knowledge_document"] == [FIXED]
    assert ACTION.prompt == "action_v43" and "self_knowledge_document" in system_prompt(ACTION.prompt)


def test_the_loop_files_a_correction_the_check_confirms(h: Harness) -> None:
    h.llm.overrides["knowledge"] = lambda p: {"self_claims": [], "world_claims": []}  # nothing shown yet
    lead_on(h)
    h.llm.overrides["knowledge"] = lambda p: {
        "self_claims": [{"text": FIXED, "sources": [], "holds": True, "why": "shown", "circular": False}],
        "world_claims": []}
    h.actions[:] = [correct(LEAD, FIXED)]
    h.ticks(3)
    assert [x["claim"] for x in self_knowledge.entries(h.bm.log)] == [FIXED]
    assert FIXED not in h.loop.body.note()["self"]


def test_a_shown_claim_goes_straight_to_the_document(h: Harness) -> None:
    """Never a lead, never corrected: it holds, so it moves."""
    mine = "My specialists bid each tick."
    h.llm.overrides["knowledge"] = lambda p: {
        "self_claims": [{"text": mine, "sources": [], "holds": True, "why": "shown", "circular": False}],
        "world_claims": []}
    h.ticks(1)
    h.actions[:] = [write(mine, None)]
    h.ticks(3)
    assert [x["claim"] for x in self_knowledge.entries(h.bm.log)] == [mine]
    assert mine not in h.loop.body.note()["self"]


def test_what_the_last_check_showed_is_filed_on_open(h: Harness) -> None:
    h.llm.overrides["knowledge"] = lambda p: {"self_claims": [], "world_claims": []}  # nothing shown yet
    lead_on(h, "My specialists bid each tick.")
    shown(h, "My specialists bid each tick.", True)
    h.close()
    h.open()
    assert [x["claim"] for x in self_knowledge.entries(h.bm.log)] == ["My specialists bid each tick."]
    assert "bid each tick" not in h.loop.body.note()["self"]


def test_filed_claims_count_towards_the_need(h: Harness) -> None:
    """The designer's: moving a shown claim out does not lower the need."""
    first, second = "My specialists bid each tick.", "My effectors run behind a token."
    def check(claim: str):
        return lambda p: {"self_claims": [{"text": claim, "sources": [], "holds": True, "why": "shown",
                                           "circular": False}], "world_claims": []}
    h.ticks(1)
    h.llm.overrides["knowledge"] = check(first)
    h.actions[:] = [write(first, None)]
    h.ticks(3)
    assert knowledge.amounts(h.bm.log).need == 1
    h.llm.overrides["knowledge"] = check(second)
    h.actions[:] = [write(second, None)]
    h.ticks(3)
    assert [x["claim"] for x in self_knowledge.entries(h.bm.log)] == [first, second]
    assert knowledge.amounts(h.bm.log).need == 2
    assert knowledge.need_of(h.bm.log, [{"text": first, "holds": True}]) == 2  # once each


def test_one_sentence_cannot_replace_many_leads(h: Harness) -> None:
    """From the designer's run: one replacement given for every lead filled the note with copies."""
    h.llm.overrides["knowledge"] = lambda p: {"self_claims": [], "world_claims": []}
    lead_on(h, "I dream.\nI never stop.")
    h.bm.log.append("knowledge", "machinery", {
        "note": h.of("note")[-1]["id"], "need": 0, "want": 0, "world_claims": [],
        "self_claims": [{"text": t, "sources": [], "holds": False, "why": "no"} for t in ("I dream.", "I never stop.")]})
    both = correct("I dream.", FIXED)
    both["action"]["args"]["corrects"].append({"lead": "I never stop.", "with": FIXED})
    h.actions[:] = [both]
    h.ticks(1)
    assert h.loop.body.note()["self"].split("\n") == [FIXED, "I never stop."]


def test_repeated_and_filed_lines_leave_the_note_on_open(h: Harness) -> None:
    lead_on(h, "I bid.")
    shown(h, "I bid.", True)
    h.loop.body.file_self_knowledge(h.loop.tick_no)
    h.bm.log.append("note", "machinery", {"self": "I bid.\nI wait.\nI wait.\nI bid.", "world": "",
                                          "changed": ["self"], "how": "added"}, h.loop.tick_no)
    h.close()
    h.open()
    assert h.loop.body.note()["self"] == "I wait."
    assert [x["claim"] for x in self_knowledge.entries(h.bm.log)] == ["I bid."]


def test_claims_about_the_user_or_the_agent_leave_the_knowledge_document(h: Harness) -> None:
    ours = ["The user asked about what I have learned", "directing my focus toward epistemology."]
    world = ["Humans remain unaware of the rules of their speech.", "A type I error is a false positive."]
    assert all(map(knowledge_doc.about_us, ours)) and not any(map(knowledge_doc.about_us, world))
    h.ticks(1)
    h.bm.log.append("knowledge_doc", "writer", {"entries": [{"claim": c, "knowledge": "x", "cites": []}
                                                            for c in ours + world], "added": [], "how": "added"},
                    h.loop.tick_no)
    h.bm.log.append("knowledge", "machinery", {
        "note": "e-1", "need": 0, "want": 0, "self_claims": [],
        "world_claims": [{"text": "The user is prompting me.", "sources": [], "holds": True, "why": "shown"}]})
    assert knowledge_doc.to_record(h.bm.log) == []
    h.close()
    h.open()
    assert [x["claim"] for x in knowledge_doc.entries(h.bm.log)] == world
