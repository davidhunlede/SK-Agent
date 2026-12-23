"""The designer's: the machinery files each true world claim of the note into the knowledge document
and takes it out of the note."""
from __future__ import annotations

from agent import knowledge, knowledge_doc
from agent.prompts import system_prompt
from agent.specialists import ACTION
from tests.test_stage5_body import Harness, h, no_standing_approval  # noqa: F401 (fixtures)
from tests.test_writer import write

FIRST, SECOND = "Water boils at 100 degrees.", "Salt dissolves in water."


def check(*world: str):
    return lambda p: {"self_claims": [], "world_claims": [
        {"text": t, "sources": ["e-1"], "holds": True, "why": "read", "circular": False} for t in world]}


def test_a_true_world_claim_moves_to_the_document_and_the_want_keeps_it(h: Harness) -> None:
    h.ticks(1)
    for claim in (FIRST, SECOND):
        h.llm.overrides["knowledge"] = check(claim)
        h.actions[:] = [write(None, claim)]
        h.ticks(3)
    assert [x["claim"] for x in knowledge_doc.entries(h.bm.log)] == [FIRST, SECOND]
    assert h.loop.body.note()["world"] == ""
    assert knowledge.amounts(h.bm.log).want == 2
    text = (h.root / "world" / "outbox" / "knowledge.md").read_text()
    assert FIRST in text and SECOND in text
    offered = h.loop.body.action_input()["effectors"]
    assert not any(e["verb"] == "record_knowledge" for e in offered)
    assert next(e for e in offered if e["verb"] == "write_note")["knowledge_document"] == [FIRST, SECOND]
    assert not any(e["payload"].get("kind") == "knowledge_doc" for e in h.of("audit"))
    assert ACTION.prompt == "action_v42" and "record_knowledge" not in system_prompt(ACTION.prompt)


def test_what_is_already_true_in_the_note_is_filed_on_open(h: Harness) -> None:
    h.ticks(1)
    h.bm.log.append("note", "machinery", {"self": "", "world": f"{FIRST}\n{FIRST}\nMaybe it rains.",
                                          "changed": ["world"], "how": "added"}, h.loop.tick_no)
    h.bm.log.append("knowledge", "machinery", {"note": "x", "need": 0, "want": 1, **check(FIRST)({})})
    for _ in range(2):
        h.close()
        h.open()
    assert [x["claim"] for x in knowledge_doc.entries(h.bm.log)] == [FIRST]
    assert h.loop.body.note()["world"] == "Maybe it rains."
