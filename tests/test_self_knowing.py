"""The designer's: the agent builds a self-knowing from its self-knowledge document, only adding to it,
and it is preserved as its memory."""
from __future__ import annotations

from agent import knowledge_doc, self_knowing, self_knowledge
from agent.integrity import SPEECH_FILTER_PROMPT, speech_context
from agent.prompts import system_prompt
from agent.specialists import ACTION
from tests.test_stage5_body import Harness, h, no_standing_approval  # noqa: F401 (fixtures)

FIRST, SECOND = "My specialists bid each tick.", "My effectors run behind a token."


def shown(h: Harness, *claims: str) -> None:
    self_knowledge.add(h.bm.log, h.loop.body.outbox,
                       [{"claim": c, "why": "shown", "cites": []} for c in claims], h.loop.tick_no)


def test_it_grows_from_new_claims_is_read_and_survives(h: Harness) -> None:
    h.llm.overrides["knowledge"] = lambda p: {"self_claims": [], "world_claims": []}
    h.llm.overrides["verifier"] = lambda p: {"claims": [{"index": i, "supported": True, "why": "yes"}
                                                        for i in range(len(p["claims"]))],
                                            "text_within_claims": True, "why": "yes"}
    h.ticks(1)
    assert self_knowing.texts(h.bm.log) == []
    shown(h, FIRST)
    h.ticks(2)
    assert self_knowing.texts(h.bm.log) == [f"I know that {FIRST}"]
    h.ticks(2)  # nothing new: nothing added
    assert len(h.of("self_knowing")) == 1
    h.close()
    stale = h.root / "world" / "outbox" / "self_knowing.md"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("old place")
    h.open()
    assert not stale.exists() and "self_memory" in h.loop.body.parts()
    shown(h, SECOND)
    h.ticks(2)
    both = [f"I know that {FIRST}", f"I know that {SECOND}"]
    assert self_knowing.texts(h.bm.log) == both
    text = (h.root / "body" / "memory" / "self_knowing.md").read_text()
    assert all(x in text for x in both) and "None" not in text
    assert all(s["tick"] is not None for s in self_knowing.sentences(h.bm.log))
    assert h.of("awareness_input")[-1]["payload"]["own"]["self_knowing"] == both
    assert h.of("consciousness_input")[-1]["payload"]["own"]["self_knowing"] == both
    writer = next(e for e in h.loop.body.action_input()["effectors"] if e["verb"] == "write_note")
    assert writer["self_knowing"] == both
    also = speech_context(h.bm.log, {"source": "action", "cites": []}, h.loop.tick_no)["also_known"]
    assert also["self_knowing"] == both and also["knowing"] == []
    assert {"user_in", "self_memory", "writer", "regulator"} <= {p["part"] for p in also["parts"]}
    assert "also_known" in system_prompt(SPEECH_FILTER_PROMPT)
    assert ACTION.prompt == "action_v43" and "self-knowing" in system_prompt(ACTION.prompt)


def test_the_knowing_of_the_world_grows_from_the_knowledge_document(h: Harness) -> None:
    h.llm.overrides["knowledge"] = lambda p: {"self_claims": [], "world_claims": []}
    h.llm.overrides["verifier"] = lambda p: {"claims": [{"index": i, "supported": True, "why": "yes"}
                                                        for i in range(len(p["claims"]))],
                                            "text_within_claims": True, "why": "yes"}
    h.ticks(1)
    knowledge_doc.add(h.bm.log, h.loop.body.outbox,
                      [{"claim": "Water boils.", "knowledge": "read", "cites": [], "tick": 1}], h.loop.tick_no)
    h.ticks(2)
    known = ["I know that Water boils."]
    assert self_knowing.texts(h.bm.log, self_knowing.WORLD) == known and self_knowing.texts(h.bm.log) == []
    assert "Water boils" in (h.root / "body" / "memory" / "knowing.md").read_text()
    for t in ("awareness_input", "consciousness_input"):
        assert h.of(t)[-1]["payload"]["own"]["knowing"] == known
    writer = next(e for e in h.loop.body.action_input()["effectors"] if e["verb"] == "write_note")
    assert writer["knowing"] == known
    also = speech_context(h.bm.log, {"source": "action", "cites": []}, h.loop.tick_no)["also_known"]
    assert also["self_knowing"] == [] and also["knowing"] == known  # the filter counts both knowings


def test_an_unsupported_sentence_is_left_out_and_its_claim_offered_again(h: Harness) -> None:
    h.llm.overrides["knowledge"] = lambda p: {"self_claims": [], "world_claims": []}
    h.llm.overrides["verifier"] = lambda p: {"claims": [{"index": i, "supported": False, "why": "no"}
                                                        for i in range(len(p["claims"]))],
                                                "text_within_claims": True, "why": "no"}
    h.ticks(1)
    shown(h, FIRST)
    h.ticks(1)
    assert self_knowing.texts(h.bm.log) == []
    assert h.of("self_knowing")[-1]["payload"]["refused"]
    assert [c["claim"] for c in self_knowing.new_claims(h.bm.log)] == [FIRST]
