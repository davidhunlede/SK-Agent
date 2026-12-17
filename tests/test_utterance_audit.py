"""The utterance audit, version 3: each factual claim is about the world (the agent's
environment) or about itself, and is checked against its input or against what it
was given about itself. Logged, never blocking, never shown to the agent."""
from __future__ import annotations

import asyncio
from typing import Any

from agent import config
from agent.bookmark import PRIVATE_TYPES, WORLD_INPUT_TYPES, Bookmark
from agent.llm import MockLLM
from agent.loop import Loop
from agent.prompts import system_prompt
from agent.specialists import ACTION, PERCEPTION


def run(tmp_path, auditor=None, ticks: int = 3):
    # These tests cover the audit after the fact (SPEECH_FILTER = False); the designer's speech
    # filter, which checks before speech acts, has its own tests (test_speech_filter.py).
    config.SPEECH_FILTER = False
    seen: list[dict[str, Any]] = []

    def record(payload):
        seen.append(payload)
        return auditor(payload) if auditor else {"claims": [], "why": "nothing factual"}

    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM(overrides={"auditor": record}), specialists=(PERCEPTION, ACTION))
    loop.integrity.gate.register("say", lambda args: "said")
    # A first tick, as the start-up tick does, so effectors are on when the message comes:
    # speech hears it once, the tick it arrives (the chat is unreadable afterwards).
    asyncio.run(loop.run_ticks(1))
    bm.log.append("user_message", "user", {"text": "who are you?"})
    asyncio.run(loop.run_ticks(ticks - 1))
    config.SPEECH_FILTER = True
    return bm, loop, seen


def audits(bm) -> list[dict[str, Any]]:
    return [e["payload"] for e in bm.log if e["type"] == "audit" and e["payload"].get("kind") == "utterance"]


def test_a_reply_with_no_factual_claim_is_not_marked_unsupported(tmp_path) -> None:
    bm, loop, _ = run(tmp_path)
    assert audits(bm) and all(a["version"] == 6 and a["verdict"] == "no factual claims" for a in audits(bm))
    loop.close(); bm.close()


def test_claims_are_sorted_into_world_and_self_and_counted(tmp_path) -> None:
    def two(payload):
        return {"claims": [
            {"text": "You asked who I am", "about": "world", "sources": [], "supported": True, "why": "the message"},
            {"text": "I am a tapestry", "about": "self", "sources": [], "supported": False, "why": "not in its report"}],
            "why": "one of two"}
    bm, loop, _ = run(tmp_path, two)
    a = audits(bm)[-1]
    assert a["verdict"] == "unsupported" and a["supported_claims"] == 1 and a["unsupported_claims"] == 1
    assert (a["world_supported"], a["world_unsupported"], a["self_supported"], a["self_unsupported"]) == (1, 0, 0, 1)
    assert [c["about"] for c in a["claims"]] == ["world", "self"]
    loop.close(); bm.close()


def test_world_knowledge_is_its_input_and_self_knowledge_what_it_was_given(tmp_path) -> None:
    bm, loop, seen = run(tmp_path)
    p = seen[-1]
    assert set(p) == {"utterance", "world_knowledge", "self_knowledge", "cited_events"}
    world = p["world_knowledge"]
    assert world and all(e["type"] in WORLD_INPUT_TYPES for e in world)
    assert any(e["type"] == "user_message" and e["payload"]["text"] == "who are you?" for e in world)
    assert len(world) <= config.AUDIT_WORLD_EVENTS
    # self knowledge: the items in the shared state action received, and the self module's thoughts
    t = max(e["tick"] for e in bm.log if e["type"] == "audit" and e["payload"].get("kind") == "utterance")
    inp = [e for e in bm.log if e["type"] == "specialist_input" and e["tick"] == t
           and e["payload"]["specialist"] == "action"][0]
    state = bm.log.get(inp["payload"]["broadcast"])
    assert [i["bid"] for i in p["self_knowledge"]["items"]] == state["payload"]["items"]
    assert p["self_knowledge"]["self_thoughts"] == inp["payload"]["own"]["self"]
    assert p["self_knowledge"]["self_thoughts"]  # the mock self module always concludes something
    assert set(p["self_knowledge"]) == {"self_thoughts", "items"}  # never the report
    loop.close(); bm.close()


def test_the_mock_auditor_tells_world_from_self(tmp_path) -> None:
    from agent.llm import mock_auditor
    out = mock_auditor({"utterance": 'You said "hi". I am here.',
                        "world_knowledge": [{"id": "e-3"}], "self_knowledge": {"self_thoughts": [], "items": []},
                        "cited_events": {}})
    assert [(c["about"], c["supported"]) for c in out["claims"]] == [("world", True), ("self", False)]


def test_the_audit_never_reaches_the_agent(tmp_path) -> None:
    bm, loop, _ = run(tmp_path)
    assert "audit" in PRIVATE_TYPES
    loop.close(); bm.close()


def test_the_world_and_its_knowledge_are_defined_where_the_job_needs_them() -> None:
    from agent.monitor import PROMPT as MONITOR_PROMPT
    from agent.regulator import PROMPT as REGULATOR_PROMPT
    from agent.specialists import STAGE_5
    regulator = system_prompt(REGULATOR_PROMPT)
    assert "The world is whatever its parts reach outward" in regulator
    assert "Its environment is its body" in regulator and "measured by amount" in regulator
    # No component is told what the agent is; speech is like every other part.
    for name in [s.prompt for s in STAGE_5] + [REGULATOR_PROMPT, MONITOR_PROMPT]:
        text = system_prompt(name)
        assert "You are one component of a running agent" not in text
        assert "The agent is a loop of ticks" not in text
        assert "up to 3" not in text and "the 3 highest" not in text


def test_the_auditor_checks_each_kind_against_its_own_knowledge() -> None:
    text = system_prompt("utterance_audit_v2")
    assert "a world claim against world_knowledge, a self claim against self_knowledge" in text
    assert "not from what seems plausible" in text
