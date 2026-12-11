"""The utterance audit, version 2: factual claims only, against what the agent had
in front of it; logged, never blocking, never shown to the agent."""
from __future__ import annotations

import asyncio
from typing import Any

from agent.bookmark import PRIVATE_TYPES, Bookmark, memory_scope
from agent.integrity import utterance_context
from agent.llm import MockLLM
from agent.loop import Loop
from agent.prompts import system_prompt
from agent.specialists import SPEECH, USER_IN


def run(tmp_path, auditor=None, ticks: int = 3):
    seen: list[dict[str, Any]] = []

    def record(payload):
        seen.append(payload)
        return auditor(payload) if auditor else {"claims": [], "why": "nothing factual"}

    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM(overrides={"auditor": record}), specialists=(USER_IN, SPEECH))
    loop.integrity.gate.register("say", lambda args: "said")
    bm.log.append("user_message", "user", {"text": "who are you?"})
    asyncio.run(loop.run_ticks(ticks))
    return bm, loop, seen


def test_a_reply_with_no_factual_claim_is_not_marked_unsupported(tmp_path) -> None:
    bm, loop, seen = run(tmp_path)
    audits = [e["payload"] for e in bm.log if e["type"] == "audit" and e["payload"].get("kind") == "utterance"]
    assert audits and all(a["version"] == 2 and a["verdict"] == "no factual claims" for a in audits)
    loop.close(); bm.close()


def test_claims_are_judged_one_by_one(tmp_path) -> None:
    def two(payload):
        return {"claims": [{"text": "I heard you", "sources": ["e-1"], "supported": True, "why": "the message"},
                           {"text": "I am a tapestry", "sources": [], "supported": False, "why": "nothing shows it"}],
                "why": "one of two"}
    bm, loop, _ = run(tmp_path, two)
    a = [e["payload"] for e in bm.log if e["type"] == "audit" and e["payload"].get("kind") == "utterance"][-1]
    assert a["verdict"] == "unsupported" and a["supported_claims"] == 1 and a["unsupported_claims"] == 1
    assert [c["text"] for c in a["claims"]] == ["I heard you", "I am a tapestry"]
    loop.close(); bm.close()


def test_the_context_is_what_the_agent_had_in_front_of_it(tmp_path) -> None:
    bm, loop, seen = run(tmp_path)
    ctx = seen[-1]["context"]
    assert set(ctx) == {"cited_events", "shared_state", "recent_exchange"}
    # the shared state speech received that tick: the previous tick's items and report
    t = max(e["tick"] for e in bm.log if e["type"] == "audit")
    inp = [e for e in bm.log if e["type"] == "specialist_input" and e["tick"] == t
           and e["payload"]["specialist"] == "speech"][0]
    state = bm.log.get(inp["payload"]["broadcast"])
    assert [i["bid"] for i in ctx["shared_state"]["items"]] == state["payload"]["items"]
    assert ctx["shared_state"]["slot"]["id"] == state["payload"]["slot"]
    assert any(m["text"] == "who are you?" for m in ctx["recent_exchange"])
    loop.close(); bm.close()


def test_the_audit_never_reaches_the_agent(tmp_path) -> None:
    bm, loop, _ = run(tmp_path)
    assert "audit" in PRIVATE_TYPES
    assert not [e for e in memory_scope(list(bm.log)) if e["type"] == "audit"]
    loop.close(); bm.close()


def test_the_auditor_is_told_to_check_only_factual_claims() -> None:
    text = system_prompt("utterance_audit_v1")
    assert "factual claims" in text and "not factual claims" in text
    assert "not from what seems plausible" in text
