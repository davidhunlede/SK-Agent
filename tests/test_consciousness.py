"""The consciousness module (the designer's addition): a born part that orients action
towards the agent's need and want, told in words only, and judges each of action's
proposals; one that serves neither is not carried out, except the reply to a message
heard that tick."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from agent import config
from agent.bookmark import PRIVATE_TYPES, Bookmark
from agent.consciousness import PROMPT, ROLE
from agent.llm import MockLLM, role_settings
from agent.loop import Loop, without_chat
from agent.prompts import system_prompt


def say(text: str, cites: list[str]) -> dict[str, Any]:
    return {"kind": "utterance", "content": "speak", "cites": cites,
            "action": {"verb": "say", "args": {"to": "user", "text": text}}}


def run(tmp_path: Path, ticks: int = 3, message: str | None = "the-word-is-heliotrope",
        **overrides: Any) -> tuple[Bookmark, MockLLM, Loop]:
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM(overrides=overrides)
    loop = Loop(bm, llm, world_dir=tmp_path / "world", notify=lambda *a: None)

    def spoken(args: dict[str, Any]) -> str:  # what the chat runner's speech effector logs
        bm.log.append("utterance", "speech", {"to": "user", "text": args.get("text", "")}, loop.tick_no)
        return "user"

    loop.integrity.gate.register("say", spoken)
    # Effectors stay off on the first tick after a start, so the message comes after it.
    asyncio.run(loop.run_ticks(1))
    if message:
        bm.log.append("user_message", "user", {"text": message})
    asyncio.run(loop.run_ticks(ticks - 1))
    return bm, llm, loop


def of(bm: Bookmark, type: str) -> list[dict[str, Any]]:
    return [e for e in bm.log if e["type"] == type]


def neither(payload: dict[str, Any]) -> dict[str, Any]:
    return {"orientation": [], "verdicts": [{"bid_id": p["id"], "serves": "neither", "why": "no use"}
                                            for p in payload["own"]["proposals"]]}


def test_it_is_born_and_runs_once_a_tick_on_the_light_settings(tmp_path: Path) -> None:
    assert "supermodule" in config.BORN_PARTS  # the designer's: one supermodule, its second run judges
    bm, llm, loop = run(tmp_path)
    calls = [c for c in llm.calls if c.role == ROLE]
    assert len(calls) == 3 and {c.prompt for c in calls} == {PROMPT}
    assert role_settings(ROLE) == role_settings("specialist:action")
    prompt = system_prompt(PROMPT)
    assert "need" in prompt and "want" in prompt and "not carried out" in prompt
    loop.close(); bm.close()


def test_it_is_told_the_need_and_want_in_words_and_the_measures_only_as_signs_of_learning(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    own = dict([c.payload["own"] for c in llm.calls if c.role == ROLE][-1])
    assert "know itself" in own["need"] and "world" in own["want"]
    # The designer's: the measures reach it only as the signs of its learning, read from the log.
    assert set(own.pop("learning")) == {"weights", "last_credit", "knowledge", "world_proportion"}
    own.pop("what_the_agent_is")  # the designer's account of its design: no measured values (test_anatomy)
    sent = json.dumps(own)
    for measure in ('"E"', "dE", "world_proportion", "exactness", '"report"', "claims"):
        assert measure not in sent
    loop.close(); bm.close()


def test_its_orientation_reaches_action_alone_the_next_tick(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    by_tick = {e["tick"]: e["payload"]["orientation"] for e in of(bm, "consciousness")}
    action = [c for c in llm.calls if c.role == "specialist:action"]
    assert action[0].payload["own"]["orientation"] == []
    for i, call in enumerate(action[1:], start=1):
        assert call.payload["own"]["orientation"] == by_tick[i]
    assert any(by_tick.values())
    for call in llm.calls:
        if call.role.startswith("specialist:") and call.role != "specialist:action":
            assert '"orientation"' not in json.dumps(call.payload)
    loop.close(); bm.close()


def test_what_serves_neither_is_admitted_but_not_carried_out(tmp_path: Path) -> None:
    """Unprompted speech (no message heard) judged to serve neither is held back."""
    bm, llm, loop = run(tmp_path, ticks=2, message=None,
                        **{"specialist:action": lambda p: {"bids": [say("hello", [])]}, ROLE: neither})
    bid = [e["payload"] for e in of(bm, "bid") if e["source"] == "action" and e["tick"] == 2][0]
    assert bid["id"] in of(bm, "admission")[-1]["payload"]["admitted"]
    held = [e["payload"] for e in of(bm, "held") if e["payload"]["bid_id"] == bid["id"]]
    assert held and held[0]["held"] and "neither" in held[0]["why"]
    token = [e for e in of(bm, "token") if e["tick"] == 2][0]["payload"]["bids"]
    assert bid["id"] not in token and not of(bm, "utterance")
    loop.close(); bm.close()


def test_the_reply_to_a_message_heard_is_always_carried_out(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, ticks=2, **{ROLE: neither})
    assert of(bm, "utterance")  # the chat floor's reply went out
    exempt = [e["payload"] for e in of(bm, "held") if not e["payload"]["held"]]
    assert exempt and "always carried out" in exempt[0]["why"]
    loop.close(); bm.close()


def test_a_proposal_with_no_verdict_is_carried_out_and_logged(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, ticks=2, message=None,
                        **{"specialist:action": lambda p: {"bids": [say("hello", [])]},
                           ROLE: lambda p: {"orientation": [], "verdicts": []}})
    assert [e for e in of(bm, "utterance") if e["tick"] == 2]
    assert any("no verdict" in e["payload"]["why"] for e in of(bm, "held"))
    loop.close(); bm.close()


def test_the_chat_stays_unreadable_to_it(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    for c in (c for c in llm.calls if c.role == ROLE):
        assert "heliotrope" not in json.dumps(c.payload)
    assert any(c.payload["own"]["proposals"] for c in llm.calls if c.role == ROLE)
    assert all("heliotrope" not in json.dumps(e) for e in without_chat(list(bm.log)) if e["type"] not in PRIVATE_TYPES)
    loop.close(); bm.close()


def test_only_its_last_orientation_is_read_back_and_it_is_audited(tmp_path: Path) -> None:
    bad = lambda p: {"orientation": [{"text": "x", "cites": ["e-999999"]}], "verdicts": []}  # noqa: E731
    bm, llm, loop = run(tmp_path, **{ROLE: bad})
    ids = [e["id"] for e in of(bm, "consciousness")]
    inputs = [c.payload["own"] for c in llm.calls if c.role == ROLE]
    assert inputs[0]["process"]["judgment"] is None
    assert [own["process"]["judgment"]["event"] for own in inputs[1:]] == ids[:-1]  # its last one only
    audits = [e["payload"] for e in of(bm, "audit") if e["payload"].get("kind") == "consciousness"]
    assert len(audits) == 3 and not audits[0]["supported"] and "e-999999" in audits[0]["problems"][0]
    loop.close(); bm.close()
