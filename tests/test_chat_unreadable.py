"""The designer made the chat unreadable to the agent. No part rereads the conversation:
speech and social lose the recent exchange; speech hears each new message once, the tick
it arrives; the monitor and the self module read a trace with the chat taken out."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agent.bookmark import Bookmark
from agent.llm import MockLLM
from agent.loop import CHAT_TYPES, Loop
from agent.prompts import system_prompt
from agent.specialists import ACTION, PERCEPTION, PERSONAL

SECRET = "the-word-is-heliotrope"


def run(tmp_path: Path) -> tuple[Bookmark, MockLLM, Loop]:
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm)
    loop.integrity.gate.register("say", lambda args: "said")
    asyncio.run(loop.run_ticks(1))
    bm.log.append("user_message", "user", {"text": SECRET})
    asyncio.run(loop.run_ticks(4))
    return bm, llm, loop


def test_no_part_rereads_the_conversation(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    for c in llm.calls:
        if c.role.startswith("specialist:"):
            assert "recent" not in c.payload["own"]
    personal = [c for c in llm.calls if c.role == "specialist:personal"]
    assert personal and all(set(c.payload["own"]) == {"architecture", "grown", "interest"} for c in personal)  # no chat
    loop.close(); bm.close()


def test_each_message_is_heard_once_and_answered(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    action = [c for c in llm.calls if c.role == "specialist:action"]
    heard = [c for c in action if any(m["text"] == SECRET for m in c.payload["own"]["heard"])]
    assert len(heard) == 1  # once, the tick it arrived
    perception = [c for c in llm.calls if c.role == "specialist:perception"]
    read = [c for c in perception if any(r["part"] == "user_in" and r["reading"]["text"] == SECRET
                                         for r in c.payload["own"]["readings"])]
    assert len(read) == 1  # user_in's reading, once
    said = [e for e in bm.log if e["type"] == "effector" and e["payload"]["verb"] == "say" and e["payload"]["allowed"]]
    assert said  # and it could answer
    loop.close(); bm.close()


def test_the_monitor_and_the_self_module_cannot_read_the_chat(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    for c in llm.calls:
        if c.role in ("monitor", "self"):
            assert not [e for e in c.payload["trace"] if e["type"] in CHAT_TYPES]
            for e in c.payload["trace"]:
                if e["type"] == "specialist_input":  # shortened (names only) or, without it, chat-free
                    own = e["payload"].get("own", {})
                    assert "heard" not in own
                    assert all("reading" not in r for r in own.get("readings", []) if r.get("part") == "user_in")
    loop.close(); bm.close()


def test_the_chat_is_still_logged_for_the_machinery_and_me(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    assert any(e["type"] == "user_message" and e["payload"]["text"] == SECRET for e in bm.log)
    loop.close(); bm.close()


def test_the_instructions_say_so() -> None:
    from agent.monitor import PROMPT as MONITOR_PROMPT
    from agent.self_module import PROMPT as SELF_PROMPT
    assert "heard only this once" in system_prompt(ACTION.prompt)
    assert "heard only this once" in system_prompt(PERCEPTION.prompt)
    assert '"recent"' not in system_prompt(ACTION.prompt) and '"recent"' not in system_prompt(PERSONAL.prompt)
    assert "You cannot read the chat" in system_prompt(PERSONAL.prompt)
    assert "not what any utterance bid says" in system_prompt(MONITOR_PROMPT)
    assert "not what any utterance bid says" in system_prompt(SELF_PROMPT)


def test_what_it_says_is_unreadable_too(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    said = [e["payload"]["action"]["args"]["text"] for e in bm.log
            if e["type"] == "bid" and e["payload"]["kind"] == "utterance"]
    assert said
    for c in llm.calls:
        if c.role in ("monitor", "self"):
            sent = json.dumps(c.payload["trace"])
            assert not any(t in sent for t in said)
            for e in c.payload["trace"]:
                bids = [e["payload"]] if e["type"] == "bid" else (
                    e["payload"]["bids"] if e["type"] == "specialist_output" else [])
                for b in bids:
                    if b["kind"] == "utterance":
                        assert b["content"] == "" and "text" not in b["action"]["args"]
                        assert b["action"]["args"]["to"] and "cites" in b  # whom, and what it cites
    # the log itself keeps everything
    assert any(e["type"] == "bid" and e["payload"]["kind"] == "utterance" and e["payload"]["content"] for e in bm.log)
    loop.close(); bm.close()


def test_the_words_user_in_heard_are_unreadable_too(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    percepts = [e for e in bm.log if e["type"] == "bid" and e["payload"].get("part") == "user_in"]
    assert percepts and any(SECRET in e["payload"]["content"] for e in percepts)  # the log keeps it
    for c in llm.calls:
        if c.role in ("monitor", "self"):
            assert SECRET not in json.dumps(c.payload["trace"])
            for e in c.payload["trace"]:
                if e["type"] == "bid" and e["payload"].get("part") == "user_in":
                    assert e["payload"]["content"] == "" and e["payload"]["cites"]  # heard, and which event
    loop.close(); bm.close()
