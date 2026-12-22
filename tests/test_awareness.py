"""The awareness module (the designer's addition): a born part that sorts the body into
born and grown senses and effectors, plans in steps how to use them, and informs action,
alone, next tick. Only its latest plan is kept; its plan is audited, never blocked."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agent import config
from agent.awareness import PROMPT, ROLE, body_view
from agent.bookmark import Bookmark
from agent.llm import MockLLM, role_settings
from agent.loop import Loop, without_chat
from agent.prompts import system_prompt


def run(tmp_path: Path, ticks: int = 6, llm: MockLLM | None = None) -> tuple[Bookmark, MockLLM, Loop]:
    bm = Bookmark(tmp_path / "data")
    llm = llm or MockLLM()
    loop = Loop(bm, llm, world_dir=tmp_path / "world")
    bm.log.append("user_message", "user", {"text": "who are you?"})
    asyncio.run(loop.run_ticks(ticks))
    return bm, llm, loop


def plans(bm: Bookmark) -> list[dict]:
    return [e for e in bm.log if e["type"] == "awareness"]


def test_it_is_born_and_sorts_the_body(tmp_path: Path) -> None:
    assert "supermodule" in config.BORN_PARTS  # the designer's: one supermodule, its first run plans
    view = body_view({p: {} for p in config.BORN_PARTS} | {"self_meter": {}, "outbox": {"max_chars": 2000}})
    names = lambda d: {x["part"] for x in d}  # noqa: E731
    assert names(view["born"]["senses"]) == {"user_in"}
    assert names(view["born"]["effectors"]) == {"speech", "processor", "writer"}
    assert {"supermodule", "action", "monitor"} <= names(view["born"]["architecture"])
    assert names(view["grown"]["senses"]) == {"self_meter"} and names(view["grown"]["effectors"]) == {"outbox"}
    assert view["grown"]["effectors"][0]["params"] == {"max_chars": 2000}


def test_one_call_a_tick_on_the_specialists_settings(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, ticks=4)
    calls = [c for c in llm.calls if c.role == ROLE]
    assert len(calls) == 4 and {c.prompt for c in calls} == {PROMPT}
    assert role_settings(ROLE) == role_settings("specialist:action")
    assert "You are the supermodule" in system_prompt(PROMPT) and "first run" in system_prompt(PROMPT)
    loop.close(); bm.close()


def test_the_plan_reaches_action_alone_the_next_tick(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    by_tick = {e["tick"]: e["payload"]["steps"] for e in plans(bm)}
    assert len(by_tick) == 6
    action = [c for c in llm.calls if c.role == "specialist:action"]
    for i, call in enumerate(action[1:], start=1):
        assert call.payload["own"]["plan"] == by_tick[i]  # the plan of the tick before
    assert action[0].payload["own"]["plan"] == []
    for call in llm.calls:
        if call.role.startswith("specialist:") and call.role != "specialist:action":
            assert '"plan"' not in json.dumps(call.payload)
        if call.role.startswith("specialist:"):
            assert '"awareness"' not in json.dumps(call.payload["broadcast"])
    # The monitor and the self module see it in the trace.
    monitor = [c for c in llm.calls if c.role == "monitor"][-1]
    assert any(e["type"] == "awareness" for e in monitor.payload["trace"])
    loop.close(); bm.close()


def test_only_its_last_plan_is_read_back(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, ticks=4)
    order = {e["id"]: i for i, e in enumerate(bm.log)}
    ids = [e["id"] for e in plans(bm)]
    inputs = [c.payload["own"] for c in llm.calls if c.role == ROLE]
    assert inputs[0]["process"]["plan"] is None
    for prev, own in zip(ids, inputs[1:]):
        assert own["process"]["plan"]["event"] == prev  # one plan, never a history of them
        assert all(order[d["event"]] > order[prev] for d in own["done_since"])
    loop.close(); bm.close()


def test_the_chat_stays_unreadable_to_it(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, ticks=2)
    sent = [json.dumps(c.payload) for c in llm.calls if c.role == ROLE]
    assert all("who are you?" not in s for s in sent)
    assert any('"messages_arrived": [{"event"' in s for s in sent)
    # what any part can read: the machinery-only events (the speech audit keeps the words for the designer) are out
    from agent.bookmark import PRIVATE_TYPES
    assert all("who are you?" not in json.dumps(e) for e in without_chat(list(bm.log)) if e["type"] not in PRIVATE_TYPES)
    loop.close(); bm.close()


def test_its_plan_is_audited_never_blocked(tmp_path: Path) -> None:
    bad = {"steps": [{"part": "web_read", "use": "sense", "what": "read a page", "cites": []},
                     {"part": "speech", "use": "sense", "what": "listen", "cites": ["e-999999"]}]}
    bm, llm, loop = run(tmp_path, ticks=2, llm=MockLLM(overrides={ROLE: lambda p: bad}))
    audits = [e["payload"] for e in bm.log if e["type"] == "audit" and e["payload"].get("kind") == "awareness"]
    assert len(audits) == 2 and not audits[0]["supported"]
    problems = " ".join(audits[0]["problems"])
    assert "web_read is not in the body" in problems and "speech is an effector, not a sense" in problems
    assert "e-999999" in problems
    action = [c for c in llm.calls if c.role == "specialist:action"][-1]
    assert action.payload["own"]["plan"] == plans(bm)[0]["payload"]["steps"]  # still delivered
    loop.close(); bm.close()


def test_it_is_told_the_processor_acts_by_its_own_rule() -> None:
    view = body_view({p: {} for p in config.BORN_PARTS})
    proc = next(e for e in view["born"]["effectors"] if e["part"] == "processor")
    speech = next(e for e in view["born"]["effectors"] if e["part"] == "speech")
    assert "budget" in proc["acts_by_its_own_rule"] and "acts_by_its_own_rule" not in speech
    assert "plan no step that uses it" in system_prompt(PROMPT) and PROMPT == "supermodule_plan_v10"


def test_a_writer_step_that_rewrites_the_note_is_flagged_and_shown_back(tmp_path: Path) -> None:
    from agent.awareness import rewrites
    assert rewrites("Write updated self and world notes") == "updated"
    assert rewrites("Rewrite the self section") == "rewrite" and rewrites("correct the lead with what the process shows") == ""
    assert rewrites("add to the note what the reading on epistemology taught") == ""
    bad = {"steps": [{"part": "writer", "use": "effector", "what": "Write updated self and world notes", "cites": []},
                     {"part": "speech", "use": "effector", "what": "update the user on progress", "cites": []}]}
    bm, llm, loop = run(tmp_path, ticks=2, llm=MockLLM(overrides={ROLE: lambda p: bad}))
    audits = [e["payload"] for e in bm.log if e["type"] == "audit" and e["payload"].get("kind") == "awareness"]
    assert 'step 1: the writer only adds to its note; this step says "updated"' in audits[0]["problems"]
    assert not any("step 2" in x and "writer only adds" in x for x in audits[0]["problems"])  # only a writer step
    inputs = [c.payload["own"] for c in llm.calls if c.role == ROLE]
    assert inputs[1]["process"]["plan"]["audit_problems"] == audits[0]["problems"]  # it sees what was wrong
    assert "audit_problems" in system_prompt(PROMPT) and "do not carry over such wording" in system_prompt(PROMPT)
    loop.close(); bm.close()
