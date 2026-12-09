"""Stage 3: the chat, the commands, the scheduler, the budget guard and the lock."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

from agent.bookmark import PRIVATE_TYPES, Bookmark, BookmarkLock, BookmarkLocked, memory_scope
from agent.chat import ChatHub, Commands
from agent.llm import MockLLM, mock_regulator
from agent.loop import Runner

ROOT = Path(__file__).resolve().parent.parent


async def until(cond: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.02)


def types(runner: Runner) -> list[str]:
    return [e["type"] for e in runner.bookmark.log]


def of(runner: Runner, type: str) -> list[dict[str, Any]]:
    return [e for e in runner.bookmark.log if e["type"] == type]


def speech_first(payload: dict[str, Any]) -> dict[str, Any]:
    """The mock regulator, with utterances ranked first. The chat tests need a reply
    admitted; whether one *would* be is the regulator's business, not theirs."""
    out = mock_regulator(payload)
    kinds = {b["id"]: b["kind"] for b in payload["bids"]}
    for s in out["scores"]:
        if kinds[s["bid_id"]] == "utterance":
            s["priority"] = 1.0
    return out


def make(data_dir: Path, **kw: Any) -> tuple[Runner, ChatHub, Commands]:
    hub = ChatHub()
    kw.setdefault("idle_seconds", 30)
    runner = Runner(data_dir, MockLLM(overrides={"regulator": speech_first}), hub, **kw)
    return runner, hub, Commands(runner, hub)


def ticks_done(runner: Runner) -> int:
    return len(of(runner, "tick_end"))


# --- the single-loop lock ------------------------------------------------------

def test_second_lock_on_the_same_bookmark_fails(data_dir: Path) -> None:
    with BookmarkLock(data_dir):
        with pytest.raises(BookmarkLocked, match="Only one loop may run on a bookmark"):
            BookmarkLock(data_dir).acquire()
    BookmarkLock(data_dir).acquire().release()  # free again once released


def test_second_start_fails_with_a_clear_message_and_a_copy_starts(tmp_path: Path) -> None:
    data = tmp_path / "data"
    Bookmark(data).close()
    with BookmarkLock(data):  # an agent is "running" on data/
        r = subprocess.run([sys.executable, "-m", "agent", "--data", str(data)], cwd=ROOT,
                           input="", capture_output=True, text=True, timeout=30)
        assert r.returncode == 2
        assert "Another agent is already running" in r.stderr
        assert "copy data/ and world/" in r.stderr

        copy = tmp_path / "copy" / "data"
        shutil.copytree(data, copy)  # copying on purpose, lock file included
        r = subprocess.run([sys.executable, "-m", "agent", "--data", str(copy)], cwd=ROOT,
                           input="/quit\n", capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, r.stderr
        assert "The agent is running" in r.stdout


def test_terminal_chat_end_to_end(tmp_path: Path) -> None:
    data = tmp_path / "data"
    script = "hello\n/observe a note\n/report\n/pause\n/resume\n/quit\n"
    r = subprocess.run([sys.executable, "-m", "agent", "--data", str(data), "--idle", "30"], cwd=ROOT,
                       input=script, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert "The agent is paused" in r.stdout and "Restarted from the bookmark" in r.stdout
    bm = Bookmark(data)
    try:
        assert bm.log.verify().ok
        kinds = [e["type"] for e in bm.log]
        assert "user_message" in kinds and "observer_note" in kinds and "resume" in kinds
    finally:
        bm.close()


# --- messages, speech and the mute first tick ----------------------------------

async def test_a_message_ticks_and_is_answered_after_the_mute_first_tick(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        await cmd.handle("first")
        await until(lambda: ticks_done(runner) == 1)
        # Effectors are off until the first complete tick: no utterance yet.
        assert of(runner, "utterance") == []
        refused = [e for e in of(runner, "effector") if e["payload"].get("allowed") is False]
        assert refused and all(e["payload"]["reason"] == "effectors_disabled" for e in refused)

        await cmd.handle("second")
        await until(lambda: ticks_done(runner) == 2)
        said = of(runner, "utterance")
        assert said and said[-1]["payload"]["to"] == "user"
        assert "second" in said[-1]["payload"]["text"]
        assert any(e.speaker == "agent" for e in hub.entries)
        # The user_in specialist was given the message as its own input.
        inputs = [e for e in of(runner, "specialist_input") if e["payload"]["specialist"] == "user_in" and e["tick"] == 2]
        assert inputs and "second" in json.dumps(inputs[0]["payload"])
    finally:
        await runner.close()


async def test_utterances_are_audited_privately_never_blocked(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        for text in ("one", "two", "three"):
            await cmd.handle(text)
            n = ticks_done(runner)
            await until(lambda: ticks_done(runner) > n)
        said = of(runner, "utterance")
        audits = [e for e in of(runner, "audit") if e["payload"].get("kind") == "utterance"]
        assert said and len(audits) >= len(said)
        assert "audit" in PRIVATE_TYPES
        # Not in what memory can recall, nor in any specialist's or the monitor's input.
        assert not [e for e in memory_scope(list(runner.bookmark.log)) if e["type"] == "audit"]
        for e in of(runner, "specialist_input") + of(runner, "monitor_begin"):
            assert '"type": "audit"' not in json.dumps(e["payload"])
    finally:
        await runner.close()


async def test_the_idle_timer_ticks(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir, idle_seconds=0.05)
    await runner.start()
    try:
        await until(lambda: ticks_done(runner) >= 3)
        assert {e["payload"]["trigger"] for e in of(runner, "trigger")} == {"idle"}
    finally:
        await runner.close()


# --- guests and the observer ---------------------------------------------------

async def test_guest_messages_come_from_the_guest_and_are_answered_to_them(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        await cmd.handle("hello")  # the mute first tick
        await until(lambda: ticks_done(runner) == 1)
        assert "guest ada" in (await cmd.handle("/guest ada")).text
        await cmd.handle("hi, I'm ada")
        await until(lambda: ticks_done(runner) == 2)
        msg = of(runner, "guest_message")[-1]
        assert msg["source"] == "guest:ada" and msg["payload"] == {"guest": "ada", "text": "hi, I'm ada"}
        assert of(runner, "utterance")[-1]["payload"]["to"] == "guest ada"
        assert hub.entries[-1].to == "guest ada"

        await cmd.handle("/guest end")
        assert of(runner, "guest_leave")[-1]["payload"] == {"name": "ada"}
        await cmd.handle("back to me")
        assert of(runner, "user_message")[-1]["payload"]["text"] == "back to me"
        # Guest entry and exit are things the agent can remember.
        kinds = {e["type"] for e in memory_scope(list(runner.bookmark.log))}
        assert {"guest_enter", "guest_leave", "guest_message"} <= kinds
    finally:
        await runner.close()


async def test_observe_enters_as_a_percept_from_observer(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        await cmd.handle("/observe it keeps repeating itself")
        await until(lambda: ticks_done(runner) == 1)
        bids = [e["payload"] for e in of(runner, "bid") if e["payload"]["source"] == "observer"]
        assert len(bids) == 1
        b = bids[0]
        assert b["kind"] == "percept" and b["content"] == "it keeps repeating itself"
        assert b["cites"] == [of(runner, "observer_note")[0]["id"]]
        assert of(runner, "trigger")[0]["payload"]["trigger"] == "observation"
    finally:
        await runner.close()


# --- inspection commands -------------------------------------------------------

async def test_inspection_commands_answer_and_stay_machinery_only(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        await cmd.handle("hello")
        await until(lambda: ticks_done(runner) == 1)
        report = (await cmd.handle("/report")).text
        assert report.startswith("Report (e-") or report.startswith("[e-")
        assert "Shared state after tick 1" in (await cmd.handle("/state")).text
        assert "E_t over 1 ticks" in (await cmd.handle("/score")).text
        log = (await cmd.handle("/log 3")).text
        assert len(log.splitlines()) == 3
        assert "Usage" in (await cmd.handle("/log x")).text
        assert "stage 5" in (await cmd.handle("/body")).text
        assert "Unknown command" in (await cmd.handle("/nonsense")).text

        inspections = of(runner, "inspection")
        assert [e["payload"]["command"] for e in inspections] == ["/report", "/state", "/score", "/log", "/log"]
        assert "inspection" in PRIVATE_TYPES
        assert not [e for e in memory_scope(list(runner.bookmark.log)) if e["type"] == "inspection"]

        n = ticks_done(runner)
        await cmd.handle("again")
        await until(lambda: ticks_done(runner) > n)
        window = of(runner, "monitor_begin")[-1]["payload"]
        assert "inspection" not in json.dumps(window)
    finally:
        await runner.close()


# --- pause, resume and the budget guard ----------------------------------------

async def test_pause_stops_the_agent_and_resume_restarts_from_the_bookmark(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        await cmd.handle("hello")
        await until(lambda: ticks_done(runner) == 1)
        await cmd.handle("/pause")
        assert not runner.running and types(runner)[-1] == "pause"
        before = len(runner.bookmark.log)
        reply = await cmd.handle("are you there?")
        assert "paused" in reply.text
        assert len(runner.bookmark.log) == before  # nothing reached the agent
        assert "paused" in (await cmd.handle("/report")).text
        assert "already paused" in (await cmd.handle("/pause")).text

        await cmd.handle("/resume")
        assert runner.running and "resume" in types(runner)
        assert runner.bookmark.log.verify().ok
        # After a restart the effectors are off until the first complete tick.
        assert not runner.loop.integrity.gate.enabled
        await cmd.handle("after resume")
        await until(lambda: ticks_done(runner) == 2)
        assert runner.loop.integrity.gate.enabled
    finally:
        await runner.close()


async def test_budget_guard_pauses_on_ticks_per_hour_and_says_so(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir, idle_seconds=0.02, max_ticks_per_hour=3)
    await runner.start()
    try:
        await until(lambda: not runner.running)
        assert ticks_done(runner) == 3
        budget = of(runner, "budget")
        assert budget and "3 ticks in the last hour" in budget[0]["payload"]["reason"]
        assert types(runner)[-1] == "pause" and of(runner, "pause")[-1]["payload"] == {}
        assert any(e.speaker == "machinery" and "Budget guard" in e.text for e in hub.entries)
        assert "budget" in PRIVATE_TYPES
    finally:
        await runner.close()


async def test_budget_guard_counts_tokens_since_midnight(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir, max_tokens_per_day=1)
    await runner.start()
    try:
        await cmd.handle("hello")
        await until(lambda: ticks_done(runner) == 1)  # this tick spends tokens
        await cmd.handle("hello again")  # the next is refused
        await until(lambda: not runner.running)
        assert ticks_done(runner) == 1
        assert "tokens since midnight" in of(runner, "budget")[0]["payload"]["reason"]
    finally:
        await runner.close()
