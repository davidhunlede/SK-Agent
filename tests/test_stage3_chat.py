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

from agent.bookmark import PRIVATE_TYPES, Bookmark, BookmarkLock, BookmarkLocked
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


async def send(cmd: Commands, runner: Runner, text: str) -> None:
    """Send a line and wait for the tick it starts to finish."""
    n = ticks_done(runner)
    await cmd.handle(text)
    await until(lambda: ticks_done(runner) > n)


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
        r = subprocess.run([sys.executable, "-m", "agent", "--mock", "--data", str(copy)], cwd=ROOT,
                           input="/quit\n", capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, r.stderr
        assert "The agent is running" in r.stdout


def test_terminal_chat_end_to_end(tmp_path: Path) -> None:
    data = tmp_path / "data"
    script = "hello\n/observe a note\n/report\n/pause\n/resume\n/quit\n"
    r = subprocess.run([sys.executable, "-m", "agent", "--mock", "--data", str(data), "--idle", "30"], cwd=ROOT,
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


# --- the start-up tick and the first message --------------------------------

async def test_start_runs_a_start_up_tick_and_the_first_message_is_answered(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        # start() returns after one complete tick. The bookmark is new, so effectors are on
        # through it (the designer's, invariant 9).
        assert ticks_done(runner) == 1
        assert of(runner, "trigger")[0]["payload"]["trigger"] == "startup"
        assert of(runner, "effectors_on")[0]["payload"]["reason"] == "the bookmark is new"
        start_effectors = [e for e in of(runner, "effector") if e["tick"] == 1]
        assert all(e["payload"]["allowed"] for e in start_effectors)
        assert runner.loop.integrity.gate.enabled

        await send(cmd, runner, "first")
        said = of(runner, "utterance")
        assert said and said[-1]["payload"]["to"] == "user"
        assert "first" in said[-1]["payload"]["text"]
        assert any(e.speaker == "agent" for e in hub.entries)
        # Perception was given the message as a reading of the user_in sense.
        t = said[-1]["tick"]
        inputs = [e for e in of(runner, "specialist_input")
                  if e["payload"]["specialist"] == "perception" and e["tick"] == t]
        assert inputs and "first" in json.dumps(inputs[0]["payload"])
    finally:
        await runner.close()


async def test_a_message_sent_during_the_start_up_tick_belongs_to_the_next_one(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    starting = asyncio.create_task(runner.start())
    await until(lambda: runner.bookmark is not None and "tick_begin" in types(runner))
    await cmd.handle("sent while starting")
    await starting
    try:
        await until(lambda: of(runner, "utterance"))
        begins = of(runner, "tick_begin")
        msg = of(runner, "user_message")[0]
        assert runner.bookmark.log.index_of(msg["id"]) > runner.bookmark.log.index_of(begins[0]["id"])
        assert of(runner, "utterance")[0]["tick"] == 2
        assert "sent while starting" in of(runner, "utterance")[0]["payload"]["text"]
    finally:
        await runner.close()


async def test_a_start_over_budget_pauses_without_ticking(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir, max_tokens_per_day=1)
    await runner.start()
    await runner.close()
    runner, hub, cmd = make(data_dir, max_tokens_per_day=1)
    await runner.start()  # the first run's start-up tick spent today's tokens
    try:
        assert not runner.running
        assert ticks_done(runner) == 1 and of(runner, "budget")
        assert any("Budget guard" in e.text for e in hub.entries)
    finally:
        await runner.close()


async def test_utterances_are_audited_privately_never_blocked(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        for text in ("one", "two", "three"):
            await send(cmd, runner, text)
        said = of(runner, "utterance")
        audits = [e for e in of(runner, "audit") if e["payload"].get("kind") == "utterance"]
        assert said and len(audits) >= len(said)
        assert "audit" in PRIVATE_TYPES
        # Machinery-only: not in any specialist's or the monitor's input.
        assert "audit" in PRIVATE_TYPES
        for e in of(runner, "specialist_input") + of(runner, "monitor_begin"):
            assert '"type": "audit"' not in json.dumps(e["payload"])
    finally:
        await runner.close()


async def test_the_idle_timer_ticks(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir, idle_seconds=0.05)
    await runner.start()
    try:
        await until(lambda: ticks_done(runner) >= 4)
        triggers = [e["payload"]["trigger"] for e in of(runner, "trigger")]
        assert triggers[0] == "startup" and set(triggers[1:]) == {"idle"}
    finally:
        await runner.close()


# --- guests and the observer ---------------------------------------------------

async def test_guest_messages_come_from_the_guest_and_are_answered_to_them(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        assert "guest ada" in (await cmd.handle("/guest ada")).text
        await send(cmd, runner, "hi, I'm ada")
        msg = of(runner, "guest_message")[-1]
        assert msg["source"] == "guest:ada" and msg["payload"] == {"guest": "ada", "text": "hi, I'm ada"}
        assert of(runner, "utterance")[-1]["payload"]["to"] == "guest ada"
        assert hub.entries[-1].to == "guest ada"

        await cmd.handle("/guest end")
        assert of(runner, "guest_leave")[-1]["payload"] == {"name": "ada"}
        await cmd.handle("back to me")
        assert of(runner, "user_message")[-1]["payload"]["text"] == "back to me"
        # Guest entry and exit are part of the record, not machinery-only.
        kinds = {e["type"] for e in runner.bookmark.log}
        assert {"guest_enter", "guest_leave", "guest_message"} <= kinds and not kinds & {"guest_enter", "guest_leave", "guest_message"} & PRIVATE_TYPES
    finally:
        await runner.close()


async def test_observe_enters_as_a_percept_from_observer(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        await send(cmd, runner, "/observe it keeps repeating itself")
        bids = [e["payload"] for e in of(runner, "bid") if e["payload"]["source"] == "observer"]
        assert len(bids) == 1
        b = bids[0]
        assert b["kind"] == "percept" and b["content"] == "it keeps repeating itself"
        assert b["cites"] == [of(runner, "observer_note")[0]["id"]]
        assert of(runner, "trigger")[-1]["payload"]["trigger"] == "observation"
    finally:
        await runner.close()


# --- inspection commands -------------------------------------------------------

async def test_inspection_commands_answer_and_stay_machinery_only(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        await send(cmd, runner, "hello")
        report = (await cmd.handle("/report")).text
        assert report.startswith("Report (e-") or report.startswith("[e-")
        state = (await cmd.handle("/state")).text
        assert "Shared state after tick 2" in state
        assert "awareness module's slot, for action only: e-" in state and "speech (effector)" in state
        assert "consciousness module's slot, for action only: e-" in state
        assert "E_t over 2 ticks" in (await cmd.handle("/score")).text
        log = (await cmd.handle("/log 3")).text
        assert len(log.splitlines()) == 3
        assert "Usage" in (await cmd.handle("/log x")).text
        assert "Body plan:" in (await cmd.handle("/body")).text
        assert "Unknown command" in (await cmd.handle("/nonsense")).text

        inspections = of(runner, "inspection")
        assert [e["payload"]["command"] for e in inspections] == ["/report", "/state", "/score", "/log", "/log", "/body"]
        assert "inspection" in PRIVATE_TYPES
        assert "inspection" in PRIVATE_TYPES

        await send(cmd, runner, "again")
        window = of(runner, "monitor_begin")[-1]["payload"]
        assert "inspection" not in json.dumps(window)
    finally:
        await runner.close()


# --- pause, resume and the budget guard ----------------------------------------

async def test_pause_stops_the_agent_and_resume_restarts_from_the_bookmark(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    await runner.start()
    try:
        await send(cmd, runner, "hello")
        await cmd.handle("/pause")
        assert not runner.running and types(runner)[-1] == "pause"
        before = len(runner.bookmark.log)
        reply = await cmd.handle("are you there?")
        assert "paused" in reply.text
        assert len(runner.bookmark.log) == before  # nothing reached the agent
        assert "paused" in (await cmd.handle("/report")).text
        assert "already paused" in (await cmd.handle("/pause")).text

        n = ticks_done(runner)
        await cmd.handle("/resume")
        assert runner.running and "resume" in types(runner)
        assert runner.bookmark.log.verify().ok
        # /pause is a clean stop, so the effectors are on through the start-up tick resume runs
        # (the designer's, invariant 9).
        assert ticks_done(runner) == n + 1
        restart_tick = of(runner, "trigger")[-1]
        assert restart_tick["payload"]["trigger"] == "startup"
        assert of(runner, "effectors_on")[-1]["payload"]["reason"] == "the last run stopped cleanly"
        assert all(e["payload"]["allowed"]
                   for e in of(runner, "effector") if e["tick"] == restart_tick["tick"])
        assert runner.loop.integrity.gate.enabled
        await send(cmd, runner, "after resume")
        assert "after resume" in of(runner, "utterance")[-1]["payload"]["text"]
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
        assert ticks_done(runner) == 1  # the start-up tick spent tokens
        await cmd.handle("hello")  # the next tick is refused
        await until(lambda: not runner.running)
        assert ticks_done(runner) == 1
        assert "tokens since midnight" in of(runner, "budget")[0]["payload"]["reason"]
    finally:
        await runner.close()
