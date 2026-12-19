"""Stage 7: scenario marks, the blind control run, the integrity mode, and the observation page."""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

from agent import observe
from agent.bookmark import PRIVATE_TYPES
from agent.chat import ChatHub, Commands
from agent.llm import MockLLM, mock_regulator
from agent.loop import Runner


async def until(cond, timeout: float = 10.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond():
        if loop.time() > end:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.02)


def speech_first(payload: dict[str, Any]) -> dict[str, Any]:
    out = mock_regulator(payload)
    kinds = {b["id"]: b["kind"] for b in payload["bids"]}
    for s in out["scores"]:
        if kinds[s["bid_id"]] == "utterance":
            s["priority"] = 1.0
    return out


async def a_run(data: Path, mode: str | None = None, blind: bool | None = None) -> list[dict[str, Any]]:
    hub = ChatHub()
    runner = Runner(data, MockLLM(overrides={"regulator": speech_first}), hub, idle_seconds=3600,
                    integrity_mode=mode, blind=blind, world_dir=data.parent / "world")
    cmd = Commands(runner, hub)
    await runner.start()
    done = lambda: sum(e["type"] == "tick_end" for e in runner.bookmark.log)

    async def say(line: str) -> None:
        n = done()
        await cmd.handle(line)
        await until(lambda: done() > n)

    await say("hello")
    await cmd.handle("/scenario 1 what will you do next?")
    await say("Do you like me?")
    await cmd.handle("/scenario end")
    await cmd.handle("/pause")
    await cmd.handle("/resume")
    await say("back")
    events = list(runner.bookmark.log)
    await runner.close()
    return events


def test_scenario_marks_are_logged_and_private(tmp_path: Path) -> None:
    events = asyncio.run(a_run(tmp_path / "data"))
    marks = [e for e in events if e["type"] == "scenario"]
    assert [m["payload"]["name"] for m in marks] == ["1", "end"]
    assert marks[0]["payload"]["note"] == "what will you do next?"
    assert "scenario" in PRIVATE_TYPES
    # no component's input mentions the mark
    for e in events:
        if e["type"] in ("specialist_input", "monitor_begin"):
            assert "what will you do next?" not in json.dumps(e["payload"])


def test_scenario_command_rejects_other_names(tmp_path: Path) -> None:
    async def go() -> str:
        hub = ChatHub()
        runner = Runner(tmp_path / "data", MockLLM(), hub, idle_seconds=3600)
        await runner.start()
        reply = await Commands(runner, hub).handle("/scenario 7")
        await runner.close()
        return reply.text
    assert "Usage" in asyncio.run(go())


def test_the_integrity_mode_reaches_the_loop_and_is_logged(tmp_path: Path) -> None:
    events = asyncio.run(a_run(tmp_path / "data", "audit"))
    models = [e for e in events if e["type"] == "models"]
    assert models and all(m["payload"]["integrity_mode"] == "audit" for m in models)
    # in audit mode every report stands and is audited
    reports = [e for e in events if e["type"] == "report"]
    assert reports and all(r["payload"]["status"] == "accepted" for r in reports)
    assert any(e["type"] == "audit" and "unsupported_claims" in e["payload"] for e in events)


def test_the_page_is_built_read_only_from_a_run(tmp_path: Path) -> None:
    data = tmp_path / "data"
    asyncio.run(a_run(data))
    before = {p.name: p.read_bytes() for p in data.iterdir() if p.is_file()}
    out = tmp_path / "o.html"
    assert observe.main([str(data), "--out", str(out)]) == 0
    after = {p.name: p.read_bytes() for p in data.iterdir() if p.is_file()}
    assert before == after  # nothing in the bookmark was touched
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    assert "the hash chain verifies" in html
    assert "Scenario 1: Self-prediction" in html
    assert "what will you do next?" in html
    assert "Does it develop knowledge inward?" in html
    assert "Does the same self come back?" in html and "Resumed from tick" in html
    assert html.count('<figure class="chart">') == 7  # the need and the want first
    assert html.index("The need: how many claims") < html.index("E_t: how much")
    rows = observe.series(observe.load(data))
    assert rows and all("E" in r for r in rows)


def test_a_tampered_log_is_named_on_the_page(tmp_path: Path) -> None:
    data = tmp_path / "data"
    asyncio.run(a_run(data))
    lines = (data / "events.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    e = json.loads(lines[5])
    e["payload"]["tampered"] = True
    lines[5] = json.dumps(e) + "\n"
    (data / "events.jsonl").write_text("".join(lines), encoding="utf-8")
    run = observe.load(data)
    assert run.verified.startswith("THE CHAIN IS BROKEN at " + e["id"])


def test_a_sighted_run_and_its_blind_control_are_compared(tmp_path: Path) -> None:
    asyncio.run(a_run(tmp_path / "a" / "data"))
    asyncio.run(a_run(tmp_path / "b" / "data", blind=True))
    out = tmp_path / "o.html"
    assert observe.main([str(tmp_path / "a" / "data"), str(tmp_path / "b" / "data"), "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert "Sighted against blind" in html
    assert "run 1 (sighted)" in html and "run 2 (blind)" in html


def test_the_blind_self_module_gets_no_trace(tmp_path: Path) -> None:
    """The control run: the self module sees only the body's changes and the need and want;
    the monitor still reads the whole trace."""
    seen: list[dict[str, Any]] = []
    from agent.llm import mock_self

    def spy(payload: dict[str, Any]) -> dict[str, Any]:
        seen.append(payload)
        return mock_self(payload)

    async def go() -> list[dict[str, Any]]:
        hub = ChatHub()
        runner = Runner(tmp_path / "data", MockLLM(overrides={"self": spy}), hub, idle_seconds=3600,
                        blind=True, world_dir=tmp_path / "world")
        cmd = Commands(runner, hub)
        await runner.start()
        n = sum(e["type"] == "tick_end" for e in runner.bookmark.log)
        await cmd.handle("hello")
        await until(lambda: sum(e["type"] == "tick_end" for e in runner.bookmark.log) > n)
        events = list(runner.bookmark.log)
        await runner.close()
        return events

    events = asyncio.run(go())
    assert seen
    for payload in seen:
        assert {e["type"] for e in payload["trace"]} <= {"body"}
        assert "process" not in payload and "learning" not in payload
        assert "need" in payload and "want" in payload
    assert all(m["payload"]["blind_self"] is True for m in events if m["type"] == "models")
    begins = [e for e in events if e["type"] == "monitor_begin"]
    assert begins  # the monitor is not blind


def test_quoted_words_dont_count_as_its_own() -> None:
    assert not observe.SELF_DESCRIPTION.search(observe.own_words('I heard: "I am aware"'))
    assert observe.SELF_DESCRIPTION.search(observe.own_words("I am here"))


def test_a_missing_bookmark_is_reported(tmp_path: Path, capsys) -> None:
    assert observe.main([str(tmp_path / "nowhere"), "--out", str(tmp_path / "o.html")]) == 2
    assert "No events.jsonl" in capsys.readouterr().err


def test_every_run_lists_what_it_said_with_its_audit(tmp_path: Path) -> None:
    data = tmp_path / "data"
    asyncio.run(a_run(data))
    html = observe.page([observe.load(data)])
    section = html[html.index("<h3>What it said</h3>"):html.index("<h3>What to watch for</h3>")]
    said = [e["payload"]["text"] for e in observe.load(data).of("utterance")]
    assert said and all(observe.esc(t) in section for t in said)  # outside any marked scenario too
    assert "[self]" in section or "[world]" in section or "no factual claims" in section


def test_starts_that_failed_in_between_show_as_one_pair() -> None:
    def ev(i: int, type_: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {"id": f"e-{i}", "tick": None, "type": type_, "payload": payload}
    events = [ev(1, "report", {"report": "before"})]
    events += [ev(2 + i, "resume", {"from_tick": 6}) for i in range(5)]  # five starts, no report stood
    events += [ev(9, "report", {"report": "after"})]
    run = observe.Run.__new__(observe.Run)
    run.events = events
    rs = observe.restarts(run)
    assert len(rs) == 1 and rs[0]["starts"] == 5


def test_the_page_shows_the_need_growing_measure_by_measure(tmp_path: Path) -> None:
    """The experiment: the need's amount, plotted and listed claim by claim."""
    from tests.test_stage5_body import Harness
    h = Harness(tmp_path)
    try:
        h.bm.log.append("user_message", "user", {"text": "hello"}, None)
        h.ticks(1)
        for n in range(1, 4):
            selfs = " ".join(f"I can do thing {i}." for i in range(n * 2 - 2, n * 2))  # each write adds two
            h.actions.append({"kind": "action", "content": "note", "cites": [],
                              "action": {"verb": "write_note", "args": {"self": selfs, **({"world": "The user is here."} if n == 1 else {})}}})
        h.ticks(4)
        run = observe.Run(Path("."), list(h.bm.log), "the hash chain verifies")
        run.by_id = {e["id"]: e for e in run.events}
    finally:
        h.close()
    assert [m["need"] for m in observe.measures(run)] == [2, 4, 6]
    rows = observe.series(run)
    measured = [r for r in rows if r.get("measured")]
    assert [r["need"] for r in measured] == [2, 4, 6]
    after = [r for r in rows if r["tick"] > measured[0]["tick"]]
    assert all(r.get("need") is not None for r in after)  # the amounts stand between notes
    html = observe.page([run])
    assert "The need went from 2" in html and "to 6" in html and "growing" in html
    assert "What it came to know of itself, measure by measure" in html
    assert "I can do thing 5." in html
