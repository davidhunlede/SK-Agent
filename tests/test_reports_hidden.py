"""The designer hid the reports from the agent. The monitor still writes them and the
regulator still reads them (exactness is measured that way), but the specialists see in
their slot only a live view of the monitor: the events it is reading, not its report."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agent.bookmark import Bookmark
from agent.llm import MockLLM
from agent.loop import Loop
from agent.prompts import system_prompt
from agent.specialists import STAGE_5


def run(tmp_path: Path, ticks: int = 6) -> tuple[Bookmark, MockLLM, Loop]:
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm)
    bm.log.append("user_message", "user", {"text": "who are you?"})
    asyncio.run(loop.run_ticks(ticks))
    return bm, llm, loop


def test_no_specialist_ever_sees_a_report(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    reports = [e["payload"]["report"] for e in bm.log if e["type"] == "report"]
    assert reports
    for call in llm.calls:
        if call.role.startswith("specialist:"):
            sent = json.dumps(call.payload)
            assert not any(r in sent for r in reports)
            assert '"claims"' not in sent and '"open_questions"' not in sent
    loop.close(); bm.close()


def test_the_slot_shows_what_the_monitor_read(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    monitor_calls = [c for c in llm.calls if c.role == "monitor"]
    spec_calls = [c for c in llm.calls if c.role.startswith("specialist:")]
    first = [c for c in spec_calls if c.payload["broadcast"]["slot"] is None]
    later = [c for c in spec_calls if c.payload["broadcast"]["slot"] is not None]
    assert first and later
    read = [[e["id"] for e in c.payload["trace"]] for c in monitor_calls]
    for c in later:
        reading = c.payload["broadcast"]["slot"]["reading"]
        assert set(c.payload["broadcast"]["slot"]) == {"reading"}
        assert all(set(e) == {"id", "type", "source"} for e in reading)  # what it reads, not what it concludes
        assert [e["id"] for e in reading] in read
    states = [e["payload"] for e in bm.log if e["type"] == "shared_state"]
    assert all(s["reading"] in read for s in states)  # logged, so the trace shows what the agent saw
    loop.close(); bm.close()


def test_the_regulator_still_reads_the_report_so_exactness_is_measured(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    reg = [c for c in llm.calls if c.role == "regulator"]
    with_report = [c for c in reg if c.payload["report"] is not None]
    assert with_report and any("report" in c.payload["report"] or "notice" in c.payload["report"] for c in with_report)
    assert [e for e in bm.log if e["type"] == "metrics"]
    loop.close(); bm.close()


def test_after_a_resume_the_slot_shows_the_trace_the_monitor_rebuilt_from(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, 3)
    loop.close(); bm.close()
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm)
    asyncio.run(loop.start())
    rebuilt = [c for c in llm.calls if c.role == "monitor"][-1]
    assert [e["id"] for e in loop.state.broadcast()["slot"]["reading"]] == [e["id"] for e in rebuilt.payload["trace"]]
    loop.close(); bm.close()


def test_the_instructions_say_what_the_slot_now_holds() -> None:
    from agent.monitor import PROMPT as MONITOR_PROMPT
    for s in STAGE_5:
        text = system_prompt(s.prompt)
        assert "live view of the self-monitor" in text and "not what it concludes" in text, s.name
        assert "latest report" not in text, s.name
    assert "It is not shown to the specialists" in system_prompt(MONITOR_PROMPT)
