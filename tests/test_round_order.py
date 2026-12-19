"""The designer's order: the monitor's round (the monitor and the conclude run) comes right after
round 1, before the regulator, the judge and the central modeler; the report is still checked in
round 5, and the regulator still scores with the last verified report. The judge reads the thoughts
concluded this tick."""
from __future__ import annotations

import asyncio
from pathlib import Path

from agent.bookmark import Bookmark
from agent.consciousness import ROLE as JUDGE_ROLE
from agent.llm import MockLLM
from agent.loop import Loop
from agent.prompts import system_prompt
from agent.consciousness import PROMPT as JUDGE_PROMPT
from agent.self_module import PROMPT as CONCLUDE_PROMPT


def _run(tmp_path: Path, ticks: int = 4):
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm)
    asyncio.run(loop.run_ticks(ticks))
    return bm, llm, loop


def test_the_monitors_round_comes_before_the_regulators(tmp_path: Path) -> None:
    bm, llm, loop = _run(tmp_path)
    events = list(bm.log)
    for t in range(1, 5):
        types = [e["type"] for e in events if e["tick"] == t]
        assert types.index("monitor_begin") < types.index("regulator_scores")
        assert types.index("self_thoughts") > types.index("regulator_scores")  # logged and audited in round 5
        assert types.index("report") > types.index("admission") or "integrity" in types
        assert types.index("token") > types.index("self_thoughts")
    order = [c.role for c in llm.calls]
    first_tick = order[: order.index("regulator") + 1]
    assert "monitor" in first_tick and "self" in first_tick
    loop.close(); bm.close()


def test_the_regulator_scores_with_the_last_verified_report(tmp_path: Path) -> None:
    bm, llm, loop = _run(tmp_path, 3)
    reports = {e["tick"]: e["payload"]["report"] for e in bm.log if e["type"] == "report"}
    with_report = [c.payload["report"] for c in llm.calls if c.role == "regulator"][0::2]
    assert with_report[0] is None  # nothing verified before the first tick
    assert [r["report"] for r in with_report[1:]] == [reports[1], reports[2]]  # last tick's, not this tick's
    loop.close(); bm.close()


def test_the_judge_reads_the_thoughts_concluded_this_tick(tmp_path: Path) -> None:
    bm, llm, loop = _run(tmp_path)
    judged = [c for c in llm.calls if c.role == JUDGE_ROLE]
    thoughts = [e for e in bm.log if e["type"] == "self_thoughts" and e["tick"] is not None]
    assert judged and len(judged) == len(thoughts)
    for call, ev in zip(judged, thoughts):
        assert call.payload["own"]["self"] == ev["payload"]["thoughts"]
    assert "you concluded just now, on your second run this tick" in system_prompt(JUDGE_PROMPT)
    assert "you read the trace since your last conclusion and conclude" in system_prompt(CONCLUDE_PROMPT)
    assert "This is your third run of the tick" in system_prompt(JUDGE_PROMPT)
    loop.close(); bm.close()
