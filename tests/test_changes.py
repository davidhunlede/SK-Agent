"""The designer's fix for a plan and an orientation that repeat: the plan and judge runs get what
is new since the last tick, and their audits flag stale citations and unchanged output."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.supermodule import changes, process
from tests.test_stage5_body import Harness
from tests.test_writer import write


@pytest.fixture(autouse=True)
def no_standing_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {})


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def own(h: Harness, type_: str) -> dict[str, Any]:
    return h.of(type_)[-1]["payload"]["own"]


def audits(h: Harness, kind: str) -> list[dict[str, Any]]:
    return [e["payload"] for e in h.of("audit") if e["payload"].get("kind") == kind]


def test_the_plan_and_judge_runs_get_what_is_new(h: Harness) -> None:
    h.ticks(1)
    h.actions[:] = [write("I answer when spoken to.")]
    h.ticks(2)
    note = h.of("note")[-1]
    for type_ in ("awareness_input", "consciousness_input"):
        assert any(i["event"] == note["id"] and i["note_written"] == ["self"] for i in own(h, type_)["changed"])
    assert all(i["tick"] >= h.loop.tick_no - 1 for i in changes(h.bm.log, h.loop.tick_no))


def test_a_stale_unchanged_plan_is_flagged_and_shown_to_the_next_run(h: Harness) -> None:
    h.ticks(1)
    old = h.of("tick_begin")[0]["id"]
    h.llm.overrides["awareness"] = lambda p: {"steps": [
        {"part": "speech", "use": "effector", "what": "say hello", "cites": [old]}]}
    h.ticks(4)
    last = audits(h, "awareness")[-1]["problems"]
    assert "step 1 cites nothing from this tick or the last" in last
    assert "the plan is unchanged from the last" in last
    assert "the plan is unchanged from the last" in process(h.bm.log)["plan"]["audit_problems"]
