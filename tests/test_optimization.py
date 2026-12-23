"""The designer's optimization: less sent twice, less repeated."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent import config
from agent.chat import Commands
from agent.llm import split_unchanging
from tests.test_stage5_body import Harness, h, no_standing_approval  # noqa: F401 (fixtures)


def inputs(h: Harness, who: str) -> list[dict]:
    return [e for e in h.of("specialist_input") if e["payload"]["specialist"] == who]


def test_morphology_runs_now_and_then_with_the_code_less_often(h: Harness) -> None:
    h.ticks(12)
    runs = inputs(h, "morphology")
    assert [e["tick"] for e in runs] == [1, 6, 11]
    assert [("code" in e["payload"]["own"]) for e in runs] == [True, False, True]


def test_one_scoring_and_no_exactness(h: Harness) -> None:
    bid = {"kind": "thought", "content": "one", "part": None, "action": None, "cites": []}
    h.llm.overrides["specialist:action"] = lambda p: {"bids": [bid, {**bid, "content": "two"}]}
    h.ticks(3)
    assert {e["payload"]["condition"] for e in h.of("regulator_scores")} == {"with_report"}
    assert all(e["payload"]["E"] is None for e in h.of("metrics"))
    hub = SimpleNamespace(_inspect=lambda name: list(h.loop.bookmark.log), runner=SimpleNamespace(bookmark=h.loop.bookmark))
    assert "not measured" in asyncio.run(Commands.cmd_score(hub, "")).text


def test_the_conclude_run_reads_only_results(h: Harness) -> None:
    h.ticks(4)
    calls = [c for c in h.llm.calls if c.role == "self"]
    seen = {e["type"] for c in calls for e in c.payload["trace"]}
    assert seen and not seen & {"bid", "specialist_input", "specialist_output", "regulator_scores", "awareness_input"}


def test_a_sense_gets_no_plan_step_and_a_finished_page_is_not_reread(h: Harness) -> None:
    h.llm.overrides["awareness"] = lambda p: {"steps": [
        {"part": "user_in", "use": "sense", "what": "listen", "cites": []},
        {"part": "speech", "use": "effector", "what": "say", "cites": []}]}
    h.ticks(2)
    assert [s["part"] for s in h.of("awareness")[-1]["payload"]["steps"]] == ["speech"]
    h.loop.body._last_read = lambda url: {"next": 10, "chars": 10}
    h.loop.body.parts = lambda: {"web_read": {"domains": "en.wikipedia.org", "max_chars": 100}}
    with pytest.raises(ValueError, match="read to its end"):
        h.loop.body._read_web({"url": "https://en.wikipedia.org/wiki/Mind"})


def test_what_rarely_changes_is_split_off_for_the_cache() -> None:
    fixed, rest = split_unchanging({"broadcast": 1, "own": {"code": {"a": "b"}, "plan": []}})
    assert fixed == {"own": {"code": {"a": "b"}}} and rest == {"broadcast": 1, "own": {"plan": []}}
    assert config.CACHE_UNCHANGING
