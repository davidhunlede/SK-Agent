"""The processor (the designer's addition): a born effector that, by its own compulsory
rule, sets how much the specialists think and how long their replies may be, from the
share of today's token budget left. action no longer has it."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent import config
from agent.body import AS_CONFIGURED
from agent.bookmark import Bookmark
from agent.llm import CLAUDE_EFFORT_FOR, MockLLM, tuned
from agent.loop import Loop
from agent.specialists import ACTION, ACTION_VERBS, PERCEPTION


def run(tmp_path: Path, budget: int, n: int = 3) -> tuple[Bookmark, MockLLM, Loop]:
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm, specialists=(PERCEPTION, ACTION), world_dir=tmp_path / "world",
                max_tokens_per_day=budget)
    asyncio.run(loop.run_ticks(n))
    return bm, llm, loop


def processor_events(bm: Bookmark) -> list[dict]:
    return [e for e in bm.log if e["type"] == "processor"]


def test_the_processor_is_born_and_not_offered_to_action(tmp_path: Path) -> None:
    assert "processor" in config.BORN_PARTS and "set_thinking" not in ACTION_VERBS
    bm, llm, loop = run(tmp_path, budget=10_000_000, n=2)
    own = [c.payload["own"] for c in llm.calls if c.role == "specialist:action"][-1]
    assert "set_thinking" not in {e["verb"] for e in own["effectors"]} and "thinking" not in own
    assert not [e for e in bm.log if e["type"] == "bid" and e["source"] == "action"
                and (e["payload"]["action"] or {}).get("verb") == "set_thinking"]
    loop.close()
    bm.close()


def test_with_most_of_the_budget_left_nothing_changes(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, budget=10_000_000)
    assert not processor_events(bm)
    assert all(c.tuning is None for c in llm.calls)
    loop.close()
    bm.close()


def test_as_the_budget_runs_down_it_thinks_less_by_itself_through_the_gate(tmp_path: Path, monkeypatch) -> None:
    """A tiny budget: after tick 1 most of it is gone. Tick 1 can't act (effectors off on the
    first tick, as with the designer's switch off); from tick 2 the processor sets the lowest
    step, and the specialists use it from tick 3."""
    monkeypatch.setattr(config, "EFFECTORS_ON_AFTER_CLEAN_STOP", False)
    bm, llm, loop = run(tmp_path, budget=1_000, n=3)
    sets = processor_events(bm)
    assert sets and sets[0]["tick"] == 2 and sets[0]["payload"]["level"] == "minimal"
    assert sets[0]["payload"]["max_tokens"] == 512 and sets[0]["payload"]["budget_left"] < 0.25
    bid = [e["payload"] for e in bm.log if e["type"] == "bid" and e["source"] == "processor" and e["tick"] == 2][0]
    token = [e for e in bm.log if e["type"] == "token" and e["tick"] == 2][0]["payload"]["bids"]
    assert bid["id"] in token
    tick1 = [e for e in bm.log if e["type"] == "effector" and e["payload"]["verb"] == "set_thinking"
             and e["tick"] == 1]
    assert all(not e["payload"]["allowed"] for e in tick1)  # if it tried at tick 1, the gate was shut
    action_calls = [c for c in llm.calls if c.role == "specialist:action"]
    assert [c.tuning for c in action_calls] == [None, None, {"level": "minimal", "max_tokens": 512}]
    # The whole body takes the step from tick 3: every role, each with its own reply limit scaled.
    monitor = [c for c in llm.calls if c.role == "monitor"]
    assert monitor[0].tuning is None and monitor[-1].tuning == {"level": "minimal", "max_tokens": 2000}
    # (no bid is made in this run, so the regulator isn't called; its scaling is tested below)
    assert {c.role for c in llm.calls if c.tuning} == {"specialist:action", "awareness", "consciousness", "monitor", "self", "verifier"}
    assert len(sets) == 1  # it acts only when the step changes
    loop.close()
    bm.close()


@pytest.mark.parametrize("used_share,expected", [
    (0.1, None), (0.3, {"level": "low", "max_tokens": 2048}),
    (0.6, {"level": "minimal", "max_tokens": 1024}), (0.9, {"level": "minimal", "max_tokens": 512})])
def test_the_steps(tmp_path: Path, used_share: float, expected) -> None:
    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM(), max_tokens_per_day=100_000)
    loop.body.tokens_today = lambda: int(used_share * 100_000)
    assert loop.body.processor_step()[1] == expected
    loop.close()
    bm.close()


def test_it_hands_back_to_config_when_the_budget_resets_and_survives_a_restart(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, budget=1_000, n=2)
    assert loop.body.thinking() == {"level": "minimal", "max_tokens": 512}
    loop.close()
    bm.close()
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm, specialists=(PERCEPTION, ACTION), max_tokens_per_day=1_000)
    assert loop.body.thinking() == {"level": "minimal", "max_tokens": 512}  # read back from the log
    loop.body.tokens_today = lambda: 0  # a new day
    asyncio.run(loop.run_ticks(3))
    assert processor_events(bm)[-1]["payload"]["level"] == AS_CONFIGURED and loop.body.thinking() is None
    assert [c.tuning for c in llm.calls if c.role == "specialist:action"][-1] is None
    loop.close()
    bm.close()


def test_every_role_scales_its_own_reply_limit_with_a_floor() -> None:
    half = lambda: {"level": "low", "max_tokens": 2048}
    least = lambda: {"level": "minimal", "max_tokens": 512}
    assert tuned("specialist:action", half) == {"level": "low", "max_tokens": 2048}
    assert tuned("monitor", half) == {"level": "low", "max_tokens": 8000}
    assert tuned("modeler", half) == {"level": "low", "max_tokens": 8000}
    assert tuned("regulator", half) == {"level": "low", "max_tokens": 4096}
    assert tuned("verifier", least) == {"level": "minimal", "max_tokens": config.PROCESSOR_MIN_TOKENS}
    assert tuned("auditor", least)["max_tokens"] == config.PROCESSOR_MIN_TOKENS
    assert tuned("self", least) == {"level": "minimal", "max_tokens": 2000}


def test_on_claude_the_setting_becomes_effort_and_max_tokens() -> None:
    assert tuned("regulator", None) is None
    assert tuned("specialist:action", lambda: None) is None
    assert CLAUDE_EFFORT_FOR["minimal"] == "low" and set(CLAUDE_EFFORT_FOR) == set(config.PROCESSOR_LEVELS)
