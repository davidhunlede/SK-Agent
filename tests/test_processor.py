"""The processor (the designer's addition): a born effector, offered to action, that
sets how much the specialists think and how long their replies may be, within bounds."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.bookmark import Bookmark
from agent.llm import CLAUDE_EFFORT_FOR, AnthropicLLM, MockLLM, tuned
from agent.loop import Loop
from agent.specialists import ACTION, PERCEPTION


def setting(level: str, max_tokens: int):
    def act(payload: dict[str, Any]) -> dict[str, Any]:
        return {"bids": [{"kind": "action", "content": "think less", "cites": [],
                          "action": {"verb": "set_thinking", "args": {"level": level, "max_tokens": max_tokens}}}]}
    return act


def run(tmp_path: Path, act, n: int = 3, root: str = "data") -> tuple[Bookmark, MockLLM, Loop]:
    bm = Bookmark(tmp_path / root)
    llm = MockLLM(overrides={"specialist:action": act})
    loop = Loop(bm, llm, specialists=(PERCEPTION, ACTION), world_dir=tmp_path / "world")
    asyncio.run(loop.run_ticks(n))
    return bm, llm, loop


def test_the_processor_is_born_and_offered_to_action(tmp_path: Path) -> None:
    assert "processor" in config.BORN_PARTS
    bm, llm, loop = run(tmp_path, setting("low", 1024), n=1)
    own = [c.payload["own"] for c in llm.calls if c.role == "specialist:action"][0]
    assert "set_thinking" in {e["verb"] for e in own["effectors"]}
    assert own["thinking"]["levels"] == list(config.PROCESSOR_LEVELS)
    assert own["thinking"]["max_tokens_bounds"] == list(config.PROCESSOR_MAX_TOKENS_BOUNDS)
    loop.close()
    bm.close()


def test_a_setting_goes_through_the_gate_and_reaches_the_specialists_from_the_next_tick(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, setting("minimal", 1024))
    sets = [e for e in bm.log if e["type"] == "processor"]
    assert sets and sets[0]["tick"] == 2 and sets[0]["payload"] == {"level": "minimal", "max_tokens": 1024}
    tokens = [e for e in bm.log if e["type"] == "token" and e["tick"] == 2][0]["payload"]["bids"]
    effector = [e for e in bm.log if e["type"] == "effector" and e["payload"]["verb"] == "set_thinking"]
    assert not effector[0]["payload"]["allowed"]  # tick 1: effectors stay off after a start
    assert effector[1]["tick"] == 2 and effector[1]["payload"]["bid_id"] in tokens and effector[1]["payload"]["allowed"]
    specialist_calls = [c for c in llm.calls if c.role.startswith("specialist:")]
    action_calls = [c for c in specialist_calls if c.role == "specialist:action"]
    assert len(action_calls) == 3 and [c.tuning for c in action_calls[:2]] == [None, None]  # ticks 1 and 2 as configured
    assert specialist_calls[-1].tuning == {"level": "minimal", "max_tokens": 1024}
    assert all(c.tuning is None for c in llm.calls if not c.role.startswith("specialist:"))  # the rest untouched
    own = [c.payload["own"] for c in llm.calls if c.role == "specialist:action"][-1]
    assert own["thinking"]["current"] == {"level": "minimal", "max_tokens": 1024}
    loop.close()
    bm.close()


@pytest.mark.parametrize("max_tokens", [100, 100000])
def test_reply_lengths_outside_the_bounds_fail_and_change_nothing(tmp_path: Path, max_tokens: int) -> None:
    """The level is closed by the output schema; the length is checked by the processor."""
    bm, llm, loop = run(tmp_path, setting("low", max_tokens))
    assert not [e for e in bm.log if e["type"] == "processor"]
    results = [e["payload"] for e in bm.log if e["type"] == "effector_result"]
    assert results and not any(r["ok"] for r in results)
    assert loop.body.thinking() is None
    loop.close()
    bm.close()


def test_the_setting_survives_a_restart(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, setting("high", 2048))
    loop.close()
    bm.close()
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm, specialists=(PERCEPTION, ACTION), world_dir=tmp_path / "world")
    assert loop.body.thinking() == {"level": "high", "max_tokens": 2048}
    asyncio.run(loop.run_ticks(1))
    assert [c.tuning for c in llm.calls if c.role.startswith("specialist:")][-1] == {"level": "high", "max_tokens": 2048}
    loop.close()
    bm.close()


def test_on_claude_the_setting_becomes_effort_and_max_tokens() -> None:
    assert tuned("regulator", lambda: {"level": "low", "max_tokens": 600}) is None
    assert tuned("specialist:action", lambda: None) is None
    assert CLAUDE_EFFORT_FOR["minimal"] == "low" and CLAUDE_EFFORT_FOR["high"] == "high"
    assert set(CLAUDE_EFFORT_FOR) == set(config.PROCESSOR_LEVELS)
