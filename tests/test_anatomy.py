"""The designer's: the supermodule, and no other part, is told what the agent is: its whole
architecture as designed, with its body read from the current plan."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent import config
from agent.anatomy import what_the_agent_is
from agent.prompts import system_prompt
from tests.test_stage5_body import Harness


@pytest.fixture(autouse=True)
def no_standing_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {})


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def test_all_three_runs_are_told_what_the_agent_is_and_no_other_part(h: Harness) -> None:
    h.ticks(2)
    from agent.anatomy import DEFINITION
    told = {c.role for c in h.llm.calls if DEFINITION in json.dumps(c.payload)}
    # The monitor sees it only listed by name; the verifier reads it only inside a cited input event.
    assert told - {"verifier"} == {"awareness", "consciousness", "self"}
    account = [c for c in h.llm.calls if c.role == "self"][-1].payload["what_the_agent_is"]
    assert set(account) == {"definition", "layers", "tick", "body", "rules", "need_and_learning", "membrane"}
    assert "running loop" in account["definition"]
    assert {p["part"] for p in account["body"]} == set(h.parts)  # the current body, part by part


def test_it_follows_the_body_and_carries_no_measured_values(h: Harness) -> None:
    h.ticks(2)
    before = {p["part"] for p in what_the_agent_is(h.parts)["body"]}
    grown = what_the_agent_is({**h.parts, "self_meter": {"window_ticks": 10}})
    assert {p["part"] for p in grown["body"]} - before == {"self_meter"}
    text = json.dumps(what_the_agent_is(h.parts))
    for value in ('"E"', "dE", "weights\":", "need\":", "want\":"):
        assert value not in text


def test_the_runs_are_told_how_to_take_it() -> None:
    from agent import awareness, consciousness, self_module
    for name in (awareness.PROMPT, consciousness.PROMPT, self_module.PROMPT, self_module.SHORT_PROMPT):
        assert '"what_the_agent_is"' in system_prompt(name) and "cite events, never it" in system_prompt(name)


def test_it_can_be_turned_off(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "SUPERMODULE_KNOWS_AGENT", False)
    h.ticks(2)
    assert not any("what_the_agent_is" in json.dumps(c.payload) for c in h.llm.calls)
