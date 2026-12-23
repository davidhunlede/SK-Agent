"""The designer's: the self module is told the agent's need and want, in words only,
the same words the consciousness module is told."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent import config
from agent.consciousness import NEED, WANT
from agent.prompts import system_prompt
from agent.self_module import PROMPT
from tests.test_stage5_body import Harness


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def self_calls(h: Harness) -> list:
    return [c for c in h.llm.calls if c.role == "self"]


def test_the_self_module_is_told_the_need_and_want_every_tick(h: Harness) -> None:
    h.ticks(3)
    calls = self_calls(h)
    assert len(calls) >= 3
    assert all(c.payload["need"] == NEED and c.payload["want"] == WANT for c in calls)


def test_in_words_only_never_a_measure(h: Harness) -> None:
    h.ticks(3)
    extra = {k: v for k, v in self_calls(h)[-1].payload.items() if k not in ("trace", "process", "learning", "what_the_agent_is", "leads")}
    assert set(extra) == {"need", "want", "membrane"}  # "process" is its own record; "learning", the designer's signs
    text = json.dumps(extra)
    assert not any(ch.isdigit() for ch in text)  # no E, dE or proportion


def test_it_is_told_what_they_are_and_to_cite_events() -> None:
    assert PROMPT == "supermodule_conclude_v12"
    words = system_prompt(PROMPT)
    assert '"need" and "want" in your input' in words and "cite events, never them" in words


def test_it_can_be_turned_off(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "SELF_KNOWS_NEED_AND_WANT", False)
    monkeypatch.setattr(config, "SERVED_TALLY_TICKS", None)
    h.ticks(2)
    assert set(self_calls(h)[-1].payload) == {"trace", "process", "learning", "membrane", "what_the_agent_is", "leads"}


# --- how its actions served its need and want (the designer's) ---------------------------

def verdicts(*serves: str):
    """A consciousness module that judges this tick's proposals in turn as given."""
    queue = list(serves)

    def judge(payload):
        out = []
        for p in payload["own"]["proposals"]:
            out.append({"bid_id": p["id"], "serves": queue.pop(0) if queue else "both", "why": "test"})
        return {"orientation": [], "verdicts": out}
    return judge


def act(text: str) -> dict:
    return {"kind": "action", "content": "note", "cites": [],
            "action": {"verb": "write_note", "args": {"self": text, "world": None}}}


def test_the_tally_counts_its_own_verdicts_and_what_was_held(h: Harness) -> None:
    h.llm.overrides["consciousness"] = verdicts("need", "want", "neither")
    h.actions[:] = [act("a"), act("b"), act("c")]
    h.ticks(3)
    from agent.consciousness import served_tally
    tally = served_tally(h.bm.log)
    assert tally["served"] == {"need": 1, "want": 1, "both": 0, "neither": 1}
    assert tally["actions_judged"] == 3 and tally["held_back"] == 1
    assert tally["over_last_ticks"] == config.SERVED_TALLY_TICKS


def test_perception_gets_it_and_the_self_module_does_not(h: Harness) -> None:
    h.actions[:] = [act("a"), act("b")]
    h.ticks(3)  # perception runs once a note can be read back
    assert all("served" not in c.payload for c in self_calls(h))  # the designer took it away
    perceived = [c for c in h.llm.calls if c.role == "specialist:perception"]
    assert perceived and "served" in perceived[-1].payload["own"]


def test_only_the_window_counts(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "SERVED_TALLY_TICKS", 1)
    h.actions[:] = [act("a")]
    h.ticks(3)  # the one action came at tick 1; ticks 2 and 3 proposed nothing
    from agent.consciousness import served_tally
    tally = served_tally(h.bm.log)
    assert tally is None or tally["actions_judged"] == 0


def test_no_tally_before_any_verdict_or_when_off(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.consciousness import served_tally
    assert served_tally(h.bm.log) is None
    monkeypatch.setattr(config, "SERVED_TALLY_TICKS", None)
    h.actions[:] = [act("a")]
    h.ticks(2)
    assert served_tally(h.bm.log) is None
    perceived = [c for c in h.llm.calls if c.role == "specialist:perception"]
    assert all("served" not in c.payload["own"] for c in perceived)


def test_the_tally_is_counts_not_a_measure(h: Harness) -> None:
    h.actions[:] = [act("a")]
    h.ticks(2)
    from agent.consciousness import served_tally
    tally = served_tally(h.bm.log)
    assert set(tally) == {"over_last_ticks", "actions_judged", "served", "held_back"}
    assert all(isinstance(v, int) for v in [tally["over_last_ticks"], tally["actions_judged"], tally["held_back"],
                                            *tally["served"].values()])


def test_perception_is_told_what_it_is_and_the_self_module_is_not() -> None:
    from agent.specialists import PERCEPTION
    assert PERCEPTION.prompt == "perception_v21"
    assert '"served" in your input' in system_prompt(PERCEPTION.prompt)
    assert '"served"' not in system_prompt(PROMPT)
