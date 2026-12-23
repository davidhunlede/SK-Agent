"""The consciousness module's condition (the designer's): a constant condition on the whole
body to act in the agent's interest, given word for word every tick to every part that
proposes or plans; action proposes at least one use of an effector every tick, and a tick
where it proposes none is logged as passive."""
from __future__ import annotations

import asyncio
from pathlib import Path

from agent import config
from agent.bookmark import Bookmark
from agent.llm import MockLLM
from agent.loop import Loop
from agent.prompts import system_prompt

PROPOSING = {"specialist:personal", "specialist:perception", "specialist:action", "specialist:morphology",
             "awareness", "modeler", "consciousness"}
NEUTRAL = {"regulator", "monitor", "self", "verifier", "auditor"}


def run(tmp_path: Path, ticks: int = 3, **overrides) -> tuple[Bookmark, MockLLM, Loop]:
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM(overrides=overrides)
    loop = Loop(bm, llm, world_dir=tmp_path / "world", notify=lambda *a: None)
    asyncio.run(loop.run_ticks(ticks))
    return bm, llm, loop


def test_every_part_that_proposes_or_plans_gets_it_word_for_word_every_tick(tmp_path: Path,
                                                                            monkeypatch) -> None:
    monkeypatch.setattr(config, "PERCEPTION_SKIPS", ())  # so perception has self_meter's reading to run on
    bm, llm, loop = run(tmp_path)
    roles = {c.role for c in llm.calls}
    assert PROPOSING <= roles
    for c in llm.calls:
        own = c.payload.get("own", {})
        if c.role in PROPOSING:
            assert own.get("interest") == config.INTEREST, c.role
            assert '"interest"' in system_prompt(c.prompt), c.prompt
        elif c.role in NEUTRAL:
            assert "interest" not in (own if isinstance(own, dict) else {}) and "interest" not in c.payload, c.role
    loop.close(); bm.close()


def test_action_is_told_to_propose_every_tick(tmp_path: Path) -> None:
    prompt = system_prompt("action_v17")
    assert "at least one use of an effector every tick" in prompt and "passive" in prompt


def test_a_tick_where_action_proposes_nothing_is_logged_as_passive(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, ticks=2, **{"specialist:action": lambda p: {"bids": []}})
    passive = [e for e in bm.log if e["type"] == "passive"]
    assert [e["tick"] for e in passive] == [1, 2]
    assert passive[0]["payload"]["specialist"] == "action"
    loop.close(); bm.close()


def test_a_tick_where_action_proposes_is_not_passive(tmp_path: Path) -> None:
    say = {"kind": "utterance", "content": "speak", "cites": [],
           "action": {"verb": "say", "args": {"to": "user", "text": "hello"}}}
    bm, llm, loop = run(tmp_path, ticks=2, **{"specialist:action": lambda p: {"bids": [say]}})
    assert not [e for e in bm.log if e["type"] == "passive"]
    loop.close(); bm.close()
