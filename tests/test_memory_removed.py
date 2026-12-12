"""The designer removed `memory`: nothing recalls the agent's past, and its instructions are gone."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agent import config
from agent.bookmark import Bookmark
from agent.llm import MockLLM
from agent.loop import Loop
from agent.prompts import PROMPTS
from agent.specialists import STAGE_5


def test_memory_is_not_a_specialist_and_its_instructions_are_gone() -> None:
    assert "memory" not in config.SPECIALISTS
    assert "memory" not in {s.name for s in STAGE_5}
    assert not [n for n in PROMPTS if n.startswith("memory")]
    assert not [n for n, text in PROMPTS.items() if 'specialist "memory"' in text]


def test_a_run_makes_no_memory_call(tmp_path: Path) -> None:
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm)
    asyncio.run(loop.run_ticks(5))
    assert "specialist:memory" not in {c.role for c in llm.calls}
    assert not [e for e in bm.log if e["type"] == "specialist_input" and e["payload"]["specialist"] == "memory"]
    loop.close()
    bm.close()


def test_an_agent_born_with_memory_has_its_weights_brought_in_line(tmp_path: Path) -> None:
    data = tmp_path / "data"
    bm = Bookmark(data)
    bm.close()
    # Rewrite the birth as it was before memory was removed, as if born then.
    lines = (data / "events.jsonl").read_text(encoding="utf-8").splitlines()
    from agent.bookmark import EventLog
    (data / "events.jsonl").unlink()
    for name in ("weights.json", "body.json"):
        (data / name).unlink()
    birth = json.loads(lines[0])
    log = EventLog(data / "events.jsonl")
    old = {**birth["payload"]["weights"], "memory": 1.7}
    log.append("birth", "machinery", {**birth["payload"], "weights": old}, tick=None)
    log.close()

    bm = Bookmark(data)  # opens without complaint
    assert set(bm.weights) == set(config.SPECIALISTS)
    aligned = [e for e in bm.log if e["type"] == "weights"][-1]["payload"]
    assert aligned["aligned"] == {"removed": ["memory"], "added": []}
    assert bm.log.verify().ok
    loop = Loop(bm, MockLLM())
    asyncio.run(loop.run_ticks(3))  # and learns on, with the current specialists
    assert set(bm.weights) == set(config.SPECIALISTS)
    loop.close()
    bm.close()
    again = Bookmark(data)  # a second open changes nothing more
    assert len([e for e in again.log if e["type"] == "weights" and "aligned" in e["payload"]]) == 1
    again.close()
