"""The designer replaced `social` with `personal`: the agent's own leanings, from what is in focus."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agent import config
from agent.bookmark import Bookmark, EventLog
from agent.llm import MockLLM
from agent.loop import Loop
from agent.prompts import system_prompt
from agent.specialists import PERSONAL, STAGE_5


def test_personal_replaces_social() -> None:
    assert "social" not in config.SPECIALISTS and "personal" in config.SPECIALISTS
    assert "social" not in {s.name for s in STAGE_5} and PERSONAL in STAGE_5
    assert "social" not in config.BORN_PARTS and "personal" in config.BORN_PARTS
    text = system_prompt(PERSONAL.prompt)
    assert 'specialist "personal"' in text and "drawn to" in text and "You cannot read the chat" in text


def test_it_gets_the_grown_parts_and_nothing_of_the_chat(tmp_path: Path) -> None:
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm)
    asyncio.run(loop.run_ticks(3))
    calls = [c for c in llm.calls if c.role == "specialist:personal"]
    assert calls and all(set(c.payload["own"]) == {"architecture", "grown", "interest"} for c in calls)
    born = set(config.BORN_PARTS)
    assert all(g["part"] not in born for c in calls for g in c.payload["own"]["grown"])
    assert all({b["part"] for b in c.payload["own"]["architecture"]} <= set(born) and c.payload["own"]["architecture"]
               for c in calls)
    assert "specialist:social" not in {c.role for c in llm.calls}
    loop.close()
    bm.close()


def _born_with_social(data: Path, weight: float) -> None:
    bm = Bookmark(data)
    bm.close()
    lines = (data / "events.jsonl").read_text(encoding="utf-8").splitlines()
    (data / "events.jsonl").unlink()
    for name in ("weights.json", "body.json"):
        (data / name).unlink()
    birth = json.loads(lines[0])["payload"]
    weights = {("social" if k == "personal" else k): v for k, v in birth["weights"].items()}
    weights["social"] = weight
    parts = [{**p, "part": "social"} if p["part"] == "personal" else p for p in birth["body_plan"]["parts"]]
    log = EventLog(data / "events.jsonl")
    log.append("birth", "machinery", {**birth, "weights": weights, "body_plan": {**birth["body_plan"], "parts": parts}},
               tick=None)
    log.close()


def test_a_bookmark_with_social_gives_its_weight_and_place_to_personal(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _born_with_social(data, 1.6)
    bm = Bookmark(data)
    assert bm.weights["personal"] == 1.6 and "social" not in bm.weights
    aligned = [e for e in bm.log if e["type"] == "weights"][-1]["payload"]["aligned"]
    assert aligned == {"removed": ["social"], "added": ["personal"], "renamed": {"social": "personal"}}
    parts = {p["part"] for p in bm.body_plan["parts"]}
    assert "personal" in parts and "social" not in parts
    change = [e for e in bm.log if e["type"] == "body"][-1]["payload"]["change"]
    assert change["added"] == ["personal"] and change["removed"] == ["social"]
    assert bm.log.verify().ok
    loop = Loop(bm, MockLLM())
    asyncio.run(loop.run_ticks(2))
    assert set(bm.weights) == set(config.SPECIALISTS)
    loop.close()
    bm.close()
    n = len(list(EventLog(data / "events.jsonl")))
    Bookmark(data).close()  # a second open changes nothing more
    assert len(list(EventLog(data / "events.jsonl"))) == n
