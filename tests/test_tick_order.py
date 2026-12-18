"""The designer's order for a tick: morphology every tick; at the gate, designs first,
then actions and the body's other effectors, and what speech says last; and the self
module concludes itself in exactly 4 thoughts (fewer or more is logged, never blocked)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agent import config
from agent.bookmark import Bookmark
from agent.llm import MockLLM
from agent.loop import Loop
from agent.specialists import ACTION, MORPHOLOGY, PERCEPTION, Specialist

DOER = Specialist("doer", "doer_test", lambda ctx: {})


def doer(payload: dict[str, Any]) -> dict[str, Any]:
    return {"bids": [{"kind": "action", "content": "Write a note.", "cites": [],
                      "action": {"verb": "write_outbox", "args": {"name": "n.txt", "text": "hi"}}}]}


def test_morphology_runs_every_tick() -> None:
    assert config.MORPHOLOGY_EVERY == 1 and all(MORPHOLOGY.active(t) for t in range(1, 8))


def test_designs_first_then_actions_then_speech(tmp_path: Path) -> None:
    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM(overrides={"specialist:doer": doer}), specialists=(PERCEPTION, ACTION, DOER, MORPHOLOGY))
    loop.integrity.gate.register("say", lambda args: "said")
    loop.integrity.gate.register("write_outbox", lambda args: "written")
    asyncio.run(loop.run_ticks(1))
    bm.log.append("user_message", "user", {"text": "hello"})
    asyncio.run(loop.run_ticks(1))
    verbs = [e["payload"]["verb"] for e in bm.log if e["type"] == "effector" and e["tick"] == 2]
    assert "grow" in verbs and "write_outbox" in verbs and "say" in verbs
    assert verbs.index("grow") < verbs.index("write_outbox") < verbs.index("say")
    assert verbs[-1] == "say"
    loop.close(); bm.close()


def test_the_self_module_gives_exactly_seven_thoughts(tmp_path: Path) -> None:
    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM())
    asyncio.run(loop.run_ticks(3))
    thoughts = [e["payload"]["thoughts"] for e in bm.log if e["type"] == "self_thoughts"]
    assert thoughts and all(len(t) == config.SELF_THOUGHTS == 7 for t in thoughts)
    audits = [e["payload"] for e in bm.log if e["type"] == "audit" and e["payload"]["kind"] == "self"]
    assert all(not a["problems"] for a in audits)
    loop.close(); bm.close()


def test_fewer_thoughts_are_logged_never_blocked(tmp_path: Path) -> None:
    def one(payload):
        e = payload["trace"][0]
        return {"thoughts": [{"text": f"A {e['type']} came.", "cites": [e["id"]]}]}
    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM(overrides={"self": one}))
    asyncio.run(loop.run_ticks(2))
    audits = [e["payload"] for e in bm.log if e["type"] == "audit" and e["payload"]["kind"] == "self"]
    assert audits and all("fewer than 7" in " ".join(a["problems"]) for a in audits)
    assert len(loop.state.thoughts) == 1  # still passed on to speech
    loop.close(); bm.close()
