"""The designer's change: the audits that block nothing (the central modeler's analysis,
what the agent said, the self module's thoughts) run alongside the monitor and the report
check, so a tick is four rounds of model calls, each waiting on the one before."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from agent.bookmark import Bookmark
from agent.llm import MockLLM
from agent.loop import Loop


class Timed(MockLLM):
    """Each call takes a moment; when each started and ended is recorded."""

    def __init__(self) -> None:
        super().__init__()
        self.spans: list[tuple[str, float, float]] = []

    async def call(self, role: str, prompt: str, payload: dict[str, Any], schema: Any) -> Any:
        start = time.monotonic()
        await asyncio.sleep(0.05)
        out = await super().call(role, prompt, payload, schema)
        self.spans.append((role, start, time.monotonic()))
        return out


def rounds(spans: list[tuple[str, float, float]]) -> list[list[str]]:
    """Calls that overlap in time are one round; a call that starts after another ended begins the next."""
    out: list[list[str]] = []
    end = -1.0
    for role, start, stop in sorted(spans, key=lambda s: s[1]):
        if start >= end:
            out.append([])
        out[-1].append(role)
        end = max(end, stop) if start < end else stop
    return out


def test_a_tick_with_a_reply_and_a_body_change_is_four_rounds(tmp_path: Path) -> None:
    bm = Bookmark(tmp_path / "data")
    llm = Timed()
    loop = Loop(bm, llm, world_dir=tmp_path / "world", notify=lambda *a: None)
    loop.integrity.gate.register("say", lambda args: "user")
    asyncio.run(loop.run_ticks(1))  # effectors stay off on the first tick after a start
    bm.log.append("user_message", "user", {"text": "hello"})
    llm.spans.clear()
    asyncio.run(loop.run_ticks(1))
    got = rounds(llm.spans)
    assert len(got) == 4, got
    assert sorted(got[2]) == ["auditor", "monitor", "self", "verifier"]  # the modeler's analysis, what was said
    assert sorted(got[3]) == ["verifier", "verifier"]  # the report check, the thoughts' audit
    kinds = [e["payload"].get("kind") for e in bm.log if e["type"] == "audit" and e["tick"] == 2]
    assert "modeler" in kinds and any(e["type"] == "audit" and e["tick"] == 2 and "of" in e["payload"]
                                      for e in bm.log)
    assert [e for e in bm.log if e["type"] == "utterance_audit" and e["tick"] == 2] or \
        any(e["type"] == "audit" and e["payload"].get("kind") == "utterance" for e in bm.log)
    loop.close(); bm.close()


def test_the_moved_audits_are_logged_in_their_tick_and_never_reach_the_monitor(tmp_path: Path) -> None:
    """Audit verdicts are machinery-only: moving them changes when they run, not what anything sees."""
    bm = Bookmark(tmp_path / "data")
    llm = Timed()
    loop = Loop(bm, llm, world_dir=tmp_path / "world", notify=lambda *a: None)
    asyncio.run(loop.run_ticks(3))
    for t in (1, 2, 3):
        tick = [e for e in bm.log if e["tick"] == t]
        kinds = [e["payload"].get("kind") for e in tick if e["type"] == "audit"]
        assert "modeler" in kinds, t
        assert tick[-1]["type"] == "tick_end" or any(e["type"] == "shared_state" for e in tick)
    for call in (c for c in llm.calls if c.role in ("monitor", "self")):
        assert not any(ev["type"] == "audit" for ev in call.payload["trace"])
    loop.close(); bm.close()
