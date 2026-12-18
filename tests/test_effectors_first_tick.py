"""The designer's change to invariant 9: effectors are on from the first tick of a run when
the last run stopped cleanly or the bookmark is new; after a crash, a watchdog trip or an
aborted tick they stay off until a tick completes."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent import config
from agent.bookmark import Bookmark
from agent.llm import MockLLM
from agent.loop import Loop


def start(data: Path) -> tuple[Bookmark, Loop]:
    bm = Bookmark(data)
    loop = Loop(bm, MockLLM())
    asyncio.run(loop.start())
    return bm, loop


def stop(bm: Bookmark, loop: Loop, clean: bool) -> None:
    if clean:
        bm.log.append("pause", "machinery", {})
    loop.close()
    bm.save()
    bm.close()


def first_run(data: Path, clean: bool = True) -> None:
    bm, loop = start(data)
    asyncio.run(loop.run_ticks(2))
    stop(bm, loop, clean)


def test_a_new_bookmark_starts_with_effectors_on(tmp_path: Path) -> None:
    bm, loop = start(tmp_path / "data")
    assert loop.integrity.gate.enabled
    assert [e["payload"]["reason"] for e in bm.log if e["type"] == "effectors_on"] == ["the bookmark is new"]
    stop(bm, loop, True)


def test_after_a_clean_stop_they_are_on_from_the_first_tick(tmp_path: Path) -> None:
    first_run(tmp_path / "data")
    bm, loop = start(tmp_path / "data")
    assert loop.integrity.gate.enabled
    assert [e for e in bm.log if e["type"] == "effectors_on"][-1]["payload"]["reason"] == "the last run stopped cleanly"
    stop(bm, loop, True)


def test_after_a_crash_they_stay_off_until_a_tick_completes(tmp_path: Path) -> None:
    first_run(tmp_path / "data", clean=False)  # no pause logged: the process died
    bm, loop = start(tmp_path / "data")
    assert not loop.integrity.gate.enabled
    asyncio.run(loop.run_ticks(1))
    t = loop.tick_no
    assert all(e["payload"]["reason"] == "effectors_disabled" for e in bm.log if e["type"] == "effector" and e["tick"] == t)
    assert loop.integrity.gate.enabled  # the complete tick turns them on
    stop(bm, loop, True)


@pytest.mark.parametrize("kind", ["watchdog_fired", "tick_aborted"])
def test_after_a_watchdog_trip_or_an_aborted_tick_they_stay_off(tmp_path: Path, kind: str) -> None:
    data = tmp_path / "data"
    bm, loop = start(data)
    asyncio.run(loop.run_ticks(1))
    bm.log.append("tick_begin", "machinery", {}, 2)
    bm.log.append("integrity", "machinery", {"kind": kind, "detail": "test"}, 2)
    stop(bm, loop, True)  # even with a pause after it
    bm, loop = start(data)
    assert not loop.integrity.gate.enabled
    stop(bm, loop, True)


def test_with_the_switch_off_they_are_off_after_every_start(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "EFFECTORS_ON_AFTER_CLEAN_STOP", False)
    bm, loop = start(tmp_path / "data")
    assert not loop.integrity.gate.enabled
    assert not any(e["type"] == "effectors_on" for e in bm.log)
    stop(bm, loop, True)
