from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent.bookmark import Bookmark
from agent.integrity import Integrity


def make_bid(tick: int, n: int, text: str = "hello", kind: str = "utterance") -> dict[str, Any]:
    return {
        "id": f"b-{tick}-{n}", "source": "speech", "part": None, "kind": kind,
        "content": text, "action": {"verb": "say", "args": {"to": "user", "text": text}},
        "cites": [],
    }


class Recorder:
    """A test effector that records what it was asked to do."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, args: dict[str, Any]) -> str:
        self.calls.append(args)
        return "ok"


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def bookmark(data_dir: Path):
    bm = Bookmark(data_dir)
    yield bm
    bm.close()


@pytest.fixture
def integrity(bookmark: Bookmark):
    integ = Integrity(bookmark, watchdog_seconds=5)
    yield integ
    integ.close()


def run_tick(integ: Integrity, tick: int, bids: list[dict[str, Any]] | None = None) -> None:
    integ.begin_tick(tick)
    integ.issue_token(bids or [])
    assert integ.complete_tick()


def events_of(bm: Bookmark, type: str) -> list[dict[str, Any]]:
    return [e for e in bm.log if e["type"] == type]
