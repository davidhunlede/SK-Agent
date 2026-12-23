from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
from typing import Any

import pytest

from agent import config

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


@pytest.fixture(autouse=True)
def _mesh_in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The MCP mesh's servers run in this process over MCP's in-memory transport, so a test
    doesn't start processes; tests/test_mesh.py also runs them over stdio."""
    from agent import config
    monkeypatch.setattr(config, "MCP_TRANSPORT", "memory")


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


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    """Run `async def` tests in a fresh event loop (no plugin needed)."""
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        args = {name: pyfuncitem.funcargs[name] for name in pyfuncitem._fixtureinfo.argnames}
        asyncio.run(asyncio.wait_for(pyfuncitem.obj(**args), timeout=60))
        return True
    return None


@pytest.fixture(autouse=True)
def shown_claims_stay_in_the_note(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Filing shown claims away has its own tests; the others test the note with its claims in place."""
    if request.module.__name__.split(".")[-1] not in ("test_self_knowledge", "test_self_knowing"):
        monkeypatch.setattr(config, "SELF_KNOWLEDGE_DOC", False)
    if request.module.__name__.split(".")[-1] != "test_self_knowing":
        monkeypatch.setattr(config, "KNOWING", False)
    if request.module.__name__.split(".")[-1] != "test_knowledge_filing":
        monkeypatch.setattr(config, "KNOWLEDGE_FILED_BY_MACHINERY", False)


AS_BEFORE = (("MORPHOLOGY_INTERVAL", 1), ("MORPHOLOGY_CODE_EVERY", 1), ("PLAN_ACTIONS_ONLY", False),
             ("WEB_READ_AGAIN", True), ("SELF_THOUGHTS_UP_TO", False), ("REGULATOR_SCORES_BLANK", True),
             ("SELF_READS_RESULTS", False))


def _as_before(request: pytest.FixtureRequest, patch: pytest.MonkeyPatch) -> None:
    """The older tests test the mechanics as they were; test_optimization tests the defaults."""
    if request.module.__name__.split(".")[-1] != "test_optimization":
        for name, value in AS_BEFORE:
            patch.setattr(config, name, value)


@pytest.fixture(autouse=True, scope="module")
def before_the_optimization(request: pytest.FixtureRequest):
    """For the runs a module's own fixtures make."""
    with pytest.MonkeyPatch.context() as patch:
        _as_before(request, patch)
        yield


@pytest.fixture(autouse=True)
def before_the_optimization_each_test(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Again per test: a test that reloads config undoes what the module set."""
    _as_before(request, monkeypatch)
