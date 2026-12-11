"""Stage 6: specialist weights learned from realized dE, persisted in the bookmark."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.bookmark import Bookmark, memory_scope
from agent.llm import MockLLM
from agent.loop import Loop
from agent.metrics import learn_weights
from agent.llm import Usage
from agent.regulator import Scoring, rank
from agent.schemas import Score


def item(source: str, realized: float, predicted: float) -> dict[str, Any]:
    return {"bid_id": "b", "source": source, "part": None, "realized_dE": realized, "predicted_dE": predicted}


def test_the_rule_is_clip_of_w_plus_rate_times_realized_minus_predicted() -> None:
    w = {"memory": 1.0, "social": 1.0}
    out = learn_weights(w, [item("memory", 0.3, 0.1), item("social", -0.2, 0.0)])
    assert out == pytest.approx({"memory": 1.0 + 0.05 * 0.2, "social": 1.0 - 0.05 * 0.2})
    assert w == {"memory": 1.0, "social": 1.0}  # a new dict; the old one is untouched


def test_each_item_counts_and_the_bounds_hold() -> None:
    w = {"memory": 3.99, "social": 0.26}
    out = learn_weights(w, [item("memory", 1.0, 0.0), item("memory", 1.0, 0.0), item("social", -1.0, 0.0)])
    assert out == {"memory": config.WEIGHT_MAX, "social": config.WEIGHT_MIN}


def test_the_observer_has_no_weight_and_teaches_nothing() -> None:
    assert learn_weights({"memory": 1.0}, [item("observer", 5.0, 0.0)]) == {"memory": 1.0}


def test_ranking_multiplies_priorities_by_the_weights() -> None:
    bids = [{"id": f"b-1-{i}", "source": s, "kind": "thought", "cites": []} for i, s in enumerate(["memory", "social"], 1)]
    scoring = Scoring("with_report", (Score(bid_id="b-1-1", priority=0.6, predicted_dE=0, why=""),
                                      Score(bid_id="b-1-2", priority=0.5, predicted_dE=0, why="")), (), Usage())
    assert [r.bid["source"] for r in rank(bids, scoring, {"memory": 1.0, "social": 1.0})] == ["memory", "social"]
    assert [r.bid["source"] for r in rank(bids, scoring, {"memory": 0.5, "social": 1.5})] == ["social", "memory"]


@pytest.fixture
def ran(tmp_path: Path):
    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM(), world_dir=tmp_path / "world", watchdog_seconds=30)
    asyncio.run(loop.run_ticks(30))
    loop.close()
    yield bm, tmp_path
    bm.close()


def test_the_loop_learns_from_every_credit_and_logs_each_change(ran) -> None:
    bm, _ = ran
    events = list(bm.log)
    weights = {s: config.WEIGHT_INITIAL for s in config.SPECIALISTS}
    learned = 0
    for e in events:
        if e["type"] == "credit":
            expected = learn_weights(weights, e["payload"]["items"])
            if expected != weights:
                nxt = events[events.index(e) + 1]
                assert nxt["type"] == "weights" and nxt["tick"] == e["tick"]
                assert nxt["payload"]["weights"] == pytest.approx(expected)
                weights = nxt["payload"]["weights"]
                learned += 1
    assert learned > 10 and weights != {s: 1.0 for s in config.SPECIALISTS}
    assert bm.weights == pytest.approx(weights)


def test_the_next_tick_ranks_with_the_new_weights(ran) -> None:
    bm, _ = ran
    events = list(bm.log)
    for i, e in enumerate(events):
        if e["type"] == "admission" and e["payload"]["ranking"]:
            in_force = bm._replay(i)[0]
            for r in e["payload"]["ranking"]:
                source = next(x["payload"]["source"] for x in events if x["type"] == "bid" and x["payload"]["id"] == r["bid_id"])
                assert r["weight"] == in_force.get(source, 1.0)


def test_the_weights_persist_and_survive_a_restart(ran) -> None:
    bm, root = ran
    learned = bm.weights
    saved = json.loads((root / "data" / "weights.json").read_text())["weights"]
    assert saved == pytest.approx(learned)
    bm.close()
    again = Bookmark(root / "data")
    try:
        assert again.weights == pytest.approx(learned)
        assert again.resume_state().weights == pytest.approx(learned)
    finally:
        again.close()


def test_the_agent_is_not_shown_its_weights(ran) -> None:
    bm, _ = ran
    events = list(bm.log)
    assert not [e for e in memory_scope(events) if e["type"] in ("weights", "credit", "metrics")]
    trace_types = {e["type"] for e in bm.resume_state().last_trace}
    assert "weights" not in trace_types


def test_the_monitor_never_receives_a_weights_event(tmp_path: Path) -> None:
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm, world_dir=tmp_path / "world", watchdog_seconds=30)
    asyncio.run(loop.run_ticks(15))
    loop.close()
    try:
        assert any(e["type"] == "weights" for e in bm.log)
        for call in llm.calls:
            if call.role == "monitor":
                assert all(e["type"] not in ("weights", "credit", "metrics") for e in call.payload["trace"])
    finally:
        bm.close()
