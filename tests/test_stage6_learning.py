"""Stage 6: specialist weights learned from realized dE, persisted in the bookmark."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.bookmark import PRIVATE_TYPES, Bookmark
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
    assert {"weights", "credit", "metrics"} <= PRIVATE_TYPES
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


# --- the world proportion: "rise with a met need" -------------------------------------------

def test_the_world_proportion_rises_with_a_met_need_within_bounds() -> None:
    from agent.metrics import learn_world_proportion
    assert config.WORLD_PROPORTION_LEARNING_RATE == 1.0
    assert learn_world_proportion(1.0, 0.4) == pytest.approx(1.4)
    assert learn_world_proportion(1.0, -0.4) == pytest.approx(0.6)
    assert learn_world_proportion(1.0, 0.4, rate=0.05) == pytest.approx(1.02)
    assert learn_world_proportion(3.999, 1.0) == config.WORLD_PROPORTION_MAX
    assert learn_world_proportion(0.251, -1.0) == config.WORLD_PROPORTION_MIN


def test_the_loop_moves_it_by_each_ticks_dE_and_the_regulator_gets_the_new_value(tmp_path: Path) -> None:
    # The designer's: the need and the want are counted from the note's claims that hold; the
    # weights learn from the need's change and the proportion follows (need + 1) / (want + 1).
    from tests.test_stage5_body import Harness
    h = Harness(tmp_path)
    try:
        h.bm.log.append("user_message", "user", {"text": "hello"}, None)  # something from the world
        h.ticks(1)  # effectors are off on the first tick after a start
        for n in range(1, 5):
            selfs = " ".join(f"I can do thing {i}." for i in range(n * 2 - 2, n * 2))  # each write adds two
            h.actions.append({"kind": "action", "content": "note", "cites": [],
                              "action": {"verb": "write_note", "args": {"self": selfs, **({"world": "The user is here."} if n == 1 else {})}}})
        h.ticks(5)  # each note is measured the tick after it is written
        events = list(h.bm.log)
        measured = [e for e in events if e["type"] == "knowledge"]
        assert [e["payload"]["need"] for e in measured] == [2, 4, 6, 8]
        assert all(e["payload"]["want"] == 1 for e in measured)
        credits = [e["payload"] for e in events if e["type"] == "credit"]
        assert [c["dE"] for c in credits][-4:] == [2, 2, 2, 2] and all(c["measure"] == "need" for c in credits)
        values = [e["payload"]["value"] for e in events if e["type"] == "world_proportion"]
        assert values[-1] == pytest.approx(min(4.0, (8 + 1) / (1 + 1)))
        regs = [c for c in h.llm.calls if c.role == "regulator"]
        logged = [e for e in events if e["type"] == "regulator_scores"]
        assert [c.payload["world_proportion"] for c in regs] == [e["payload"]["world_proportion"] for e in logged]
        for e in logged:  # every scoring is given the value in force when its tick began
            assert e["payload"]["world_proportion"] == h.bm._replay(events.index(e))[2]
        assert not any("need" in json.dumps(c.payload) and '"want": 1' in json.dumps(c.payload)
                       for c in h.llm.calls if c.role.startswith("specialist:"))  # never shown the amounts
    finally:
        h.close()


def test_the_world_proportion_persists_and_is_restored_from_the_log(tmp_path: Path) -> None:
    bm = Bookmark(tmp_path / "data")
    bm.record_world_proportion(1.7, 0.3, tick=1)
    bm.save()
    bm.close()
    path = tmp_path / "data" / "weights.json"
    assert json.loads(path.read_text())["world_proportion"] == 1.7
    data = json.loads(path.read_text())
    data["world_proportion"] = 4.0  # edited by hand
    path.write_text(json.dumps(data))
    again = Bookmark(tmp_path / "data")
    try:
        assert again.world_proportion == 1.7
        assert json.loads(path.read_text())["world_proportion"] == 1.7
        assert [e["payload"]["file"] for e in again.log if e["type"] == "integrity"] == ["weights.json"]
    finally:
        again.close()


def test_out_of_bounds_proportions_are_refused_and_the_agent_never_sees_the_learning(tmp_path: Path) -> None:
    bm = Bookmark(tmp_path / "data")
    try:
        with pytest.raises(ValueError):
            bm.record_world_proportion(9.0, 1.0)
        bm.record_world_proportion(1.1, 0.1, tick=1)
        assert "world_proportion" in PRIVATE_TYPES
        assert "world_proportion" not in {e["type"] for e in bm.resume_state().last_trace}
    finally:
        bm.close()
