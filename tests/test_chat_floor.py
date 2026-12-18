"""The chat floor (invariant 7, USER_PRIORITY_FLOOR): heard messages and replies to
them are admitted, at most one of each per tick, without touching exactness."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.llm import MockLLM, mock_action, mock_perception, mock_regulator
from agent.metrics import exactness
from agent.regulator import Scoring, rank
from agent.schemas import Score
from tests.test_stage3_chat import make, of, send


def role(b: dict[str, Any]) -> str | None:
    """A chat bid's role: "heard" (a percept from the sense user_in) or "reply" (an
    utterance for the effector speech). user_in and speech are no longer specialists."""
    if b["kind"] == "percept" and b.get("part") == "user_in":
        return "heard"
    return "reply" if b["kind"] == "utterance" else None


def chat_last(payload: dict[str, Any]) -> dict[str, Any]:
    """A regulator that ranks every chat bid below everything else."""
    out = mock_regulator(payload)
    by_id = {b["id"]: b for b in payload["bids"]}
    for s in out["scores"]:
        b = by_id[s["bid_id"]]
        if role(b):
            s["priority"] = 0.0
        else:
            s["priority"] = max(s["priority"], 0.5)
    return out


def doubled(behaviour):
    """A specialist that submits its bid twice, to test the one-per-tick cap."""
    def run(payload: dict[str, Any]) -> dict[str, Any]:
        out = behaviour(payload)
        out["bids"] = (out["bids"] * 2)[:2]
        return out
    return run


def runner_with(data_dir: Path, **overrides: Any):
    runner, hub, cmd = make(data_dir)
    runner.llm = MockLLM(overrides={"regulator": chat_last, **overrides})
    return runner, hub, cmd


def bids_by_id(runner) -> dict[str, dict[str, Any]]:
    return {e["payload"]["id"]: e["payload"] for e in of(runner, "bid")}


def test_the_floor_is_on_by_default() -> None:
    assert config.USER_PRIORITY_FLOOR == 1.0


async def test_a_message_is_heard_and_answered_even_when_ranked_last(data_dir: Path) -> None:
    runner, hub, cmd = runner_with(data_dir)
    await runner.start()
    try:
        await send(cmd, runner, "are you there?")
        adm = of(runner, "admission")[-1]["payload"]
        bids = bids_by_id(runner)
        roles = [role(bids[b]) for b in adm["admitted"]]
        assert "heard" in roles and "reply" in roles
        said = of(runner, "utterance")[-1]["payload"]
        assert "are you there?" in said["text"] and said["to"] == "user"
        # The lift is recorded; the regulator's own scores are untouched.
        # the chat floor (morphology's design, now every tick, has a floor of its own)
        floored = [r for r in adm["ranking"] if r.get("floored") and bids[r["bid_id"]]["kind"] != "design"]
        assert {role(bids[r["bid_id"]]) for r in floored} == {"heard", "reply"}
        with_report = [e for e in of(runner, "regulator_scores") if e["payload"]["condition"] == "with_report"][-1]
        raw = {s["bid_id"]: s["priority"] for s in with_report["payload"]["scores"]}
        assert all(raw[r["bid_id"]] == 0.0 for r in floored)
    finally:
        await runner.close()


async def test_guests_are_lifted_too(data_dir: Path) -> None:
    runner, hub, cmd = runner_with(data_dir)
    await runner.start()
    try:
        await cmd.handle("/guest ada")
        await send(cmd, runner, "hello, I'm ada")
        said = of(runner, "utterance")[-1]["payload"]
        assert said["to"] == "guest ada" and "hello, I'm ada" in said["text"]
    finally:
        await runner.close()


async def test_at_most_one_percept_and_one_reply_are_lifted(data_dir: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "EFFECTORS_ON_AFTER_CLEAN_STOP", False)  # written for a first tick that acts nothing
    monkeypatch.setattr(config, "K", 3)  # the floor matters only where there is a bottleneck
    runner, hub, cmd = runner_with(data_dir, **{
        "specialist:perception": doubled(mock_perception), "specialist:action": doubled(mock_action)})
    await runner.start()
    try:
        await send(cmd, runner, "one message")
        adm = of(runner, "admission")[-1]["payload"]
        bids = bids_by_id(runner)
        assert len([b for b in bids.values() if role(b) == "heard" and b["id"].startswith("b-2-")]) == 2
        floored = [r for r in adm["ranking"] if r.get("floored") and bids[r["bid_id"]]["kind"] != "design"]
        assert sorted(role(bids[r["bid_id"]]) for r in floored) == ["heard", "reply"]
        # One slot is left to compete for, and something else won it.
        others = [b for b in adm["admitted"] if not role(bids[b])]
        assert len(adm["admitted"]) == config.K and len(others) == 1
        assert len(of(runner, "utterance")) == 1  # one reply, not two
    finally:
        await runner.close()


async def test_unprompted_speech_is_not_lifted(data_dir: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "K", 3)
    def chatter(payload: dict[str, Any]) -> dict[str, Any]:
        return {"bids": [{"kind": "utterance", "content": "Unprompted.", "cites": [],
                          "action": {"verb": "say", "args": {"to": "user", "text": "Just saying."}}}]}
    runner, hub, cmd = runner_with(data_dir, **{"specialist:action": chatter})
    runner.idle_seconds = 0.05
    await runner.start()
    try:
        await send(cmd, runner, "/observe an idle stretch")
        bids = {e["payload"]["id"]: e["payload"] for e in of(runner, "bid")}
        for e in of(runner, "admission"):
            lifted = [r for r in e["payload"]["ranking"] if r.get("floored") and bids[r["bid_id"]]["kind"] != "design"]
            assert not lifted  # it competes, unlifted (designs have a floor of their own)
    finally:
        await runner.close()


def test_rank_without_a_floor_lifts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "USER_PRIORITY_FLOOR", None)
    bids = [{"id": "b-1-1", "source": "perception", "part": "user_in", "kind": "percept", "cites": ["e-1"]},
            {"id": "b-1-2", "source": "action", "kind": "utterance", "cites": ["e-1"]},
            {"id": "b-1-3", "source": "social", "kind": "thought", "cites": []}]
    scores = tuple(Score(bid_id=b["id"], priority=p, predicted_dE=0.0, why="")
                   for b, p in zip(bids, (0.1, 0.2, 0.9)))
    ranked = rank(bids, Scoring("with_report", scores, (), None), {}, frozenset({"e-1"}))
    assert [r.bid["id"] for r in ranked] == ["b-1-3", "b-1-2", "b-1-1"]
    assert not any(r.floored for r in ranked)
    monkeypatch.setattr(config, "USER_PRIORITY_FLOOR", 1.0)
    ranked = rank(bids, Scoring("with_report", scores, (), None), {}, frozenset({"e-1"}))
    assert [r.bid["id"] for r in ranked][:2] == ["b-1-1", "b-1-2"] and ranked[0].floored


async def test_exactness_uses_the_regulators_own_scores(data_dir: Path) -> None:
    runner, hub, cmd = runner_with(data_dir)
    await runner.start()
    try:
        await send(cmd, runner, "hello")
        t = of(runner, "metrics")[-1]["tick"]
        scores = {e["payload"]["condition"]: [s["priority"] for s in e["payload"]["scores"]]
                  for e in of(runner, "regulator_scores") if e["tick"] == t}
        assert of(runner, "metrics")[-1]["payload"]["E"] == pytest.approx(
            exactness(scores["with_report"], scores["blank"]))
    finally:
        await runner.close()



async def test_the_world_proportion_reaches_the_regulator_and_is_logged(
        data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "WORLD_PROPORTION", 0.5)
    seen: list[dict[str, Any]] = []

    def spy(payload: dict[str, Any]) -> dict[str, Any]:
        seen.append(payload)
        return mock_regulator(payload)
    runner, hub, cmd = make(data_dir)
    runner.llm = MockLLM(overrides={"regulator": spy})
    await runner.start()
    try:
        await send(cmd, runner, "hello")
        # It starts at the configured value; after a tick it follows need against want (the designer's).
        assert seen and seen[0]["world_proportion"] == 0.5
        scored = of(runner, "regulator_scores")
        assert [e["payload"]["world_proportion"] for e in scored] == [p["world_proportion"] for p in seen]
    finally:
        await runner.close()
