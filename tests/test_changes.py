"""The designer's fixes for a static supermodule: a digest of what changed since the last tick
for its three runs, audits that flag stale citations, unchanged plans and orientations and
thoughts that only record an act, and those flags shown to the next run."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.supermodule import changes, process
from tests.test_stage5_body import Harness
from tests.test_writer import write


@pytest.fixture(autouse=True)
def no_standing_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {})


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def inputs(h: Harness, type_: str) -> list[dict[str, Any]]:
    return [e["payload"]["own"] for e in h.of(type_)]


def audits(h: Harness, kind: str) -> list[dict[str, Any]]:
    return [e["payload"] for e in h.of("audit") if e["payload"].get("kind") == kind]


def test_the_three_runs_get_what_changed_since_the_last_tick(h: Harness) -> None:
    h.ticks(1)
    h.actions[:] = [write("I answer when spoken to.")]
    h.ticks(2)
    note = h.of("note")[-1]
    for own in (inputs(h, "awareness_input")[-1], inputs(h, "consciousness_input")[-1]):
        assert any(i["event"] == note["id"] and i["note_written"] == ["self"] for i in own["changed"])
    selves = [c for c in h.llm.calls if c.role == "self"]
    assert any(i.get("note_written") for i in selves[-1].payload["changed"])
    assert all(i["tick"] >= h.loop.tick_no - 1 for i in changes(h.bm.log, h.loop.tick_no))


def test_stale_citations_and_an_unchanged_plan_are_flagged_and_shown_next_run(h: Harness) -> None:
    h.ticks(1)
    old = h.of("tick_begin")[0]["id"]
    h.llm.overrides["awareness"] = lambda p: {"steps": [
        {"part": "speech", "use": "effector", "what": "say hello", "cites": [old]}]}
    h.ticks(3)
    last = audits(h, "awareness")[-1]
    assert "step 1 cites nothing from this tick or the last" in last["problems"]
    assert "the plan is unchanged from the last" in last["problems"]
    plan = process(h.bm.log)["plan"]
    assert plan["audit"]["problems"] == last["problems"]  # what the next run sees


def test_a_stale_or_unchanged_orientation_is_flagged(h: Harness) -> None:
    h.ticks(1)
    old = h.of("tick_begin")[0]["id"]
    h.llm.overrides["consciousness"] = lambda p: {"orientation": [{"text": "keep going", "cites": [old]}],
                                                  "verdicts": []}
    h.ticks(3)
    last = audits(h, "consciousness")[-1]
    assert "claim 1 cites nothing from this tick or the last" in last["problems"]
    assert "the orientation is unchanged from the last" in last["problems"]
    assert process(h.bm.log)["judgment"]["audit"]["problems"] == last["problems"]


def test_thoughts_that_only_record_an_act_are_flagged_and_shown_to_the_self_module(h: Harness) -> None:
    def verifier(p: dict[str, Any]) -> dict[str, Any]:
        return {"claims": [{"index": i, "supported": True, "why": "ok", "act_record": i == 0}
                           for i in range(len(p["claims"]))], "text_within_claims": True, "why": "ok"}
    h.llm.overrides["verifier"] = verifier
    h.ticks(3)
    assert audits(h, "self")[-1]["act_records"] == [1]
    selves = [c for c in h.llm.calls if c.role == "self"]
    assert selves[-1].payload["process"]["conclusion"]["audit"]["act_records"] == [1]
    assert any(c.prompt == "thoughts_verifier_v1" for c in h.llm.calls if c.role == "verifier")


def test_the_runs_are_told_of_the_digest_and_the_flags() -> None:
    from agent.prompts import system_prompt
    from agent import awareness, consciousness, self_module
    for name in (awareness.PROMPT, consciousness.PROMPT, self_module.PROMPT, self_module.SHORT_PROMPT):
        assert '"changed"' in system_prompt(name) and '"audit"' in system_prompt(name)
    assert "concrete" in system_prompt(awareness.PROMPT)
    assert "act_record" in system_prompt("thoughts_verifier_v1")
