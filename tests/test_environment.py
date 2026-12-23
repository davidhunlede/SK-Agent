"""The environment map (the designer's): the world the body can reach and its abilities,
built by the machinery each tick for the awareness and consciousness modules. No rules,
no chat text, no resource data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.awareness import PROMPT as AWARENESS_PROMPT
from agent.consciousness import PROMPT as CONSCIOUSNESS_PROMPT
from agent.prompts import system_prompt
from tests.test_stage5_body import Harness, design, first_tick_then


@pytest.fixture(autouse=True)
def no_standing_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {})


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def inputs(h: Harness, type: str) -> list[dict[str, Any]]:
    return [e["payload"]["own"] for e in h.bm.log if e["type"] == type]


def test_both_modules_get_the_map_every_tick(h: Harness) -> None:
    h.ticks(2)
    aware, conscious = inputs(h, "awareness_input"), inputs(h, "consciousness_input")
    assert len(aware) == 2 and all("environment" in a for a in aware)
    assert conscious and all("environment" in c for c in conscious)
    env = aware[-1]["environment"]
    assert set(env) == {"world", "environment", "beyond_reach"}  # the designer's: the body is its environment
    assert env["world"]["chat"] == {"present": ["user"], "reached_by": ["user_in", "speech"]}


def test_it_lists_the_folders_and_their_files_and_what_reaches_them(h: Harness) -> None:
    (h.root / "world" / "inbox").mkdir(parents=True)
    (h.root / "world" / "inbox" / "letter.txt").write_text("hi")
    (h.root / "world" / "library").mkdir()
    (h.root / "world" / "library" / "essay.md").write_text("x")
    (h.root / "world" / "library" / ".hidden").write_text("x")
    env = h.loop.body.environment_map(("user",))
    folders = {f["folder"]: f for f in env["world"]["folders"]}
    assert folders["world/inbox"]["files"] == ["letter.txt"]
    assert folders["world/inbox"]["reached_by"] == "inbox (not grown)"
    assert folders["world/library"]["files"] == ["essay.md"] and folders["world/library"]["reached_by"] is None


def test_a_grown_part_reaches_its_folder(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {"inbox": {}})  # outward since palette 4
    first_tick_then(h, design("grow", "inbox"))
    h.ticks(2)
    (h.root / "world" / "inbox").mkdir(parents=True, exist_ok=True)
    folders = {f["folder"]: f for f in h.loop.body.environment_map(("user",))["world"]["folders"]}
    assert folders["world/inbox"]["reached_by"] == "inbox"


def test_it_lists_abilities_their_record_and_what_could_be_grown(h: Harness) -> None:
    h.ticks(1)  # effectors off: the start-up tick's actions are not allowed
    h.actions[:] = [{"kind": "action", "content": "note", "cites": [],
                     "action": {"verb": "write_note", "args": {"self": "me", "world": None}}}]
    h.ticks(1)
    ab = h.loop.body.environment_map(("user",))["environment"]
    effectors = {e["part"]: e for e in ab["body"]["effectors"]}
    assert {"speech", "writer", "processor"} <= set(effectors)
    assert effectors["writer"]["recent_uses"]["carried_out"] == 1
    assert effectors["processor"]["acts_by_its_own_rule"] is True
    assert {s["part"] for s in ab["body"]["senses"]} == {"user_in"}
    assert effectors["speech"]["reaches_world"] and not effectors["writer"]["reaches_world"]
    assert "supermodule" in {a["part"] for a in ab["body"]["architecture"]}
    grow = {g["part"]: g for g in ab["could_grow"]}
    assert "clock" not in grow and grow["outbox"]["approval"] == "none needed"
    assert grow["inbox"]["approval"] == grow["chat_rhythm"]["approval"] == "the designer's"  # outward now
    assert grow["inbox"]["reaches_world"] and not grow["outbox"]["reaches_world"]
    assert grow["web_read"]["approval"] == "the designer's"
    assert ab["can_invent_parts"] is config.INVENTION


def test_standing_approval_shows_in_what_could_be_grown(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {"web_read": {"domains": "en.wikipedia.org"}})
    env = h.loop.body.environment_map(("user",))
    grow = {g["part"]: g for g in env["environment"]["could_grow"]}
    assert grow["web_read"]["approval"] == "standing"
    assert env["world"]["web"] == {"domains": ["en.wikipedia.org"], "reached_by": "web_read (not grown)"}


def test_no_rules_no_chat_text_no_resource_data(h: Harness) -> None:
    h.ticks(2)
    env = inputs(h, "awareness_input")[-1]["environment"]
    text = json.dumps(env).lower()
    for rule in ("watchdog", "effectors_disabled", "first tick", "gate", "tokens_today", "tokens_left_today", "latency_ms"):
        assert rule not in text, rule
    assert set(env["world"]["chat"]) == {"present", "reached_by"}  # who is there, never what was said


def test_it_can_be_turned_off(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "ENVIRONMENT_MAP", False)
    h.ticks(1)
    assert "environment" not in inputs(h, "awareness_input")[-1]


def test_the_modules_are_told_what_the_map_is() -> None:
    assert AWARENESS_PROMPT == "supermodule_plan_v12" and CONSCIOUSNESS_PROMPT == "supermodule_judge_v11"
    for name in (AWARENESS_PROMPT, CONSCIOUSNESS_PROMPT):
        text = system_prompt(name)
        assert '"environment" in your input is a map' in text and "the agent's environment is its body" in text
        assert "the world is whatever its parts reach outward" in text and '"abilities"' not in text


def test_the_world_is_what_its_parts_reach_outward_and_the_body_is_its_environment(h: Harness) -> None:
    # The designer's definitions: inbox and library are reached outward (the world); outbox and
    # notes are reached from inside (its environment).
    for d in ("inbox", "library", "outbox", "notes"):
        (h.root / "world" / d).mkdir(parents=True, exist_ok=True)
    env = h.loop.body.environment_map(("user",))
    world = {f["folder"] for f in env["world"]["folders"]}
    places = {f["folder"] for f in env["environment"]["places"]}
    assert {"world/inbox", "world/library"} <= world and not {"world/outbox", "world/notes"} & world
    assert {"world/outbox", "world/notes"} == places
