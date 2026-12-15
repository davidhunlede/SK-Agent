"""Invented parts (the designer's addition): morphology invents a part with its own code;
the machinery checks it without running it and adds it to the palette, logged; the central
modeler may grow it; its code runs only once the designer approves it, then unsandboxed."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.body import INVENTED, PALETTE, spec_of
from agent.prompts import system_prompt
from tests.test_stage5_body import Harness

SENSE = '''
from pathlib import Path

def sense(ctx):
    Path(ctx["world"]).mkdir(parents=True, exist_ok=True)
    Path(ctx["world"], "ran.txt").write_text("ran")
    return {"tick": ctx["tick"], "said": "hello from an invented sense"}
'''

ACT = '''
def act(input, ctx):
    return input.upper()
'''


def invent(part: str, code: str, kind: str = "sense", does: str = "says hello") -> dict[str, Any]:
    return {"kind": "design", "content": f"invent {part}", "cites": [],
            "action": {"verb": "invent", "args": {"part": part, "kind": kind, "does": does, "code": code,
                                                  "reason": "to see"}}}


def grow(part: str) -> dict[str, Any]:
    return {"kind": "design", "content": f"grow {part}", "cites": [],
            "action": {"verb": "grow", "args": {"part": part, "reason": "to use it", "params": []}}}


def tune(part: str) -> dict[str, Any]:
    return {"kind": "design", "content": f"tune {part}", "cites": [],
            "action": {"verb": "tune", "args": {"part": part, "reason": "new code", "params": []}}}


def deciding_modeler(payload: dict[str, Any]) -> dict[str, Any]:
    """Grows or tunes what morphology proposes; an invention needs no decision to be listed."""
    own = payload["own"]
    p = next((p for p in own["proposals"] if p["action"]["verb"] != "invent"), None)
    if p is None:
        return {"analysis": [], "decision": {"verb": "none", "reason": "nothing to decide"}}
    return {"analysis": [], "decision": {"verb": p["action"]["verb"], "part": p["action"]["args"]["part"],
                                         "reason": "decided", "params": [], "proposals": [p["id"]]}}


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    harness.llm.overrides["modeler"] = deciding_modeler
    yield harness
    harness.close()


def request_for(h: Harness, part: str) -> dict[str, Any]:
    return next(r for r in h.loop.body.requests() if r["part"] == part)


def grown_and_approved(h: Harness, part: str, code: str, kind: str = "sense") -> None:
    h.designs[:] = [None, invent(part, code, kind), grow(part)]
    h.ticks(3)
    h.loop.body.approve(request_for(h, part)["request"])
    h.ticks(2)  # built at the end of the first tick, offered from the next


def test_an_invention_is_checked_and_listed_with_its_code_but_not_run(h: Harness, tmp_path: Path) -> None:
    h.designs[:] = [None, invent("greeter", SENSE)]
    h.ticks(2)
    inv = h.of("invention")
    assert len(inv) == 1 and inv[0]["payload"]["code"] == SENSE and inv[0]["payload"]["kind"] == "sense"
    assert spec_of("greeter").reach == "invented" and "greeter" not in PALETTE
    palette = h.loop.body.morphology_input(2)["palette"]
    assert any(p["part"] == "greeter" and p["code"] == SENSE for p in palette)
    assert any("invented a part: greeter" in m for m in h.posts)
    assert not (tmp_path / "world" / "ran.txt").exists()  # never run
    assert "greeter" not in h.parts


def test_growing_it_waits_for_the_designer_who_is_shown_the_code(h: Harness, tmp_path: Path) -> None:
    h.designs[:] = [None, invent("greeter", SENSE), grow("greeter")]
    h.ticks(4)
    r = request_for(h, "greeter")
    assert r["status"] == "pending" and r["params"] == {"code": INVENTED["greeter"].code_hash}
    assert any(r["request"] in m and "unsandboxed" in m and SENSE in m for m in h.posts)
    assert "greeter" not in h.parts and not (tmp_path / "world" / "ran.txt").exists()


def test_once_approved_a_sense_runs_every_tick_and_perception_reads_it(h: Harness, tmp_path: Path) -> None:
    grown_and_approved(h, "greeter", SENSE)
    assert "greeter" in h.parts
    h.ticks(1)
    readings = [e for e in h.of("sense") if e["payload"]["part"] == "greeter"]
    assert readings and readings[-1]["payload"]["reading"]["said"] == "hello from an invented sense"
    assert (tmp_path / "world" / "ran.txt").exists()
    seen = [c for c in h.llm.calls if c.role == "specialist:perception"][-1].payload["own"]["readings"]
    assert any(r["part"] == "greeter" for r in seen)


def test_an_approved_effector_is_offered_to_action_and_used(h: Harness) -> None:
    grown_and_approved(h, "shouter", ACT, kind="act")
    offered = [c for c in h.llm.calls if c.role == "specialist:action"][-1].payload["own"]["effectors"]
    assert any(e["part"] == "shouter" and e["verb"] == "use" for e in offered)
    h.actions[:] = [{"kind": "action", "content": "shout", "cites": [],
                     "action": {"verb": "use", "args": {"part": "shouter", "input": "hello"}}}]
    h.ticks(1)
    assert h.of("invented_result")[-1]["payload"]["result"] == "HELLO"
    assert any(e["payload"]["verb"] == "use" and e["payload"]["allowed"] for e in h.of("effector"))


def test_a_declined_invention_is_never_built_or_run(h: Harness, tmp_path: Path) -> None:
    h.designs[:] = [None, invent("greeter", SENSE), grow("greeter")]
    h.ticks(3)
    h.loop.body.decline(request_for(h, "greeter")["request"])
    h.ticks(2)
    assert "greeter" not in h.parts and not (tmp_path / "world" / "ran.txt").exists()


@pytest.mark.parametrize("part,code,kind,why", [
    ("self_meter", SENSE, "sense", "already a palette part"),
    ("Bad Name", SENSE, "sense", "lowercase"),
    ("broken", "def sense(ctx):\n    return (", "sense", "does not parse"),
    ("wrong", ACT, "sense", "defines sense(ctx)"),
    ("toomany", "def act(a, b, c):\n    return 1\n", "act", "takes 2 arguments"),
])
def test_a_flawed_invention_is_refused_and_the_refusal_logged(h: Harness, part: str, code: str, kind: str,
                                                              why: str) -> None:
    h.designs[:] = [None, invent(part, code, kind)]
    h.ticks(2)
    assert not h.of("invention")
    refusal = h.of("refusal")[-1]["payload"]
    assert refusal["rule"] == "invention" and why in refusal["reason"]


def test_revised_code_needs_approval_again(h: Harness) -> None:
    grown_and_approved(h, "shouter", ACT, kind="act")
    first = h.parts["shouter"]["code"]
    revised = "def act(input, ctx):\n    return input[::-1]\n"
    h.designs[:] = [invent("shouter", revised, kind="act"), tune("shouter")]
    h.ticks(2)
    assert h.parts["shouter"]["code"] == first  # still the approved code
    r = [r for r in h.loop.body.requests() if r["part"] == "shouter"][-1]
    assert r["verb"] == "tune" and r["status"] == "pending" and r["params"]["code"] != first
    h.loop.body.approve(r["request"])
    h.ticks(1)
    assert h.parts["shouter"]["code"] == r["params"]["code"]


def test_errors_in_its_code_are_logged_and_the_tick_goes_on(h: Harness) -> None:
    grown_and_approved(h, "faulty", "def sense(ctx):\n    raise RuntimeError('oops')\n")
    h.ticks(1)
    assert any("oops" in e["payload"]["error"] for e in h.of("invented_error"))
    assert h.of("tick_end")[-1]["tick"] == h.loop.tick_no


def test_inventions_survive_a_restart(h: Harness) -> None:
    grown_and_approved(h, "greeter", SENSE)
    h.close()
    INVENTED.clear()
    h.open()
    assert spec_of("greeter") is not None and "greeter" in h.parts
    h.ticks(2)
    assert [e for e in h.of("sense") if e["payload"]["part"] == "greeter"]


def test_invention_off_refuses_new_ones_and_stops_grown_ones(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    grown_and_approved(h, "greeter", SENSE)
    monkeypatch.setattr(config, "INVENTION", False)
    before = len([e for e in h.of("sense") if e["payload"]["part"] == "greeter"])
    h.designs[:] = [invent("other", SENSE)]
    h.ticks(2)
    assert len([e for e in h.of("sense") if e["payload"]["part"] == "greeter"]) == before
    assert "invention is off" in h.of("refusal")[-1]["payload"]["reason"]


def test_the_standing_approval_never_covers_an_invention(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {"greeter": {}})
    h.designs[:] = [None, invent("greeter", SENSE), grow("greeter")]
    h.ticks(4)
    assert request_for(h, "greeter")["status"] == "pending"


def test_morphology_and_the_modeler_are_told_how_it_works() -> None:
    m = system_prompt("morphology_v17")
    assert '"invent"' in m and "sense(ctx)" in m and "act(input, ctx)" in m and "approved" in m
    assert "invented" in system_prompt("modeler_v4")
    assert '"use"' in system_prompt("action_v18")
