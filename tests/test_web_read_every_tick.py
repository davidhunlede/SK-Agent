"""The designer's: web_read is compulsory every tick, like answering the chat; and the
supermodule concludes in exactly 7 thoughts, from the information the agent gathers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.prompts import system_prompt
from agent.specialists import ACTION
from tests.test_stage5_body import STANDING, Harness

PAGE = "https://en.wikipedia.org/wiki/Learning"


def read(url: str = PAGE) -> dict[str, Any]:
    return {"kind": "action", "content": "read a page", "cites": [], "action": {"verb": "read_web", "args": {"url": url}}}


def low_for_reads(payload: dict[str, Any]) -> dict[str, Any]:
    """A regulator that scores every read_web at 0, so only the floor can lift it."""
    return {"scores": [{"bid_id": b["id"], "predicted_dE": 0.0, "why": "test",
                        "priority": 0.0 if (b.get("action") or {}).get("verb") == "read_web" else 1.0}
                       for b in payload["bids"]]}


def neither(payload: dict[str, Any]) -> dict[str, Any]:
    return {"orientation": [], "verdicts": [{"bid_id": p["id"], "serves": "neither", "why": "no use"}
                                            for p in payload["own"]["proposals"]]}


@pytest.fixture
def h(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "STANDING_APPROVAL", STANDING)
    harness = Harness(tmp_path, fetch=lambda url, n: (200, "Learning is the acquisition of knowledge."))
    harness.llm.overrides["regulator"] = low_for_reads
    harness.llm.overrides["consciousness"] = neither
    harness.designs[:] = [None, {"kind": "design", "content": "grow web_read", "cites": [],
                                 "action": {"verb": "grow", "args": {"part": "web_read", "reason": "to read",
                                                                     "params": []}}}]
    harness.ticks(2)  # web_read is grown at tick 2 under the standing approval
    assert "web_read" in harness.parts
    yield harness
    harness.close()


def test_a_read_web_is_admitted_at_the_floor_and_never_held(h: Harness) -> None:
    h.actions[:] = [read()]
    h.ticks(1)
    t = h.loop.tick_no
    scores = [e["payload"] for e in h.of("admission") if e["tick"] == t][-1]
    floored = [r for r in scores["ranking"] if r.get("floored")]
    assert floored and floored[0]["priority"] == config.USER_PRIORITY_FLOOR
    kept = [e["payload"] for e in h.of("held") if e["tick"] == t]
    assert kept and not kept[0]["held"] and "read_web is always carried out" in kept[0]["why"]
    readings = [e for e in h.of("sense") if e["tick"] == t and e["payload"]["part"] == "web_read"]
    assert readings and readings[-1]["payload"]["reading"]["url"] == PAGE


def test_a_tick_without_a_read_web_is_logged_never_forced(h: Harness) -> None:
    h.ticks(1)
    missed = [e for e in h.of("missed_web_read") if e["tick"] == h.loop.tick_no]
    assert missed
    assert not [e for e in h.of("sense") if e["tick"] == h.loop.tick_no and e["payload"]["part"] == "web_read"]


def test_without_web_read_nothing_is_missed(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    harness.ticks(3)
    assert "web_read" not in harness.parts and not harness.of("missed_web_read")
    harness.close()


def test_it_can_be_turned_off(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "WEB_READ_EVERY_TICK", False)
    h.actions[:] = [read()]
    h.ticks(1)
    t = h.loop.tick_no
    assert not [e for e in h.of("missed_web_read") if e["tick"] == t]
    assert [e["payload"] for e in h.of("held") if e["tick"] == t][0]["held"]  # an ordinary effector again


def test_action_is_told_to_read_every_tick() -> None:
    words = system_prompt(ACTION.prompt)
    assert ACTION.prompt == "action_v26" and "propose one read_web every tick" in words


def test_seven_thoughts_from_the_information_it_gathers() -> None:
    from agent.self_module import PROMPT, SHORT_PROMPT
    assert config.SELF_THOUGHTS == 7
    for name in (PROMPT, SHORT_PROMPT):
        words = system_prompt(name)
        assert "write 7 thoughts, every tick," in words and "from the information it gathers" in words
        assert "only records an act" in words


def test_a_page_read_again_continues_and_its_links_are_listed(h: Harness) -> None:
    """The designer's: the same URL again gives the next part, back to the start at the end."""
    from agent.body import page_links
    page = "".join(f"word{i} " for i in range(1000))  # about 7,900 characters
    h.loop.body.fetch = lambda url, n: (200, page[:n])
    for _ in range(5):
        h.actions[:] = [read()]
        h.ticks(1)
    got = [e["payload"]["reading"] for e in h.of("sense") if e["payload"]["part"] == "web_read"]
    size = h.parts["web_read"]["max_chars"]
    assert [r["from"] for r in got[:2]] == [0, size]
    assert got[1]["text"] == page[size:2 * size] and all(r["of"] == len(page) for r in got)
    assert any(r.get("again_from_start") and r["from"] == 0 for r in got)
    offer = {e["verb"]: e for e in h.loop.body.action_input()["effectors"]}["read_web"]
    assert offer["pages_read"][-1]["url"] == PAGE and "last_links" in offer
    html_text = ('<a href="/wiki/Knowledge">K</a> <a href="/wiki/Special:Random">R</a> '
                 '<a href="https://en.wikipedia.org/wiki/Belief#x">B</a> <a href="/w/index.php?title=X">X</a> '
                 '<a href="#top">T</a> <a href="/wiki/Knowledge">K again</a>')
    assert page_links(html_text, "https://en.wikipedia.org/wiki/Epistemology") == [
        "https://en.wikipedia.org/wiki/Knowledge", "https://en.wikipedia.org/wiki/Belief"]
