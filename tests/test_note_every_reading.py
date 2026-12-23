"""The designer's: the note only grows, and on a tick a web page was read, adding what it taught
to the note is compulsory; the judge also reads what personal is drawn to this tick."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from agent import config, knowledge_doc
from agent.body import PALETTE
from agent.bookmark import Bookmark
from agent.llm import MockLLM
from agent.loop import Loop
from agent.consciousness import PROMPT as JUDGE_PROMPT
from agent.awareness import PROMPT as PLAN_PROMPT
from agent.prompts import system_prompt
from agent.regulator import adds_world
from agent.specialists import ACTION
from tests.test_stage5_body import STANDING, Harness
from tests.test_web_read_every_tick import PAGE, low_for_reads, neither, read

TEXT = "Learning is the acquisition of knowledge."


def note(text: str = "Learning is acquiring knowledge.") -> dict[str, Any]:
    return {"kind": "action", "content": "add to the note", "cites": [],
            "action": {"verb": "write_note", "args": {"world": text}}}


@pytest.fixture
def h(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "STANDING_APPROVAL", STANDING)
    harness = Harness(tmp_path, fetch=lambda url, n: (200, TEXT))
    harness.seen: list[dict[str, Any]] = []  # type: ignore[attr-defined]

    def action(p: dict[str, Any]) -> dict[str, Any]:
        harness.seen.append(p["own"])  # type: ignore[attr-defined]
        return {"bids": list(harness.actions.pop(0)) if harness.actions else []}

    harness.llm.overrides["specialist:action"] = action
    harness.llm.overrides["regulator"] = low_for_notes
    harness.llm.overrides["consciousness"] = neither
    harness.designs[:] = [None, {"kind": "design", "content": "grow web_read", "cites": [],
                                 "action": {"verb": "grow", "args": {"part": "web_read", "reason": "to read",
                                                                     "params": []}}}]
    harness.ticks(2)
    assert "web_read" in harness.parts
    yield harness
    harness.close()


def low_for_notes(payload: dict[str, Any]) -> dict[str, Any]:
    """Scores every read_web and write_note at 0, so only the floor can lift them."""
    out = low_for_reads(payload)
    verbs = {b["id"]: (b.get("action") or {}).get("verb") for b in payload["bids"]}
    for s in out["scores"]:
        if verbs[s["bid_id"]] == "write_note":
            s["priority"] = 0.0
    return out


def writer_entry(own: dict[str, Any]) -> dict[str, Any]:
    return next(e for e in own["effectors"] if e.get("part") == "writer")


def test_after_a_page_is_read_the_note_is_due_with_its_text(h: Harness) -> None:
    h.actions[:] = [[read()], [note()]]
    h.ticks(2)
    first, second = h.seen[-2], h.seen[-1]
    assert "note_due" not in writer_entry(first)
    due = writer_entry(second)
    assert due["note_due"] is True and due["learned_from"][0]["url"] == PAGE
    assert due["learned_from"][0]["text"] == TEXT
    t = h.loop.tick_no
    floored = [r for r in [e["payload"] for e in h.of("admission") if e["tick"] == t][-1]["ranking"]
               if r.get("floored")]
    assert floored
    kept = [e["payload"] for e in h.of("held") if e["tick"] == t]
    assert kept and not any(k["held"] for k in kept)  # the judge said neither; the note is carried out all the same
    notes = [e for e in h.of("note") if e["tick"] == t]
    assert notes and "Learning is acquiring knowledge." in notes[-1]["payload"]["world"]


def test_a_reading_tick_without_a_note_is_logged_never_forced(h: Harness) -> None:
    h.actions[:] = [[read()], []]
    h.ticks(2)
    missed = [e for e in h.of("missed_note") if e["tick"] == h.loop.tick_no]
    assert missed and missed[0]["payload"]["readings"]
    assert not [e for e in h.of("note") if e["tick"] == h.loop.tick_no]


def test_without_a_reading_a_note_is_not_floored(h: Harness) -> None:
    h.actions[:] = [[note()]]
    h.ticks(1)
    t = h.loop.tick_no
    assert "note_due" not in writer_entry(h.seen[-1])
    ranking = [e["payload"] for e in h.of("admission") if e["tick"] == t][-1]["ranking"]
    assert not [r for r in ranking if r.get("floored")]
    assert not h.of("missed_note")


def test_the_judge_reads_what_personal_is_drawn_to(tmp_path: Path) -> None:
    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM())
    asyncio.run(loop.run_ticks(3))
    for t in (1, 2, 3):
        judged = [e["payload"]["own"] for e in bm.log if e["type"] == "consciousness_input" and e["tick"] == t][-1]
        bids = [e for e in bm.log if e["type"] == "bid" and e["tick"] == t and e["source"] == "personal"]
        assert bids and judged["personal"] == [{"event": e["id"], "id": e["payload"]["id"],
                                                "content": e["payload"]["content"],
                                                "cites": e["payload"]["cites"]} for e in bids]
    loop.close()
    bm.close()


def test_the_prompts_and_the_palette_say_the_note_only_grows() -> None:
    assert ACTION.prompt == "action_v44"
    words = system_prompt(ACTION.prompt)
    assert '"note_due": true' in words and "The note only grows" in words
    assert "What personal is drawn to is your direction" in system_prompt(JUDGE_PROMPT)
    assert "The writer only adds to its note" in system_prompt(PLAN_PROMPT)
    does = PALETTE["writer"].does
    assert does.startswith("Adds to one note") and "never rewrites" in does


def test_the_judge_gets_no_plan_and_may_cite_personal(tmp_path: Path) -> None:
    from agent.consciousness import given_events
    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM())
    asyncio.run(loop.run_ticks(3))
    for e in bm.log:
        if e["type"] == "consciousness_input":
            own = e["payload"]["own"]
            assert "plan" not in own and "plan" not in own["process"]
            assert {b["event"] for b in own["personal"]} <= given_events(own)
    words = system_prompt(JUDGE_PROMPT)
    assert "You are not given a plan" in words and '"plan", the plan you made' not in words
    loop.close()
    bm.close()


def test_a_file_read_from_the_inbox_makes_the_note_due_and_is_quoted(h: Harness) -> None:
    """The designer's: what it reads in world/inbox is written about like a web page."""
    text = "The subjectivity of life is what it is like to live it, from the inside."
    inbox = h.root / "world" / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    h.designs[:] = [{"kind": "design", "content": "grow inbox", "cites": [],
                     "action": {"verb": "grow", "args": {"part": "inbox", "reason": "to read", "params": []}}}]
    h.ticks(1)
    (inbox / "paper.txt").write_text(text, encoding="utf-8")
    h.actions[:] = [[note("Life is subjective.")]]
    h.ticks(1)
    t = h.loop.tick_no
    due = writer_entry(h.seen[-1])
    assert due["note_due"] is True
    event = due["learned_from"][0]["event"]
    assert due["learned_from"] == [{"event": event, "file": "paper.txt", "text": text}]
    assert [e for e in h.of("note") if e["tick"] == t]
    assert not [e for e in h.of("missed_note") if e["tick"] == t]
    assert knowledge_doc._web_text(h.loop.log, event) == text
    assert knowledge_doc._reading(h.loop.log, event) == {"file": "paper.txt", "text": text}
    assert "no quote from" in knowledge_doc._quote_problem(h.loop.log, "c", [event], [])
    assert knowledge_doc._quote_problem(h.loop.log, "c", [event], [text]) is None
    assert "a web page or a file in world/inbox was read" in system_prompt(ACTION.prompt)


def test_a_write_that_only_corrects_or_only_speaks_of_itself_is_not_the_due_note(h: Harness) -> None:
    """The designer's: what was read must reach the world section."""
    only_self = {"kind": "action", "content": "correct", "cites": [],
                 "action": {"verb": "write_note", "args": {"self": "I read pages."}}}
    h.actions[:] = [[read()], [only_self]]
    h.ticks(2)
    assert [e for e in h.of("missed_note") if e["tick"] == h.loop.tick_no]
    assert not adds_world({"kind": "action", "action": {"verb": "write_note", "args": {
        "corrects": [{"lead": "a", "with": ""}]}}})
    assert adds_world(note())
