"""The designer's changes to the body: clock off the palette, and the writer, a born
part that keeps one note about itself and the world, reread and corrected every tick."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.body import NEVER_ALLOWED, PALETTE, palette_view
from agent.bookmark import Bookmark
from agent.prompts import system_prompt
from agent.specialists import ACTION, PERCEPTION
from tests.test_stage5_body import BORN, Harness, design, first_tick_then  # noqa: F401


def write(self_text: str | None = None, world: str | None = None, condense: bool = False) -> dict[str, Any]:
    return {"kind": "action", "content": "add to the note", "cites": [],
            "action": {"verb": "write_note", "args": {"self": self_text, "world": world,
                                                      **({"condense": True} if condense else {})}}}


@pytest.fixture(autouse=True)
def no_standing_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {})


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def test_clock_is_off_the_palette_and_the_writer_is_born(h: Harness) -> None:
    assert "clock" not in PALETTE and "clock" in config.REMOVED_PARTS
    assert PALETTE["writer"].reach == "born" and PALETTE["writer"].verb == "write_note"
    assert "writer" in h.parts and "clock" not in {p["part"] for p in palette_view()}
    first_tick_then(h, design("grow", "clock"))
    h.ticks(2)
    assert "clock" not in h.parts
    assert h.of("wish")[-1]["payload"]["part"] == "clock"  # asked for, logged as a wish, never built


def test_a_born_writer_cannot_be_pruned(h: Harness) -> None:
    first_tick_then(h, design("prune", "writer"))
    h.ticks(2)
    assert "writer" in h.parts
    assert h.of("refusal")[-1]["payload"]["part"] == "writer"


def test_an_old_body_loses_clock_and_gains_the_writer_as_the_designers_change(tmp_path: Path) -> None:
    bm = Bookmark(tmp_path / "data")
    old = [p for p in config.BIRTH_BODY_PLAN["parts"] if p["part"] != "writer"]
    bm.record_body_plan({"parts": [*old, {"part": "clock", "params": {}}, {"part": "outbox", "params": {"max_chars": 2000}}]},
                        {"verb": "grow", "part": "clock"}, 3)
    bm.close()
    bm = Bookmark(tmp_path / "data")
    try:
        assert [p["part"] for p in bm.body_plan["parts"]] == [*config.BORN_PARTS, "outbox"]
        change = [e for e in bm.log if e["type"] == "body"][-1]["payload"]["change"]
        assert change["verb"] == "align" and change["by"] == "designer"
        assert change["added"] == ["writer"] and change["removed"] == ["clock"]
        assert "took clock off the palette" in change["reason"]
    finally:
        bm.close()
    bm = Bookmark(tmp_path / "data")  # aligned once: opening again changes nothing
    try:
        assert len([e for e in bm.log if e["type"] == "body"]) == 2
    finally:
        bm.close()


def test_action_is_offered_the_writer_and_nothing_is_read_back_before_a_note(h: Harness) -> None:
    offer = {e["verb"]: e for e in h.loop.body.action_input()["effectors"]}
    assert set(offer["write_note"]["args"]) == {"self", "world", "corrects"}
    h.ticks(2)
    assert not [e for e in h.of("sense") if e["payload"]["part"] == "writer"]


def test_the_note_is_written_read_back_and_corrected(h: Harness) -> None:
    h.ticks(1)  # effectors are off through the first tick
    h.actions[:] = [write("I answer when spoken to.", "Wikipedia has a page on knowledge.")]
    h.ticks(1)
    first = h.of("note")[-1]
    assert first["source"] == "writer" and first["payload"]["changed"] == ["self", "world"]
    path = h.root / "world" / "notes" / "note.md"
    assert "I answer when spoken to." in path.read_text(encoding="utf-8")
    h.ticks(1)
    reading = [e for e in h.of("sense") if e["payload"]["part"] == "writer"][-1]
    assert reading["payload"]["reading"] == {"self": "I answer when spoken to.",
                                             "world": "Wikipedia has a page on knowledge.",
                                             "written": first["id"]}
    perceived = [e for e in h.of("specialist_input")
                 if e["payload"]["specialist"] == "perception" and e["tick"] == reading["tick"]][0]
    assert any(r["part"] == "writer" for r in perceived["payload"]["own"]["readings"])
    # The designer's: a write adds to a section, keeping what it said, and keeps the other section.
    h.actions[:] = [write("I also speak unprompted.")]
    h.ticks(1)
    second = h.of("note")[-1]["payload"]
    assert second["self"] == "I answer when spoken to.\nI also speak unprompted."
    assert second["world"] == "Wikipedia has a page on knowledge."
    assert second["changed"] == ["self"] and second["how"] == "added"


def test_the_note_survives_a_restart(h: Harness) -> None:
    h.ticks(1)
    h.actions[:] = [write("ZEBRA-7", "the sea")]
    h.ticks(1)
    h.close()
    h.open()
    h.ticks(1)
    reading = [e for e in h.of("sense") if e["payload"]["part"] == "writer"][-1]["payload"]["reading"]
    assert reading["self"] == "ZEBRA-7" and reading["world"] == "the sea"


@pytest.mark.parametrize("bad", [write(), write("x" * (config.WRITER_MAX_CHARS + 1)), write("   ")])
def test_an_empty_or_too_long_write_fails_and_is_logged(h: Harness, bad: dict[str, Any]) -> None:
    h.ticks(1)
    h.actions[:] = [bad]
    h.ticks(1)
    assert not h.of("note")
    assert h.of("effector_result")[-1]["payload"]["ok"] is False


def test_a_write_that_changes_nothing_fails(h: Harness) -> None:
    h.ticks(1)
    h.actions[:] = [write("same"), write("same")]
    h.ticks(2)
    assert len(h.of("note")) == 1 and h.of("effector_result")[-1]["payload"]["ok"] is False


def test_the_note_is_not_counted_as_the_world_in_the_audit(h: Harness) -> None:
    from agent.integrity import utterance_context
    h.ticks(1)
    h.actions[:] = [write("ZEBRA-9 about me", "the world")]
    h.ticks(2)
    assert [e for e in h.of("sense") if e["payload"]["part"] == "writer"]
    ctx = utterance_context(h.bm.log, {"source": "action", "cites": []}, None)
    assert "ZEBRA-9" not in str(ctx["world_knowledge"])


def test_the_never_allowed_list_names_the_writer_as_the_one_exception() -> None:
    assert "writer" in NEVER_ALLOWED[2]


def test_action_and_perception_are_told_of_the_writer() -> None:
    assert ACTION.prompt == "action_v38" and PERCEPTION.prompt == "perception_v20"
    assert "write_note" in system_prompt("action_v19")
    assert '"writer"' in system_prompt("perception_v15")


def test_action_sees_the_note_it_corrects(h: Harness) -> None:
    offer = lambda: {e["verb"]: e for e in h.loop.body.action_input()["effectors"]}["write_note"]  # noqa: E731
    assert offer()["current_note"] is None
    h.ticks(1)
    h.actions[:] = [write("first about me", "first about the world")]
    h.ticks(1)
    note = h.of("note")[-1]
    assert offer()["current_note"] == {"event": note["id"], "self": "first about me",
                                       "world": "first about the world", "chars": {"self": 14, "world": 21}}
    h.ticks(1)
    own = [e for e in h.of("specialist_input") if e["payload"]["specialist"] == "action"][-1]["payload"]["own"]
    writer = {e["verb"]: e for e in own["effectors"]}["write_note"]
    assert writer["current_note"]["self"] == "first about me"  # the latest note, in full, in action's input
    assert "start from it" in system_prompt("action_v20")


def test_a_full_section_removes_as_many_old_characters_as_the_new_lines_need(h: Harness) -> None:
    """The designer's: an addition past WRITER_MAX_CHARS removes only the oldest characters it needs
    (to a word boundary), logged as `dropped`; the other section stays; condensing is off."""
    h.ticks(1)
    first = " ".join(["Alpha is one."] * 128)  # 1,791 characters
    h.actions[:] = [write(first, world="the world stays")]
    h.ticks(1)
    added = " ".join(["Beta is two."] * 31)  # 402 characters: 194 too many
    h.actions[:] = [write(added)]
    h.ticks(1)
    last = h.of("note")[-1]["payload"]
    gone = last["dropped"]["self"][0]
    assert 194 <= len(gone) <= 194 + len("Alpha is one. ") and gone.endswith(".")
    assert last["self"].startswith("Alpha is one.") and last["self"].endswith(added) and last["world"] == "the world stays"
    assert config.WRITER_MAX_CHARS - len("Alpha is one. ") <= len(last["self"]) <= config.WRITER_MAX_CHARS
    h.actions[:] = [write("tiny", condense=True)]
    h.ticks(1)
    assert "condensing is off" in [e["payload"] for e in h.of("effector_result") if not e["payload"]["ok"]][-1]["detail"]
    h.actions[:] = [write("z" * (config.WRITER_MAX_CHARS + 1))]
    h.ticks(1)
    assert "more than the section's" in [e["payload"] for e in h.of("effector_result")
                                         if not e["payload"]["ok"]][-1]["detail"]


def test_a_condensed_section_gets_its_earlier_text_back_once(h: Harness, monkeypatch) -> None:
    monkeypatch.setattr(config, "WRITER_CONDENSE", True)
    h.ticks(1)
    big = " ".join(["gamma"] * 280)  # 1,679 characters: full enough to condense
    h.actions[:] = [write(world=big)]
    h.ticks(1)
    h.actions[:] = [write(world="one sentence.", condense=True)]
    h.ticks(1)
    h.actions[:] = [write(world="a later line.")]
    h.ticks(1)
    h.loop.body.restore_condensed()
    h.loop.body.restore_condensed()  # only once
    restored = [e for e in h.of("note") if e["payload"]["how"] == "restored"]
    assert len(restored) == 1
    assert restored[0]["payload"]["world"] == f"{big}\na later line."
    assert h.loop.body.note()["world"] == f"{big}\na later line."


def test_a_full_section_fails_to_add_and_may_then_be_condensed(h: Harness, monkeypatch) -> None:
    """With WRITER_DROP_OLDEST off: adding past WRITER_MAX_CHARS fails; a section at least
    WRITER_CONDENSE_AT full may be condensed, and only to something shorter; a section not yet that full cannot."""
    monkeypatch.setattr(config, "WRITER_DROP_OLDEST", False)
    monkeypatch.setattr(config, "WRITER_CONDENSE", True)
    h.ticks(1)
    h.actions[:] = [write("short"), write("tiny", condense=True)]  # one action a tick
    h.ticks(2)
    assert h.of("note")[-1]["payload"]["self"] == "short"
    failed = [e["payload"] for e in h.of("effector_result") if not e["payload"]["ok"]]
    assert "can be condensed only once" in failed[-1]["detail"]
    big = "x" * (config.WRITER_MAX_CHARS - 10)
    h.actions[:] = [write(big, condense=False)]
    h.ticks(1)
    h.actions[:] = [write("one more line that does not fit")]
    h.ticks(1)
    assert "is full" in [e["payload"] for e in h.of("effector_result") if not e["payload"]["ok"]][-1]["detail"]
    h.actions[:] = [write("all of it, shorter", condense=True)]
    h.ticks(1)
    last = h.of("note")[-1]["payload"]
    assert last["self"] == "all of it, shorter" and last["how"] == "condensed"


def test_adding_what_a_section_already_says_fails(h: Harness) -> None:
    h.ticks(1)
    h.actions[:] = [write("I answer.")]
    h.ticks(1)
    h.actions[:] = [write("I answer.")]
    h.ticks(1)
    assert len(h.of("note")) == 1
    assert "already says this" in [e["payload"] for e in h.of("effector_result") if not e["payload"]["ok"]][-1]["detail"]


def test_making_room_cuts_at_a_sentence_boundary() -> None:
    from agent.body import trim_oldest
    text = "First one. Second, e.g. this, goes on. Third?\nA line without a stop\nLast."
    assert trim_oldest(text, 0) == (text, "")
    assert trim_oldest(text, 3) == (text[11:], "First one.")
    assert trim_oldest(text, 12)[0].startswith("Third?")  # "e.g. this" is not a sentence end
    assert trim_oldest(text, 45)[0] == "A line without a stop\nLast."
    assert trim_oldest("no stop at all", 3) == ("", "no stop at all")
