"""Save and resume: state comes back, no report does."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from agent import config
from agent.bookmark import Bookmark
from agent.integrity import Integrity

from .conftest import events_of, make_bid, run_tick

MARKER = "MARKER-7f3a: I am an awareness that steers its attention"


def live_a_little(data_dir: Path) -> None:
    """Three ticks; tick 3 logs a report and a shared state whose slot holds it."""
    bm = Bookmark(data_dir)
    integ = Integrity(bm, watchdog_seconds=5)
    run_tick(integ, 1)
    run_tick(integ, 2)
    integ.begin_tick(3)
    bid = make_bid(3, 1, "a thought", kind="thought")
    bm.log.append("bid", "speech", bid, tick=3)
    report = bm.log.append("report", "monitor", {
        "report": MARKER, "claims": [{"text": MARKER, "cites": ["e-2"]}], "open_questions": [],
    }, tick=3)
    bm.log.append("shared_state", "machinery", {"items": [bid["id"]], "slot": report["id"]}, tick=3)
    bm.log.append("usage", "machinery", {"input_tokens": 1200, "output_tokens": 300}, tick=3)
    weights = bm.weights
    weights["personal"] = 1.4
    bm.record_weights(weights, tick=3)
    bm.record_body_plan({"parts": [*config.BIRTH_BODY_PLAN["parts"], {"part": "self_meter", "params": {}}]},
                        {"verb": "grow", "part": "self_meter"}, tick=3)
    integ.issue_token([])
    assert integ.complete_tick()
    integ.close()
    bm.close()


def contains(obj, needle: str) -> bool:
    return needle in json.dumps(obj, default=str)


def test_birth_state(bookmark):
    state = bookmark.resume_state()
    assert state.last_tick == 0
    assert state.weights == {s: 1.0 for s in config.SPECIALISTS}
    assert state.body_plan == config.BIRTH_BODY_PLAN


def test_resume_restores_state_without_any_report(data_dir):
    live_a_little(data_dir)
    bm = Bookmark(data_dir)
    state = bm.resume_state()
    assert state.last_tick == 3 and state.last_tick_complete
    assert state.weights["personal"] == 1.4
    assert [p["part"] for p in state.body_plan["parts"]] == [*config.BORN_PARTS, "self_meter"]
    assert state.head_id == bm.log.head_id
    # No report anywhere in what the new run starts from...
    assert not contains(asdict(state), MARKER)
    assert all(e["type"] != "report" for e in state.last_trace)
    shared = [e for e in state.last_trace if e["type"] == "shared_state"]
    assert shared and shared[0]["payload"]["slot"] is None
    # ...no machinery-only data or timestamps either...
    assert all(e["type"] != "usage" for e in state.last_trace)
    assert all("ts" not in e and "hash" not in e for e in state.last_trace)
    # ...but the report is still in the log, for the designer and the audit.
    assert MARKER in (data_dir / "events.jsonl").read_text(encoding="utf-8")
    assert not contains(json.loads((data_dir / "weights.json").read_text()), MARKER)
    assert not contains(json.loads((data_dir / "body.json").read_text()), MARKER)
    bm.close()


def test_resume_leaves_effectors_off_and_no_token(data_dir):
    live_a_little(data_dir)
    bm = Bookmark(data_dir)
    integ = Integrity(bm)
    assert not integ.gate.enabled and integ.gate._token is None
    integ.close()
    bm.close()


@pytest.mark.parametrize("name,edit", [
    ("weights.json", lambda d: d["weights"].update(personal=4.0)),
    ("body.json", lambda d: d["body_plan"]["parts"].append({"part": "web_read", "params": {}})),
])
def test_edited_bookmark_file_restored_from_log(data_dir, name, edit):
    live_a_little(data_dir)
    path = data_dir / name
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))
    bm = Bookmark(data_dir)
    restored = [e["payload"] for e in events_of(bm, "integrity") if e["payload"]["kind"] == "bookmark_file_restored"]
    assert restored == [{"kind": "bookmark_file_restored", "file": name, "reason": "disagreed with the log",
                         "detail": f"{name} disagreed with the log; rewritten from the log"}]
    assert bm.weights["personal"] == 1.4
    assert [p["part"] for p in bm.body_plan["parts"]] == [*config.BORN_PARTS, "self_meter"]
    assert json.loads(path.read_text()) != data
    bm.close()


def test_crash_between_append_and_save_is_not_an_alarm(data_dir):
    live_a_little(data_dir)
    bm = Bookmark(data_dir)
    weights = bm.weights
    weights["personal"] = 2.0
    bm.record_weights(weights, tick=4)
    bm.log.sync()
    bm.log._fh.close()  # crash: the event is logged, the files were never saved
    bm2 = Bookmark(data_dir)
    assert not events_of(bm2, "integrity")
    assert bm2.weights["personal"] == 2.0
    assert json.loads((data_dir / "weights.json").read_text())["weights"]["personal"] == 2.0
    bm2.close()


def test_weights_outside_bounds_refused(bookmark):
    weights = bookmark.weights
    weights["personal"] = 9.0
    with pytest.raises(ValueError):
        bookmark.record_weights(weights)


def test_a_bookmark_born_with_chat_gets_the_architecture_as_its_body(data_dir):
    """From before the architecture was the body: chat is replaced by the born parts,
    what it grew is kept, and the change is a logged event, so the chain still verifies."""
    bm = Bookmark(data_dir)
    bm.record_body_plan({"parts": [{"part": "chat", "params": {}}, {"part": "self_meter", "params": {}}]},
                        {"verb": "grow", "part": "self_meter", "reason": "old"}, 3)
    bm.close()
    bm = Bookmark(data_dir)
    assert [p["part"] for p in bm.body_plan["parts"]] == [*config.BORN_PARTS, "self_meter"]
    align = [e for e in bm.log if e["type"] == "body"][-1]
    assert align["payload"]["change"]["verb"] == "align" and align["tick"] is None
    n = len(bm.log)
    bm.close()
    bm = Bookmark(data_dir)  # aligned once, not on every open
    assert len(bm.log) == n
    bm.close()
