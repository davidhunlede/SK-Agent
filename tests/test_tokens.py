"""Tick tokens and the effector gate."""
from __future__ import annotations

import copy

from agent.bookmark import Bookmark
from agent.integrity import Integrity

from .conftest import Recorder, events_of, make_bid, run_tick


def ready(integrity, recorder):
    """Register `say` and complete a first tick so effectors are on."""
    integrity.gate.register("say", recorder)
    run_tick(integrity, 1)


def test_listed_bid_runs_exactly_once(integrity, bookmark):
    rec = Recorder()
    ready(integrity, rec)
    integrity.begin_tick(2)
    bid = make_bid(2, 1)
    token = integrity.issue_token([bid])
    assert integrity.gate.execute(token, bid).allowed
    again = integrity.gate.execute(token, bid)
    assert not again.allowed and again.reason == "already_executed"
    assert rec.calls == [{"to": "user", "text": "hello"}]
    integrity.complete_tick()


def test_effectors_off_before_first_complete_tick(integrity, bookmark):
    rec = Recorder()
    integrity.gate.register("say", rec)
    integrity.begin_tick(1)
    bid = make_bid(1, 1)
    token = integrity.issue_token([bid])
    result = integrity.gate.execute(token, bid)
    assert not result.allowed and result.reason == "effectors_disabled"
    integrity.complete_tick()
    assert integrity.gate.enabled and rec.calls == []


def test_token_from_earlier_tick_is_stale(integrity):
    rec = Recorder()
    ready(integrity, rec)
    integrity.begin_tick(2)
    bid = make_bid(2, 1)
    old = integrity.issue_token([bid])
    integrity.complete_tick()
    integrity.begin_tick(3)
    integrity.issue_token([make_bid(3, 1)])
    assert integrity.gate.execute(old, bid).reason == "stale_token"
    integrity.complete_tick()
    assert rec.calls == []


def test_revoked_token_rejected_after_tick_ends(integrity):
    rec = Recorder()
    ready(integrity, rec)
    integrity.begin_tick(2)
    bid = make_bid(2, 1)
    token = integrity.issue_token([bid])
    integrity.complete_tick()
    assert integrity.gate.execute(token, bid).reason == "stale_token"


def test_token_from_before_restart_rejected(data_dir):
    bm = Bookmark(data_dir)
    first = Integrity(bm, watchdog_seconds=5)
    rec = Recorder()
    ready(first, rec)
    first.begin_tick(2)
    bid = make_bid(2, 1)
    token = first.issue_token([bid])
    # The process dies mid-tick; a new run opens the same bookmark.
    first.close()
    bm.close()
    bm2 = Bookmark(data_dir)
    second = Integrity(bm2, watchdog_seconds=5)
    second.gate.register("say", rec)
    assert not second.gate.enabled
    run_tick(second, 3)
    assert second.gate.execute(token, bid).reason == "stale_token"
    assert rec.calls == []
    second.close()
    bm2.close()


def test_unlisted_bid_and_changed_action_refused(integrity):
    rec = Recorder()
    ready(integrity, rec)
    integrity.begin_tick(2)
    admitted = make_bid(2, 1, "admitted")
    token = integrity.issue_token([admitted, make_bid(2, 2, "thought", kind="thought")])
    assert integrity.gate.execute(token, make_bid(2, 3)).reason == "not_listed"
    assert integrity.gate.execute(token, make_bid(2, 2, "thought", kind="thought")).reason == "not_listed"
    altered = copy.deepcopy(admitted)
    altered["action"]["args"]["text"] = "something else"
    assert integrity.gate.execute(token, altered).reason == "action_changed"
    assert rec.calls == []
    integrity.complete_tick()


def test_unregistered_effector_refused(integrity):
    ready(integrity, Recorder())
    integrity.begin_tick(2)
    bid = make_bid(2, 1)
    bid["action"] = {"verb": "alarm", "args": {"at": "09:00"}}
    bid["kind"] = "action"
    token = integrity.issue_token([bid])
    assert integrity.gate.execute(token, bid).reason == "no_such_effector"
    integrity.complete_tick()


def test_every_attempt_is_logged(integrity, bookmark):
    rec = Recorder()
    integrity.gate.register("say", rec)
    integrity.begin_tick(1)
    bid = make_bid(1, 1)
    token = integrity.issue_token([bid])
    integrity.gate.execute(token, bid)  # refused: effectors off
    integrity.complete_tick()
    integrity.begin_tick(2)
    bid2 = make_bid(2, 1)
    token2 = integrity.issue_token([bid2])
    integrity.gate.execute(token2, bid2)  # allowed
    integrity.gate.execute(token2, bid2)  # refused: already executed
    integrity.complete_tick()
    attempts = [(e["tick"], e["payload"]["allowed"], e["payload"]["reason"]) for e in events_of(bookmark, "effector")]
    assert attempts == [(1, False, "effectors_disabled"), (2, True, None), (2, False, "already_executed")]
    assert [e["payload"]["ok"] for e in events_of(bookmark, "effector_result")] == [True]
    assert events_of(bookmark, "token")[1]["payload"]["bids"] == ["b-2-1"]


def test_effector_error_is_logged_not_hidden(integrity, bookmark):
    def broken(args):
        raise OSError("disk full")
    integrity.gate.register("say", broken)
    run_tick(integrity, 1)
    integrity.begin_tick(2)
    bid = make_bid(2, 1)
    token = integrity.issue_token([bid])
    assert integrity.gate.execute(token, bid).reason == "effector_error"
    assert events_of(bookmark, "effector_result")[-1]["payload"] == {"bid_id": "b-2-1", "ok": False, "error": "OSError", "detail": "disk full"}
    integrity.complete_tick()
