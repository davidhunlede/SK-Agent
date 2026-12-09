"""The watchdog disables effectors when a tick overruns."""
from __future__ import annotations

import asyncio
import time

import pytest

from agent.integrity import Integrity, TickAborted

from .conftest import Recorder, events_of, make_bid, run_tick

SHORT = 0.1


@pytest.fixture
def fast(bookmark):
    integ = Integrity(bookmark, watchdog_seconds=SHORT)
    integ.gate.register("say", Recorder())
    yield integ
    integ.close()


def wait_for_watchdog(integ: Integrity) -> None:
    deadline = time.monotonic() + 5
    while integ.gate.enabled or integ.gate.disabled_reason != "watchdog":
        assert time.monotonic() < deadline, "watchdog did not fire"
        time.sleep(0.01)


def test_overlong_tick_disables_effectors_and_revokes_token(fast, bookmark):
    run_tick(fast, 1)
    assert fast.gate.enabled
    fast.begin_tick(2)
    bid = make_bid(2, 1)
    token = fast.issue_token([bid])
    wait_for_watchdog(fast)
    late = fast.gate.execute(token, bid)
    assert not late.allowed and late.reason == "stale_token"
    fired = [e for e in events_of(bookmark, "integrity") if e["payload"]["kind"] == "watchdog_fired"]
    assert len(fired) == 1 and fired[0]["tick"] == 2
    # The timed-out tick can't complete or get a new token.
    with pytest.raises(TickAborted):
        fast.issue_token([bid])
    assert fast.complete_tick() is False
    assert not fast.gate.enabled
    kinds = [e["payload"]["kind"] for e in events_of(bookmark, "integrity")]
    assert kinds == ["watchdog_fired", "tick_aborted"]


def test_watchdog_fires_while_event_loop_is_blocked(fast):
    run_tick(fast, 1)

    async def blocking_tick() -> bool:
        fast.begin_tick(2)
        time.sleep(SHORT * 4)  # blocks the event loop: no await, no asyncio timer could run
        return fast.gate.enabled

    assert asyncio.run(blocking_tick()) is False
    assert fast.gate.disabled_reason == "watchdog"
    fast.complete_tick()


def test_next_tick_is_mute_then_effectors_return(fast, bookmark):
    run_tick(fast, 1)
    fast.begin_tick(2)
    fast.issue_token([])
    wait_for_watchdog(fast)
    fast.complete_tick()

    fast.watchdog_seconds = 5
    fast.begin_tick(3)
    bid3 = make_bid(3, 1)
    t3 = fast.issue_token([bid3])
    assert fast.gate.execute(t3, bid3).reason == "effectors_disabled"
    assert fast.complete_tick()

    fast.begin_tick(4)
    bid4 = make_bid(4, 1)
    t4 = fast.issue_token([bid4])
    assert fast.gate.execute(t4, bid4).allowed
    fast.complete_tick()


def test_tick_finishing_in_time_trips_nothing(fast, bookmark):
    run_tick(fast, 1)
    run_tick(fast, 2)
    time.sleep(SHORT * 3)  # the cancelled timers must not fire afterwards
    assert fast.gate.enabled
    assert not events_of(bookmark, "integrity")
