"""Integrity, the only procedural rule, enforced by the machinery outside the loop.

Stage 1: tick tokens, the effector gate and the watchdog.
- A token is issued at step 4 for the admitted action, utterance and design bids,
  and revoked at the end of step 7 or when the watchdog fires.
- The gate runs a bid only with the current token, only if the bid is listed,
  only if its action is unchanged since admission, and only once.
- Effectors start disabled in every run and are enabled by a complete tick.
  The watchdog disables them; the next complete tick enables them again.

The report checks join this module in stage 2. The never-allowed list belongs to
the builder (body.py), not here: integrity is one rule.
"""
from __future__ import annotations

import hashlib
import secrets
import threading
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

from agent import config
from agent.bookmark import Bookmark, EventLog, canonical

ACTING_KINDS = frozenset({"action", "utterance", "design"})

Effector = Callable[[dict[str, Any]], Any]


def action_digest(action: Any) -> str:
    return hashlib.sha256(canonical(action)).hexdigest()


@dataclass(frozen=True)
class TickToken:
    tick: int
    nonce: str = field(repr=False)
    digests: Mapping[str, str]  # bid id -> digest of its action

    def lists(self, bid_id: str) -> bool:
        return bid_id in self.digests


@dataclass(frozen=True)
class GateResult:
    allowed: bool
    reason: str | None = None
    result: Any = None


class EffectorGate:
    """The only path from an admitted bid to an effector."""

    def __init__(self, log: EventLog) -> None:
        self._log = log
        self._lock = threading.RLock()
        self._effectors: dict[str, Effector] = {}
        self._token: TickToken | None = None
        self._executed: set[str] = set()
        self._enabled = False
        self.disabled_reason: str | None = "no complete tick yet in this run"

    def register(self, verb: str, effector: Effector) -> None:
        with self._lock:
            self._effectors[verb] = effector

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def enable(self) -> None:
        with self._lock:
            self._enabled = True
            self.disabled_reason = None

    def disable(self, reason: str) -> None:
        with self._lock:
            self._enabled = False
            self.disabled_reason = reason

    def issue(self, tick: int, bids: list[dict[str, Any]]) -> TickToken:
        digests = {b["id"]: action_digest(b["action"]) for b in bids if b["kind"] in ACTING_KINDS}
        token = TickToken(tick, secrets.token_hex(16), MappingProxyType(dict(digests)))
        with self._lock:
            self._token = token
            self._executed = set()
        self._log.append("token", "machinery", {"bids": sorted(digests), "digests": digests}, tick)
        return token

    def revoke(self) -> None:
        with self._lock:
            self._token = None

    def _refusal(self, token: TickToken, bid: dict[str, Any]) -> str | None:
        if self._token is None or token is not self._token:
            return "stale_token"
        if not self._enabled:
            return "effectors_disabled"
        if not token.lists(bid["id"]):
            return "not_listed"
        if token.digests[bid["id"]] != action_digest(bid["action"]):
            return "action_changed"
        if bid["id"] in self._executed:
            return "already_executed"
        if bid["action"]["verb"] not in self._effectors:
            return "no_such_effector"
        return None

    def execute(self, token: TickToken, bid: dict[str, Any]) -> GateResult:
        action = bid.get("action") or {}
        verb = action.get("verb")
        with self._lock:
            reason = self._refusal(token, bid)
            if reason is None:
                self._executed.add(bid["id"])
                effector = self._effectors[verb]
        self._log.append("effector", "machinery", {
            "bid_id": bid["id"], "verb": verb, "allowed": reason is None, "reason": reason,
        }, token.tick)
        if reason is not None:
            return GateResult(False, reason)
        try:
            result = effector(dict(action.get("args") or {}))
        except Exception as exc:  # an effector failure is logged, never hidden
            self._log.append("effector_result", "machinery", {
                "bid_id": bid["id"], "ok": False, "error": type(exc).__name__,
            }, token.tick)
            return GateResult(False, "effector_error")
        self._log.append("effector_result", "machinery", {"bid_id": bid["id"], "ok": True}, token.tick)
        return GateResult(True, None, result)


class TickAborted(Exception):
    """The watchdog ended this tick; it can no longer act or complete."""


class Integrity:
    """Tick lifecycle seen by the integrity layer: begin, issue, complete, watchdog."""

    def __init__(self, bookmark: Bookmark, watchdog_seconds: float | None = None) -> None:
        self.bookmark = bookmark
        self.log = bookmark.log
        self.gate = EffectorGate(self.log)
        self.watchdog_seconds = config.WATCHDOG_SECONDS if watchdog_seconds is None else watchdog_seconds
        self._lock = threading.RLock()
        self._tick: int | None = None
        self._timed_out = False
        self._timer: threading.Timer | None = None

    @property
    def current_tick(self) -> int | None:
        return self._tick

    def begin_tick(self, tick: int) -> None:
        with self._lock:
            if self._tick is not None:
                raise RuntimeError(f"tick {self._tick} is still running")
            self._tick = tick
            self._timed_out = False
            self.log.append("tick_begin", "machinery", {}, tick)
            # A thread, not an asyncio task: it fires even if the event loop is blocked.
            self._timer = threading.Timer(self.watchdog_seconds, self._on_timeout, args=(tick,))
            self._timer.daemon = True
            self._timer.start()

    def issue_token(self, admitted: list[dict[str, Any]]) -> TickToken:
        with self._lock:
            if self._tick is None:
                raise RuntimeError("no tick is running")
            if self._timed_out:
                raise TickAborted(f"tick {self._tick} was ended by the watchdog")
            return self.gate.issue(self._tick, admitted)

    def complete_tick(self) -> bool:
        """End of step 7. Returns False if the watchdog already ended the tick."""
        with self._lock:
            if self._tick is None:
                raise RuntimeError("no tick is running")
            tick, timed_out = self._tick, self._timed_out
            if self._timer is not None:
                self._timer.cancel()
            self._timer = None
            self._tick = None
            self.gate.revoke()
            if timed_out:
                self.log.append("integrity", "machinery", {
                    "kind": "tick_aborted",
                    "detail": "the tick finished after the watchdog had ended it; its results cannot act",
                }, tick)
                self.bookmark.save()
                return False
            self.log.append("tick_end", "machinery", {}, tick)
            self.bookmark.save()
            self.gate.enable()
            return True

    def _on_timeout(self, tick: int) -> None:
        with self._lock:
            if self._tick != tick or self._timed_out:
                return
            self._timed_out = True
            self.gate.disable("watchdog")
            self.gate.revoke()
            self.log.append("integrity", "machinery", {
                "kind": "watchdog_fired",
                "detail": "the tick did not complete in time; effectors disabled until a tick completes",
                "seconds": self.watchdog_seconds,
            }, tick)

    def close(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = None
