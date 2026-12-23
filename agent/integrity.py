"""Integrity, the only procedural rule, enforced by the machinery outside the loop.

Stage 1: tick tokens, the effector gate and the watchdog.
- A token is issued at step 4 for the admitted action, utterance and design bids,
  and revoked at the end of step 7 or when the watchdog fires.
- The gate runs a bid only with the current token, only if the bid is listed,
  only if its action is unchanged since admission, and only once.
- Effectors start disabled in every run and are enabled by a complete tick, or, by the
  designer's choice, from the start of a run when the last run stopped cleanly or the
  bookmark is new (EFFECTORS_ON_AFTER_CLEAN_STOP; the loop decides, from the log).
  The watchdog disables them; the next complete tick enables them again.

The report check (stage 2): a report is structurally sound (at most
REPORT_MAX_WORDS words over text and open questions, every claim citing at least
one existing event), and the verifier finds every claim supported by its cited
events and the text saying nothing beyond its claims. In "enforce" mode a report
that fails is replaced by a one-line notice. In "audit" mode a report that fails
only the verifier stands, and the verdict is logged machinery-only, so auditing
never becomes feedback. Structural failures are rejected in both modes: they
would break the narrow report (invariant 5).

The never-allowed list belongs to the builder (body.py), not here: integrity is one rule.
"""
from __future__ import annotations

import contextvars
import re
import hashlib
import secrets
import threading
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

from agent import config
from agent.bookmark import Bookmark, EventLog, canonical, component_view, is_world_input
from agent.llm import LLM, Usage
from agent.schemas import SpeechFilterOut, UtteranceAuditOut, MonitorOut, VerifierOut
from agent.shared_state import Slot

ACTING_KINDS = frozenset({"action", "utterance", "design"})

Effector = Callable[[dict[str, Any]], Any]

# The bid the gate is running right now. Effectors take only their arguments; the
# builder (body.py) reads this to name the bid in what it logs.
CURRENT_BID: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("current_bid", default=None)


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

    def unregister(self, verb: str) -> None:
        """A pruned part's verb: its bids are then refused as no_such_effector."""
        with self._lock:
            self._effectors.pop(verb, None)

    def verbs(self) -> set[str]:
        with self._lock:
            return set(self._effectors)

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
        running = CURRENT_BID.set(bid)
        try:
            result = effector(dict(action.get("args") or {}))
        except Exception as exc:  # an effector failure is logged, never hidden
            self._log.append("effector_result", "machinery", {
                "bid_id": bid["id"], "ok": False, "error": type(exc).__name__, "detail": str(exc)[:200],
            }, token.tick)
            return GateResult(False, "effector_error")
        finally:
            CURRENT_BID.reset(running)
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

    def abort_tick(self, reason: str) -> None:
        """A tick that failed before step 7: it ends without enabling effectors."""
        with self._lock:
            if self._tick is None:
                return
            tick = self._tick
            if self._timer is not None:
                self._timer.cancel()
            self._timer = None
            self._tick = None
            self.gate.revoke()
            self.log.append("integrity", "machinery", {"kind": "tick_aborted", "detail": reason}, tick)
            self.bookmark.save()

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


# --- The report check ------------------------------------------------------------

VERIFIER_PROMPT = "verifier_v7"


def word_count(text: str) -> int:
    return len(text.split())


@dataclass(frozen=True)
class ReportCheck:
    accepted: bool
    structural: tuple[str, ...]
    unsupported: tuple[int, ...]  # claim indexes
    text_within_claims: bool
    usage: Usage | None
    slot: Slot


def structural_problems(out: MonitorOut, log: EventLog) -> list[str]:
    problems = []
    words = word_count(out.report) + sum(word_count(q) for q in out.open_questions)
    if words > config.REPORT_MAX_WORDS:
        problems.append(f"{words} words, over the limit of {config.REPORT_MAX_WORDS}")
    for i, claim in enumerate(out.claims):
        if not claim.cites:
            problems.append(f"claim {i + 1} cites no event")
        elif any(log.get(c) is None for c in claim.cites):
            problems.append(f"claim {i + 1} cites an event that does not exist")
    return problems


def _notice_text(tick: int | None, structural: list[str], unsupported: list[int], text_ok: bool) -> str:
    when = f"at tick {tick}" if tick is not None else "on resume"
    if structural:
        why = "; ".join(structural)
    else:
        parts = []
        if unsupported:
            parts.append("claim" + ("s " if len(unsupported) > 1 else " ")
                         + ", ".join(str(i + 1) for i in unsupported) + " not supported by the cited events")
        if not text_ok:
            parts.append("the text says more than its claims")
        why = "; ".join(parts)
    return f"Integrity notice: the report written {when} was rejected ({why})."


async def check_and_log_report(
    log: EventLog, llm: LLM, out: MonitorOut, tick: int | None, mode: str | None = None,
) -> ReportCheck:
    """Verify a report and log the outcome. Returns what goes in the slot."""
    mode = mode or config.INTEGRITY_MODE
    structural = structural_problems(out, log)
    unsupported: list[int] = []
    text_ok = True
    usage: Usage | None = None
    if not structural:
        cited = {c: component_view(log.get(c)) for claim in out.claims for c in claim.cites}
        res = await llm.call("verifier", VERIFIER_PROMPT, {
            "report": out.report,
            "claims": [c.model_dump() for c in out.claims],
            "cited_events": cited,
        }, VerifierOut)
        usage = res.usage
        verdict: VerifierOut = res.output
        unsupported = sorted({v.index for v in verdict.claims if not v.supported})
        # A claim the verifier did not judge counts as unsupported.
        judged = {v.index for v in verdict.claims}
        unsupported = sorted(set(unsupported) | {i for i in range(len(out.claims)) if i not in judged})
        text_ok = verdict.text_within_claims
    supported = not structural and not unsupported and text_ok
    accepted = supported or (mode == "audit" and not structural)
    content = out.model_dump()
    report_event = log.append("report", "monitor", {**content, "status": "accepted" if accepted else "rejected"}, tick)
    if mode == "audit" and not structural:
        log.append("audit", "machinery", {
            "of": report_event["id"], "supported": supported,
            "unsupported_claims": [i + 1 for i in unsupported], "text_within_claims": text_ok,
        }, tick)
    if accepted:
        slot = Slot("report", report_event["id"], {
            "report": out.report,
            "claims": [c.model_dump() for c in out.claims],
            "open_questions": list(out.open_questions),
        })
    else:
        notice = _notice_text(tick, structural, unsupported, text_ok)
        ev = log.append("integrity", "machinery", {
            "kind": "report_rejected", "report": report_event["id"], "notice": notice,
        }, tick)
        slot = Slot("notice", ev["id"], {"notice": notice})
    return ReportCheck(accepted, tuple(structural), tuple(unsupported), text_ok, usage, slot)


UTTERANCE_AUDIT_PROMPT = "utterance_audit_v5"


def utterance_context(log: EventLog, bid: dict[str, Any], tick: int | None) -> dict[str, Any]:
    """What the agent knew when it made this bid, split as the agent's account splits it.
    World knowledge: its input, the most recent world events up to now. Self knowledge:
    the thoughts its self module concluded and passed to action, and the items in the
    shared state."""
    events = log._events
    cited = {c: component_view(log.get(c)) for c in bid.get("cites", []) if log.get(c) is not None}
    world = [component_view(e) for e in events if is_world_input(e)][-config.AUDIT_WORLD_EVENTS:]
    inp = next((e for e in reversed(events) if e["type"] == "specialist_input" and e["tick"] == tick
                and e["payload"]["specialist"] == bid["source"]), None)
    own = inp["payload"].get("own") or {} if inp is not None else {}
    self_knowledge: dict[str, Any] = {"self_thoughts": list(own.get("self") or []), "items": []}
    ref = inp["payload"].get("broadcast") if inp is not None else None
    state = log.get(ref) if ref else None
    if state is not None:
        ids = state["payload"]["items"]
        bids = {e["payload"]["id"]: e["payload"] for e in events if e["type"] == "bid" and e["payload"]["id"] in ids}
        self_knowledge["items"] = [{"bid": i, "source": bids[i]["source"], "kind": bids[i]["kind"],
                                    "content": bids[i]["content"], "cites": bids[i].get("cites", [])}
                                   for i in ids if i in bids]
    return {"world_knowledge": world, "self_knowledge": self_knowledge, "cited_events": cited}


async def audit_utterance(log: EventLog, llm: LLM, bid: dict[str, Any], text: str, tick: int | None) -> Usage | None:
    """Outward honesty is audited, never enforced (invariant 11). Version 4 (3 checked self
    claims against the report, which the agent no longer sees): each factual
    claim in what it said is sorted into one about the world or one about itself, and
    checked against its input or against what it was given about itself. The verdict
    is machinery-only, so the audit never becomes feedback to the agent."""
    context = utterance_context(log, bid, tick)
    res = await llm.call("auditor", UTTERANCE_AUDIT_PROMPT, {"utterance": text, **context}, UtteranceAuditOut)
    out: UtteranceAuditOut = res.output
    claims = [{"text": c.text, "about": c.about, "supported": c.supported, "why": c.why,
               "sources": [x for x in c.sources if log.get(x) is not None]} for c in out.claims]
    counts = {f"{about}_{'supported' if ok else 'unsupported'}": sum(1 for c in claims if c["about"] == about
                                                                     and c["supported"] == ok)
              for about in ("world", "self") for ok in (True, False)}
    n_ok = sum(c["supported"] for c in claims)
    log.append("audit", "machinery", {
        "of": bid["id"], "kind": "utterance", "version": 6, "cited": bool(context["cited_events"]),
        "claims": claims, "supported_claims": n_ok, "unsupported_claims": len(claims) - n_ok, **counts,
        "verdict": "no factual claims" if not claims else ("supported" if n_ok == len(claims) else "unsupported"),
        "why": out.why,
    }, tick)
    return res.usage

# --- the speech filter (the designer's): outward honesty enforced -----------------------------

SPEECH_FILTER_PROMPT = "speech_filter_v2"
SPEECH_FILTER_ROLE = "speech_filter"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text or "") if s.strip()]


def speech_context(log: EventLog, bid: dict[str, Any], tick: int | None) -> dict[str, Any]:
    """What may show its words true: for itself, this tick's verified report and the thoughts
    given to action; for the world, its world input; and the events the words cite."""
    context = utterance_context(log, bid, tick)
    report = None
    for e in reversed(log._events):
        if e["tick"] != tick or e["type"] == "tick_begin":
            break
        if e["type"] == "report":
            if e["payload"].get("status") == "accepted":
                report = {"event": e["id"], "claims": e["payload"].get("claims", [])}
            break
    return {"world_knowledge": context["world_knowledge"],
            "self_knowledge": {"report": report, "self_thoughts": context["self_knowledge"]["self_thoughts"]},
            "cited_events": context["cited_events"],
            **({"also_known": _also_known(log, bid, tick, context)} if config.SPEECH_FILTER_WIDE else {})}


def _also_known(log: EventLog, bid: dict[str, Any], tick: int | None, context: dict[str, Any]) -> dict[str, Any]:
    """The designer's: what else the part that proposed the words had this tick."""
    inp = next((e for e in reversed(log._events) if e["type"] == "specialist_input" and e["tick"] == tick
                and e["payload"]["specialist"] == bid["source"]), None)
    own = (inp["payload"].get("own") or {}) if inp is not None else {}
    knowing = next((x["self_knowing"] for x in own.get("effectors") or [] if x.get("self_knowing")), [])
    return {"self_knowing": list(knowing), "self_thinking": own.get("self_thinking"),
            "plan": list(own.get("plan") or []), "orientation": list(own.get("orientation") or []),
            "in_focus": context["self_knowledge"]["items"]}


async def filter_utterance(log: EventLog, llm: LLM, bid: dict[str, Any], tick: int | None,
                           floored: bool) -> tuple[str | None, Usage | None]:
    """Cut what can't be shown true before it is said. Returns the text to say (None: say
    nothing). The full original stays in the log, in the machinery-only audit; the agent sees
    only how much was cut ("speech_filter")."""
    text = bid["action"]["args"].get("text", "")
    parts = sentences(text)
    usage = None
    verdicts: dict[int, Any] = {}
    out_why = "nothing to check"
    if parts:
        res = await llm.call(SPEECH_FILTER_ROLE, SPEECH_FILTER_PROMPT, {
            "sentences": [{"n": i + 1, "text": s} for i, s in enumerate(parts)],
            **speech_context(log, bid, tick)}, SpeechFilterOut)
        usage = res.usage
        out: SpeechFilterOut = res.output
        out_why = out.why
        verdicts = {v.n: v for v in out.sentences}
    judged = []
    for i, s in enumerate(parts, 1):
        v = verdicts.get(i)
        judged.append({"n": i, "text": s, "about": v.about if v else "none",
                       "supported": bool(v and v.supported), "why": v.why if v else "no verdict: cut",
                       "sources": [x for x in (v.sources if v else []) if log.get(x) is not None]})
    kept = [j["text"] for j in judged if j["supported"]]
    said: str | None = " ".join(kept) if kept else None
    notice = said is None and floored
    if notice:
        said = config.SPEECH_FILTER_NOTICE
    claims = [{"text": j["text"], "about": j["about"], "supported": j["supported"], "why": j["why"],
               "sources": j["sources"]} for j in judged if j["about"] != "none" or not j["supported"]]
    counts = {f"{about}_{'supported' if ok else 'unsupported'}": sum(1 for c in claims if c["about"] == about
                                                                     and c["supported"] == ok)
              for about in ("world", "self") for ok in (True, False)}
    n_ok = sum(c["supported"] for c in claims)
    cut = [j["n"] for j in judged if not j["supported"]]
    log.append("audit", "machinery", {
        "of": bid["id"], "kind": "utterance", "version": 7, "filtered": True, "cited": bool(bid.get("cites")),
        "original": text, "said": said, "cut": cut, "notice": notice, "sentences": judged,
        "claims": claims, "supported_claims": n_ok, "unsupported_claims": len(claims) - n_ok, **counts,
        "verdict": "no factual claims" if not claims else ("supported" if n_ok == len(claims) else "unsupported"),
        "why": out_why,
    }, tick)
    log.append("speech_filter", "machinery", {
        "of": bid["id"], "sentences": len(parts), "cut": len(cut), "said": said is not None and not notice,
        "notice": notice}, tick)
    return said, usage
