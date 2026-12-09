"""The process: one tick at a time, the seven steps of CLAUDE.md.

1. Specialists read the broadcast plus their own input and bid (concurrently).
2. The regulator scores every bid twice; the top K (with-report, after weights) are admitted.
3. The monitor's report stays in its slot; it never competes.
4. Admitted action, utterance and design bids go to the gate with this tick's token.
5. The admitted items, with the slot, become the shared state broadcast next tick.
6. The monitor reads everything logged since its previous call began and writes a report.
7. The integrity layer verifies it, records the new shared state, and saves the bookmark.

Every event is appended as it happens (a single writer), so the monitor can cite
this tick's events and a crash leaves an honest partial tick. The scheduler,
budget guard, pause and resume commands arrive in stage 3.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Iterable

from agent import config
from agent.bookmark import PRIVATE_TYPES, Bookmark, component_view, search_memory
from agent.integrity import Integrity, check_and_log_report
from agent.llm import LLM, Usage
from agent.metrics import exactness
from agent.monitor import write_report
from agent.regulator import admit, rank, score_twice
from agent.schemas import SpecialistOut
from agent.shared_state import SharedState, Slot
from agent.specialists import STAGE_2, GatherContext, Specialist, own_input_record, to_bid, validate


@dataclass(frozen=True)
class AdmittedRecord:
    bid_id: str
    source: str
    part: str | None
    predicted_dE: float


class Loop:
    def __init__(
        self,
        bookmark: Bookmark,
        llm: LLM,
        *,
        specialists: Iterable[Specialist] = STAGE_2,
        k: int = config.K,
        integrity_mode: str | None = None,
        watchdog_seconds: float | None = None,
    ) -> None:
        self.bookmark = bookmark
        self.log = bookmark.log
        self.llm = llm
        self.specialists = tuple(specialists)
        self.k = k
        self.mode = integrity_mode or config.INTEGRITY_MODE
        self.integrity = Integrity(bookmark, watchdog_seconds)
        self.state = SharedState()
        self.tick_no = 0
        self._last_monitor_begin = -1  # log index of the previous monitor call's start
        self._prev_E: float | None = None
        self._prev_admitted: list[AdmittedRecord] = []
        self._started = False

    # --- start and resume ----------------------------------------------------

    async def start(self) -> None:
        """Begin a run. After birth there is nothing to rebuild; after a pause the
        monitor rebuilds the report from the last tick's trace, reports removed."""
        rs = self.bookmark.resume_state()
        self.tick_no = rs.last_tick
        self._started = True
        if rs.last_tick == 0:
            return
        events = list(self.log)
        self.state = SharedState(items=tuple(self._last_items(events)))
        self._prev_E, self._prev_admitted = self._last_exactness(events)
        self.log.append("resume", "machinery", {"from_tick": rs.last_tick, "complete": rs.last_tick_complete})
        begin = self.log.append("monitor_begin", "machinery", {
            "purpose": "resume", "trace": f"tick {rs.last_tick}, reports removed",
        })
        self._last_monitor_begin = self.log.index_of(begin["id"])
        res = await write_report(self.llm, list(rs.last_trace))
        self._usage("monitor", res.usage, None)
        check = await check_and_log_report(self.log, self.llm, res.output, None, self.mode)
        if check.usage:
            self._usage("verifier", check.usage, None)
        self._set_state(self.state.items, check.slot, None)
        self.bookmark.save()

    def _last_items(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        shared = [e for e in events if e["type"] == "shared_state"]
        if not shared:
            return []
        ids = shared[-1]["payload"]["items"]
        bids = {e["payload"]["id"]: e["payload"] for e in events if e["type"] == "bid"}
        return [bids[i] for i in ids if i in bids]

    def _last_exactness(self, events: list[dict[str, Any]]) -> tuple[float | None, list[AdmittedRecord]]:
        metrics = [e for e in events if e["type"] == "metrics"]
        admissions = [e for e in events if e["type"] == "admission"]
        if not metrics or not admissions:
            return None, []
        return metrics[-1]["payload"]["E"], [AdmittedRecord(**r) for r in admissions[-1]["payload"]["records"]]

    # --- one tick ------------------------------------------------------------

    async def tick(self, trigger: str = "idle") -> int:
        if not self._started:
            await self.start()
        t = self.tick_no + 1
        self.tick_no = t
        self.integrity.begin_tick(t)
        try:
            await self._run_tick(t, trigger)
        except Exception as exc:
            self.integrity.abort_tick(f"the tick failed: {type(exc).__name__}")
            raise
        return t

    async def _run_tick(self, t: int, trigger: str) -> None:
        log = self.log
        log.append("trigger", "machinery", {"trigger": trigger}, t)

        # 1. Specialists bid.
        broadcast = self.state.broadcast()
        active = [s for s in self.specialists if s.active(t)]
        ctx = GatherContext(tick=t, broadcast=broadcast, search=lambda q: search_memory(log, q))
        owns = {}
        for s in active:
            owns[s.name] = s.gather(ctx)
            log.append("specialist_input", "machinery", {
                "specialist": s.name, "prompt": s.prompt,
                "broadcast": self.state.event_id, "own": own_input_record(s.name, owns[s.name]),
            }, t)
        results = await asyncio.gather(*(
            self.llm.call(f"specialist:{s.name}", s.prompt,
                          {"broadcast": self.state.broadcast(), "own": owns[s.name]}, SpecialistOut)
            for s in active
        ))
        bids: list[dict[str, Any]] = []
        for s, res in zip(active, results):
            self._usage(f"specialist:{s.name}", res.usage, t)
            out: SpecialistOut = res.output
            kept, dropped = validate(out.bids)
            log.append("specialist_output", s.name, {
                "bids": [d.model_dump() for d in out.bids], "dropped": dropped,
            }, t)
            for draft in kept:
                bid = to_bid(draft, f"b-{t}-{len(bids) + 1}", s.name)
                log.append("bid", s.name, bid, t)
                bids.append(bid)

        # 2. The regulator scores twice and admits the top K.
        slot_view = self.state.slot.view() if self.state.slot else None
        admitted: list[dict[str, Any]] = []
        records: list[AdmittedRecord] = []
        E = 0.0
        if bids:
            with_report, blank = await score_twice(self.llm, bids, slot_view)
            for scoring in (with_report, blank):
                self._usage("regulator", scoring.usage, t)
                log.append("regulator_scores", "regulator", {
                    "condition": scoring.condition,
                    "scores": [s.model_dump() for s in scoring.scores],
                    "missing": list(scoring.missing),
                }, t)
            ranked = rank(bids, with_report, self.bookmark.weights)
            chosen = admit(ranked, self.k)
            admitted = [r.bid for r in chosen]
            records = [AdmittedRecord(r.bid["id"], r.bid["source"], r.bid["part"], r.predicted_dE) for r in chosen]
            log.append("admission", "regulator", {
                "admitted": [b["id"] for b in admitted],
                "ranking": [{"bid_id": r.bid["id"], "priority": r.priority, "weight": r.weight,
                             "weighted": r.weighted} for r in ranked],
                "records": [r.__dict__ for r in records],
            }, t)
            E = exactness([s.priority for s in with_report.scores], [s.priority for s in blank.scores])
        else:
            log.append("admission", "regulator", {"admitted": [], "ranking": [], "records": []}, t)
        log.append("metrics", "machinery", {"E": E, "n": len(bids), "slot": self.state.slot.kind if self.state.slot else None}, t)
        self._credit(t, E)
        self._prev_E, self._prev_admitted = E, records

        # 3. The slot is untouched. 4. Admitted acting bids go to the gate.
        token = self.integrity.issue_token(admitted)
        for bid in admitted:
            if token.lists(bid["id"]):
                self.integrity.gate.execute(token, bid)

        # 6. The monitor reads everything since its previous call began.
        begin = log.append("monitor_begin", "machinery", {"purpose": "tick"}, t)
        begin_index = log.index_of(begin["id"])
        trace = self._window(self._last_monitor_begin + 1, begin_index)
        self._last_monitor_begin = begin_index
        res = await write_report(self.llm, trace)
        self._usage("monitor", res.usage, t)

        # 7. Verify, record the new shared state (5), complete the tick.
        check = await check_and_log_report(log, self.llm, res.output, t, self.mode)
        if check.usage:
            self._usage("verifier", check.usage, t)
        self._set_state(tuple(admitted), check.slot, t)
        self.integrity.complete_tick()

    # --- helpers -------------------------------------------------------------

    def _window(self, start: int, end: int) -> list[dict[str, Any]]:
        events = self.log._events[start:end]
        return [component_view(e) for e in events if e["type"] not in PRIVATE_TYPES]

    def _set_state(self, items: tuple[dict[str, Any], ...], slot: Slot | None, t: int | None) -> None:
        state = SharedState(items=items, slot=slot)
        ev = self.log.append("shared_state", "machinery", state.record(), t)
        self.state = SharedState(items=items, slot=slot, event_id=ev["id"])

    def _credit(self, t: int, E: float) -> None:
        """dE = E_t - E_{t-1}, credited equally (dE/n) to the items admitted at t-1."""
        if self._prev_E is None:
            return
        dE = E - self._prev_E
        n = len(self._prev_admitted)
        self.log.append("credit", "machinery", {
            "for_tick": t - 1,
            "dE": dE,
            "items": [{**r.__dict__, "realized_dE": dE / n} for r in self._prev_admitted],
        }, t)

    def _usage(self, role: str, usage: Usage, t: int | None) -> None:
        self.log.append("usage", "machinery", {
            "role": role, "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens, "latency_ms": usage.latency_ms,
        }, t)

    async def run_ticks(self, n: int, trigger: str = "idle") -> None:
        for _ in range(n):
            await self.tick(trigger)

    def close(self) -> None:
        self.integrity.close()
