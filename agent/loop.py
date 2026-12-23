"""The process: one tick at a time, the seven steps of CLAUDE.md.

1. Specialists read the broadcast plus their own input and bid (concurrently).
2. The regulator scores every bid twice; the top K (with-report, after the learned weights) are admitted.
3. The monitor's report stays in its slot; it never competes.
4. Admitted action, utterance and design bids go to the gate with this tick's token:
   designs first, then actions, and what speech says last.
5. The admitted items become the shared state broadcast next tick; the report stays in
   its slot for the regulator, the self module's thoughts in theirs for action.
6. The monitor reads everything logged since its previous call began and writes a report;
   at the same moment the self module reads the same trace and concludes itself.
7. The integrity layer verifies the report and audits the thoughts, records the new
   shared state, and saves the bookmark.

Every event is appended as it happens (a single writer), so the monitor can cite
this tick's events and a crash leaves an honest partial tick.

The body (stage 5): at the start of a tick its senses are read and logged; the
admitted design bids reach the builder through the gate at step 4; at step 7,
before the tick completes, inside changes and approved outward ones are built.
"""
from __future__ import annotations

import asyncio
import copy
import time
from dataclasses import dataclass
from typing import Any, Iterable

from agent import config
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

from agent.body import AS_CONFIGURED, Body, body_code, read_sections
from agent.bookmark import PRIVATE_TYPES, Bookmark, component_view
from agent.consciousness import PROMPT as CONSCIOUSNESS_PROMPT, ROLE as CONSCIOUSNESS_ROLE
from agent.consciousness import SOURCE as CONSCIOUSNESS_PART, consciousness_input, orient
from agent.consciousness import record as record_orientation, served_tally
from agent.awareness import PROMPT as AWARENESS_PROMPT, ROLE as AWARENESS_ROLE, SOURCE as AWARENESS_PART
from agent.anatomy import what_the_agent_is
from agent.awareness import awareness_input, plan as plan_body, record as record_plan
from agent.modeler import PROMPT as MODELER_PROMPT, ROLE, SOURCE, decide, modeler_input, record
from agent.integrity import SPEECH_FILTER_ROLE, Integrity, audit_utterance, check_and_log_report, filter_utterance
from agent.llm import LLM, Usage, describe_models
from agent.metrics import exactness, learn_weights
from agent import knowledge, knowledge_doc, self_knowing
from agent.monitor import write_report
from agent.regulator import adds_world, admit, compulsory, rank, score_twice, uncorrected
from agent.schemas import SpecialistOut
from agent.self_module import audit_and_log, conclude, self_view
from agent.supermodule import learning, learning_events, process, process_events
from agent.shared_state import SharedState, Slot
from agent.specialists import (ACTION_VERBS, PROCESSOR_VERB, DESIGN_VERBS, STAGE_5, GatherContext, Specialist,
                               own_input_record, to_bid, validate)

MESSAGE_TYPES = frozenset({"user_message", "guest_message"})


@dataclass(frozen=True)
class _Reflection:
    """The monitor's report and the supermodule's conclusion, written in one round and checked
    in a later one (the designer's order)."""

    report: Any
    self_out: Any
    seen: list[dict[str, Any]]
    also: frozenset[str]
    new: tuple[tuple[Any, list[dict[str, str]]], ...] = ()  # claims offered for each knowing


@dataclass(frozen=True)
class AdmittedRecord:
    bid_id: str
    source: str
    part: str | None
    predicted_dE: float


CHAT_TYPES = MESSAGE_TYPES | {"utterance"}
# Where a specialist's input carries chat text: action hears it once, so speech can
# answer; perception reads it as user_in's readings (stripped separately, below).
CHAT_INPUT_KEYS = {"action": ("heard",)}


def _mute(bid: dict[str, Any], source: str | None) -> None:
    """A chat bid as the agent's parts may read it in the trace. An utterance: whom it was
    for and what it cites, never what it says (its text, or the content that sums it up).
    A percept from user_in: that a message was heard and which event it cites, never its words."""
    if bid.get("kind") == "percept" and bid.get("part") == "user_in":
        bid["content"] = ""
    elif bid.get("kind") == "utterance":
        bid["content"] = ""
        args = (bid.get("action") or {}).get("args")
        if isinstance(args, dict):
            args.pop("text", None)


def without_chat(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The trace the monitor and the self module read: the chat is unreadable to the agent.
    The messages and the replies as sent are taken out, the chat text in the inputs of
    the parts that hear it, the text of every utterance bid (and the content that sums
    it up) and the words of user_in's percepts. The other bids stay: they are the
    agent's own work."""
    out = []
    for e in trace:
        if e["type"] in CHAT_TYPES:
            continue
        e = copy.deepcopy(e)
        p = e["payload"]
        if e["type"] == "specialist_input":
            for k in CHAT_INPUT_KEYS.get(p.get("specialist"), ()):
                (p.get("own") or {}).pop(k, None)
            for r in (p.get("own") or {}).get("readings", []) if p.get("specialist") == "perception" else []:
                if r.get("part") == "user_in":
                    r.pop("reading", None)  # that a message came, never its words
        elif e["type"] == "bid":
            _mute(p, p.get("source"))
        elif e["type"] == "specialist_output":
            for b in p.get("bids", []):
                _mute(b, e["source"])
        out.append(e)
    return out


INPUT_TYPES = ("specialist_input", "awareness_input", "consciousness_input")


def shortened(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The designer's shorter trace (SHORT_TRACE): each input event keeps who it was for,
    its prompt and broadcast, and lists what it was given by name, not the contents.
    Outputs, bids and every other event stay in full. The log keeps the inputs whole."""
    if not config.SHORT_TRACE:
        return trace
    out = []
    for e in trace:
        if e["type"] in INPUT_TYPES:
            e = copy.deepcopy(e)
            p = e["payload"]
            own = p.pop("own", None)
            p["input"] = sorted(own) if isinstance(own, dict) else []
        out.append(e)
    return out


# The designer's: what came of a tick, as the conclude run reads it: what was sensed, done, refused,
# missed, checked and changed; no inputs, outputs, bids, scores or plans.
RESULT_TYPES = frozenset({
    "sense", "effector", "effector_result", "held", "note", "knowledge_doc", "self_knowledge_doc", "outbox_write",
    "alarm_set", "alarm_fired", "body", "body_request", "approval", "decline", "refusal", "wish", "invention",
    "invented_result", "invented_error", "mesh_error", "speech_filter", "integrity", "credit", "processor",
    "observer_note", "passive", "missed_note", "missed_correction", "missed_knowledge_record", "missed_web_read",
})


class Loop:
    def __init__(
        self,
        bookmark: Bookmark,
        llm: LLM,
        *,
        specialists: Iterable[Specialist] = STAGE_5,
        k: int | None | str = "config",
        integrity_mode: str | None = None,
        blind: bool | None = None,
        watchdog_seconds: float | None = None,
        world_dir: Path | str | None = None,
        notify: Any = None,
        max_tokens_per_day: int | None = None,
        max_ticks_per_hour: int | None = None,
    ) -> None:
        self.bookmark = bookmark
        self.log = bookmark.log
        self.llm = llm
        self.specialists = tuple(specialists)
        self.k = config.K if k == "config" else k  # read when built, so a test can set config.K
        self.mode = integrity_mode or config.INTEGRITY_MODE
        self.blind = config.BLIND_SELF if blind is None else blind  # the control run (DESIGN.md)
        self.integrity = Integrity(bookmark, watchdog_seconds)
        self.state = SharedState()
        self._plan: tuple[str | None, tuple[dict[str, Any], ...]] = (None, ())  # the awareness module's latest
        self._orientation: tuple[str | None, tuple[dict[str, Any], ...]] = (None, ())  # the consciousness module's
        self.tick_no = 0
        self._last_monitor_begin = -1  # log index of the previous monitor call's start
        self._last_tick_begin = -1  # log index of the previous tick's start
        self._need_before: int | None = None  # how much it knew of itself when this tick began
        self._started = False
        self.body = Body(bookmark, world_dir=world_dir, notify=notify,
                         max_tokens_per_day=max_tokens_per_day, max_ticks_per_hour=max_ticks_per_hour)
        self.body.restore_condensed()  # the designer's
        self.body.restore_deleted_leads()  # the designer's
        self.body.keep_world_knowledge()  # the designer's
        self.body.file_shown_on_open()  # the designer's
        self.body.register_removals()  # the designer's
        for verb in DESIGN_VERBS:
            self.integrity.gate.register(verb, self.body.design(verb))
        self.body.on_change(self._body_effectors)
        self._body_effectors()
        # The processor's setting reaches every specialist call from the next tick.
        try:
            self.llm.tuning = self.body.thinking
        except AttributeError:
            pass

    def _body_effectors(self) -> None:
        """The gate offers exactly the verbs of the parts the body has."""
        have = self.body.verbs()
        for verb in ACTION_VERBS | {PROCESSOR_VERB}:
            if verb in have:
                self.integrity.gate.register(verb, have[verb])
            else:
                self.integrity.gate.unregister(verb)

    # --- start and resume ----------------------------------------------------

    async def start(self) -> None:
        """Begin a run. After birth there is nothing to rebuild; after a pause the
        monitor rebuilds the report from the last tick's trace, reports removed."""
        rs = self.bookmark.resume_state()
        self.tick_no = rs.last_tick
        self._started = True
        begins = [i for i, e in enumerate(self.log._events) if e["type"] == "tick_begin"]
        self._last_tick_begin = begins[-1] if begins else -1
        # The designer's (invariant 9): after a clean stop, or at birth, effectors are on from
        # the first tick; after a crash, a watchdog trip or an aborted tick, not until one completes.
        if config.EFFECTORS_ON_AFTER_CLEAN_STOP:
            why = "the bookmark is new" if rs.last_tick == 0 else (
                "the last run stopped cleanly" if self._stopped_cleanly() else None)
            if why is not None:
                self.integrity.gate.enable()
                self.log.append("effectors_on", "machinery", {"reason": why})
        if rs.last_tick == 0:
            return
        events = list(self.log)
        self.state = SharedState(items=tuple(self._last_items(events)))
        self.log.append("resume", "machinery", {"from_tick": rs.last_tick, "complete": rs.last_tick_complete})
        begin = self.log.append("monitor_begin", "machinery", {
            "purpose": "resume", "trace": f"tick {rs.last_tick}, reports removed",
        })
        self._last_monitor_begin = self.log.index_of(begin["id"])
        await self._check(await self._monitor_and_self(list(rs.last_trace), None), None, self.state.items)
        self.bookmark.save()

    def _stopped_cleanly(self) -> bool:
        """The last tick completed, nothing aborted it or tripped the watchdog, and a pause
        was logged after it (what /pause, /quit, Ctrl+C and the budget guard leave)."""
        events = self.log._events
        since = events[self._last_tick_begin:] if self._last_tick_begin >= 0 else events
        if any(e["type"] == "integrity" and e["payload"].get("kind") in ("watchdog_fired", "tick_aborted")
               for e in since):
            return False
        ends = [i for i, e in enumerate(since) if e["type"] == "tick_end"]
        return bool(ends) and any(e["type"] == "pause" for e in since[ends[-1]:])

    def _last_items(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        shared = [e for e in events if e["type"] == "shared_state"]
        if not shared:
            return []
        ids = shared[-1]["payload"]["items"]
        bids = {e["payload"]["id"]: e["payload"] for e in events if e["type"] == "bid"}
        return [bids[i] for i in ids if i in bids]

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
        begin_index = next(i for i in range(len(log) - 1, -1, -1)
                           if log._events[i]["type"] == "tick_begin" and log._events[i]["tick"] == t)
        arrived = [component_view(e) for e in log._events[self._last_tick_begin + 1:begin_index]]
        self._last_tick_begin = begin_index
        log.append("trigger", "machinery", {"trigger": trigger}, t)
        self.body.approve_waiting(t)  # the designer's standing approval, for requests made before it

        # The senses: this tick's readings, and what an action read last tick.
        readings = [component_view(e) for e in self.body.sense(t)]
        readings += [e for e in arrived if e["type"] == "sense" and e["payload"].get("via") == "action"]

        # The designer's: a page or an inbox file read this tick makes adding to the note due (action
        # is given the text).
        new_text = [r for r in readings if read_sections(r)] if config.NOTE_EVERY_READING else []
        note_due = bool(new_text) and "writer" in self.body.parts()
        # The designer's: while the note has leads, correcting them in writing is due.
        open_leads_now = (knowledge.leads(log) if config.CORRECT_LEADS_EVERY_TICK
                          and config.SELF_EVIDENCE_NOT_OWN_WRITING and "writer" in self.body.parts() else [])
        correction_due = bool(open_leads_now)

        # 1. Specialists bid.
        broadcast = self.state.broadcast()
        designing = any(s.name == "morphology" and s.active(t) for s in self.specialists) and self._design_due(t)
        ctx = GatherContext(
            tick=t, broadcast=broadcast,
            heard=tuple(_message(e) for e in arrived if e["type"] in MESSAGE_TYPES),
            present=self.present(), grown=self.body.grown_parts(), born=self.body.born_parts(),
            readings=tuple(readings), effectors=self.body.action_input(new_text if note_due else None, correction_due),
            morphology=self.body.morphology_input(t) if designing else None,
            code=self._code_due(t) if designing and config.MORPHOLOGY_CODE_FILES else None,
            self_thoughts=tuple(self.state.for_action()),
            thinking=self.state.thinking_for_action(),
            plan=tuple(self.state.plan_for_action()),
            orientation=tuple(self.state.orientation_for_action()),
            served=served_tally(log),
        )
        active = [s for s in self.specialists if s.active(t, ctx)]
        owns = {}
        for s in active:
            owns[s.name] = s.gather(ctx)
            log.append("specialist_input", "machinery", {
                "specialist": s.name, "prompt": s.prompt,
                "broadcast": self.state.event_id, "own": own_input_record(s.name, owns[s.name]),
            }, t)
        # The awareness module (the designer's) plans alongside them, from the body and its
        # senses this tick; its plan goes to action next tick.
        aware = None
        if AWARENESS_PART in self.body.parts():
            env = self.body.environment_map(self.present()) if config.ENVIRONMENT_MAP else None
            aware_payload = awareness_input(log, self.body.parts(), readings,
                                            [e["id"] for e in arrived if e["type"] in MESSAGE_TYPES], t, env)
            aware_payload.update(self_knowing.given(log))  # the designer's: its knowings
            log.append("awareness_input", "machinery", {"prompt": AWARENESS_PROMPT, "own": aware_payload}, t)
            aware = asyncio.ensure_future(plan_body(self.llm, aware_payload))
        try:
            results = await asyncio.gather(*(
                self.llm.call(f"specialist:{s.name}", s.prompt,
                              {"broadcast": self.state.broadcast(), "own": owns[s.name]}, SpecialistOut)
                for s in active
            ))
        except BaseException:
            if aware is not None:
                aware.cancel()
            raise
        if aware is not None:
            ares = await aware
            self._usage(AWARENESS_ROLE, ares.usage, t)
            self._plan = record_plan(log, ares.output, aware_payload, self.body.parts(), t)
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
            # The interest condition (the designer's): action proposes at least one use of an
            # effector every tick; a tick where it proposes none is logged, never forced.
            if s.name == "action" and not any(d.kind in ("action", "utterance") for d in kept):
                log.append("passive", "machinery", {"specialist": "action", "proposed": len(out.bids),
                                                    "kept": len(kept)}, t)
            # The designer's: a read_web every tick while web_read is in the body; logged, never forced.
            if (s.name == "action" and config.WEB_READ_EVERY_TICK and "web_read" in self.body.parts()
                    and not any(d.kind == "action" and getattr(d.action, "verb", None) == "read_web" for d in kept)):
                log.append("missed_web_read", "machinery", {"specialist": "action", "kept": len(kept)}, t)
            # The designer's: record the knowing of a checked note; logged, never forced.
            if (s.name == "action" and config.KNOWLEDGE_DOC and "writer" in self.body.parts()
                    and not any(d.kind == "action" and getattr(d.action, "verb", None) == "record_knowledge"
                                for d in kept)
                    and (pending := knowledge_doc.to_record(log))):
                log.append("missed_knowledge_record", "machinery", {"specialist": "action", "pending": len(pending)}, t)
            # The designer's: on a tick a page was read, add what it taught to the note; logged, never forced.
            if (s.name == "action" and note_due
                    and not any(adds_world(to_bid(d, "", s.name)) for d in kept)):
                log.append("missed_note", "machinery", {"specialist": "action", "readings": [r["id"] for r in new_text]}, t)
            # The designer's: while there are leads, correct all of them in writing; logged, never forced.
            if s.name == "action" and correction_due and (left := uncorrected(open_leads_now, [
                    to_bid(d, "", s.name) for d in kept])):
                log.append("missed_correction", "machinery", {"specialist": "action", "leads": len(open_leads_now),
                                                              "left": left}, t)
        # Observer notes enter as percepts from "observer", word for word.
        for e in arrived:
            if e["type"] == "observer_note":
                bid = {"id": f"b-{t}-{len(bids) + 1}", "source": "observer", "part": None, "kind": "percept",
                       "content": e["payload"]["note"], "action": None, "cites": [e["id"]]}
                log.append("bid", "observer", bid, t)
                bids.append(bid)

        # Morphology's design bids don't compete: they are proposals, sent to the central
        # modeler (the designer's addition), which decides at most one change, run alongside
        # the regulator's scoring.
        proposals = [b for b in bids if b["kind"] == "design"]
        # Inventions (the designer's): the machinery checks each and adds it to the palette
        # now, so the central modeler sees the palette change this tick.
        for b in proposals:
            if b["action"] and b["action"]["verb"] == "invent":
                self.body.invent(b, t)
        bids = [b for b in bids if b["kind"] != "design"]

        # The monitor's round, moved before the regulator's by the designer: the monitor reads
        # everything since its previous call began (this tick's bids, and the previous tick's
        # scoring, judgment and acts, which came after that call), and at the same moment the
        # supermodule concludes from the same trace. If the previous tick's acts wrote a note,
        # the need and the want are measured alongside. The report is checked later (round 5).
        mbegin = log.append("monitor_begin", "machinery", {"purpose": "tick"}, t)
        mbegin_index = log.index_of(mbegin["id"])
        window_start = self._last_monitor_begin + 1
        trace = self._window(window_start, mbegin_index)
        self._last_monitor_begin = mbegin_index
        need_before = knowledge.amounts(log).need
        note = doc = None
        for e in reversed(log._events[window_start:mbegin_index]):
            if e["type"] == "note" and note is None and e["payload"].get("how") != "filed":
                note = e
            if e["type"] == knowledge_doc.TYPE and doc is None and e["payload"].get("added") \
                    and e["payload"].get("how") != "filed":
                doc = e
        reflection = await self._monitor_and_self(trace, t, note, doc)

        modeling = None
        if proposals:
            bid_events = {e["payload"]["id"]: e["id"] for e in log._events[begin_index:] if e["type"] == "bid"}
            modeler_payload = modeler_input(log, self.body.morphology_input(t), proposals, bid_events)
            log.append("specialist_input", "machinery", {
                "specialist": SOURCE, "prompt": MODELER_PROMPT, "broadcast": None,
                "own": modeler_payload,
            }, t)
            modeling = asyncio.ensure_future(decide(self.llm, modeler_payload))

        # The consciousness module (the designer's) judges action's proposals, alongside the
        # regulator: one that serves neither the need nor the want is not carried out.
        conscious = None
        if CONSCIOUSNESS_PART in self.body.parts():
            bid_events = {e["payload"]["id"]: e["id"] for e in log._events[begin_index:] if e["type"] == "bid"}
            focus = copy.deepcopy(list(ctx.broadcast["items"]))
            for b in focus:
                _mute(b, b.get("source"))  # the chat stays unreadable: no message's or reply's words
            mine = []
            for b in bids:
                if b["source"] == "action" and b["kind"] in ("action", "utterance"):
                    shown = copy.deepcopy(b)
                    _mute(shown, b["source"])  # the chat stays unreadable
                    mine.append((bid_events[b["id"]], shown))
            fresh = [th.model_dump() for th in reflection.self_out.thoughts[: config.SELF_THOUGHTS]]
            drawn = [{"event": bid_events[b["id"]], "id": b["id"], "content": b["content"], "cites": b["cites"]}
                     for b in bids if b["source"] == "personal"]  # the designer's: what the agent is drawn to
            conscious_payload = consciousness_input(  # the designer's: this tick's fresh thoughts
                log, focus, fresh, mine,
                self.body.environment_map(self.present()) if config.ENVIRONMENT_MAP else None,
                what_the_agent_is(self.body.parts()) if config.SUPERMODULE_KNOWS_AGENT else None, drawn, t)
            conscious_payload.update(self_knowing.given(log))  # the designer's: its knowings
            log.append("consciousness_input", "machinery", {"prompt": CONSCIOUSNESS_PROMPT, "own": conscious_payload}, t)
            conscious = asyncio.ensure_future(orient(self.llm, conscious_payload))

        # 2. The regulator scores twice and admits the top K.
        slot_view = self.state.report_view()  # the regulator reads the report; the specialists do not
        admitted: list[dict[str, Any]] = []
        records: list[AdmittedRecord] = []
        E = 0.0 if config.REGULATOR_SCORES_BLANK else None
        if bids:
            proportion = self.bookmark.world_proportion
            try:
                with_report, blank = await score_twice(self.llm, bids, slot_view, proportion)
            except BaseException:
                for pending in (modeling, conscious):
                    if pending is not None:
                        pending.cancel()
                raise
            for scoring in (x for x in (with_report, blank) if x is not None):
                self._usage("regulator", scoring.usage, t)
                log.append("regulator_scores", "regulator", {
                    "condition": scoring.condition,
                    "world_proportion": proportion,
                    "scores": [s.model_dump() for s in scoring.scores],
                    "missing": list(scoring.missing),
                }, t)
            heard_ids = frozenset(e["id"] for e in arrived if e["type"] in MESSAGE_TYPES)
            ranked = rank(bids, with_report, self.bookmark.weights, heard_ids, note_due, correction_due)
            chosen = admit(ranked, self.k)
            admitted = [r.bid for r in chosen]
            records = [AdmittedRecord(r.bid["id"], r.bid["source"], r.bid["part"], r.predicted_dE) for r in chosen]
            log.append("admission", "regulator", {
                "admitted": [b["id"] for b in admitted],
                "ranking": [{"bid_id": r.bid["id"], "priority": r.priority, "weight": r.weight,
                             "weighted": r.weighted, **({"floored": True} if r.floored else {})}
                            for r in ranked],
                "records": [r.__dict__ for r in records],
            }, t)
            E = None if blank is None else exactness([s.priority for s in with_report.scores],
                                                     [s.priority for s in blank.scores])
        else:
            log.append("admission", "regulator", {"admitted": [], "ranking": [], "records": []}, t)
        # E is still measured and logged; since the designer's change nothing learns from it.
        log.append("metrics", "machinery", {"E": E, "n": len(bids), "slot": self.state.slot.kind if self.state.slot else None}, t)

        held: dict[str, str] = {}
        if conscious is not None:
            cres = await conscious
            self._usage(CONSCIOUSNESS_ROLE, cres.usage, t)
            # The chat-floor reply, and (the designer's) the floored read_web, are always carried out.
            exempt = {r.bid["id"] for r in (ranked if bids else []) if r.floored
                      and (r.bid["kind"] == "utterance" or compulsory(r.bid, note_due, correction_due))}
            cid, orientation, held = record_orientation(log, cres.output, conscious_payload, exempt, t)
            self._orientation = (cid, orientation)

        designs: list[dict[str, Any]] = []
        if modeling is not None:
            res = await modeling
            self._usage(ROLE, res.usage, t)
            decision = await record(log, self.llm, res.output, modeler_payload, f"b-{t}-{len(bids) + len(proposals) + 1}", t)
            if decision.usage:
                self._usage("verifier", decision.usage, t)
            if decision.bid is not None:
                designs.append(decision.bid)

        # 3. The slot is untouched.
        # The processor's compulsory rule (the designer's): by the share of today's budget
        # left, it sets how much the specialists think, through the gate, when the step changes.
        processing: list[dict[str, Any]] = []
        if "processor" in self.body.parts():
            left, step = self.body.processor_step()
            if step != self.body.thinking():
                meter = [e["id"] for e in log._events[begin_index:] if e["type"] == "sense"
                         and e["payload"].get("part") == "self_meter"]
                args = {**(step or {"level": AS_CONFIGURED, "max_tokens": None}), "budget_left": round(left, 3)}
                bid = {"id": f"b-{t}-{len(bids) + len(proposals) + len(designs) + 1}", "source": "processor",
                       "part": "processor", "kind": "action",
                       "content": f"think {args['level']}: {left:.0%} of today's budget left",
                       "action": {"verb": PROCESSOR_VERB, "args": args}, "cites": meter[-1:]}
                log.append("bid", "processor", bid, t)
                processing.append(bid)
        # 5. Verify the report and audit the thoughts, and record the new shared state. The
        # change in the need is credited to the items admitted at the previous tick, whose acts
        # wrote the note measured above.
        await self._check(reflection, t, tuple(admitted))
        self._credit_previous(t, need_before)

        # 8. Only once the report is verified and the thoughts audited does the body act
        # (the designer's order): the central modeler's decision first, with an inside part
        # built at once; then the processor; then the other effectors' actions; speech last.
        acting_admitted = [b for b in admitted if b["id"] not in held]  # held back by the consciousness module
        if config.SPEECH_FILTER and self.integrity.gate.enabled:
            # The designer's speech filter: what speech would say is checked first, and what can't
            # be shown true is cut, before the token is issued for what remains.
            floored = {r.bid["id"] for r in (ranked if bids else []) if r.floored and r.bid["kind"] == "utterance"}
            utterances = [b for b in acting_admitted if b["kind"] == "utterance"]
            filtered = await asyncio.gather(*(filter_utterance(log, self.llm, b, t, b["id"] in floored)
                                              for b in utterances))
            to_say: dict[str, dict[str, Any] | None] = {}
            for b, (said, usage) in zip(utterances, filtered):
                if usage:
                    self._usage(SPEECH_FILTER_ROLE, usage, t)
                to_say[b["id"]] = None if said is None else {
                    **b, "action": {**b["action"], "args": {**b["action"]["args"], "text": said}}}
            acting_admitted = [to_say.get(b["id"], b) for b in acting_admitted if to_say.get(b["id"], b) is not None]
        token = self.integrity.issue_token(designs + processing + acting_admitted)
        for bid in designs:
            if token.lists(bid["id"]):
                self.integrity.gate.execute(token, bid)
        if designs:
            self.body.apply(t)
        # Then the other effectors' actions; what speech says goes last (the designer's order).
        acting = processing + [b for b in acting_admitted if b["kind"] not in ("design", "utterance")]
        acting += [b for b in acting_admitted if b["kind"] == "utterance"]
        for bid in acting:
            if token.lists(bid["id"]):
                result = self.integrity.gate.execute(token, bid)
                if result.allowed and bid["kind"] == "utterance" and not config.SPEECH_FILTER:
                    usage = await audit_utterance(log, self.llm, bid, bid["action"]["args"].get("text", ""), t)
                    if usage:
                        self._usage("verifier", usage, t)

        self.body.apply(t)
        self.integrity.complete_tick()

    # --- the chat as the loop sees it ---------------------------------------

    def present(self) -> tuple[str, ...]:
        """"user" always; plus the guest currently in the chat, if any."""
        guest = None
        for e in self.log._events:
            if e["type"] == "guest_enter":
                guest = e["payload"]["name"]
            elif e["type"] == "guest_leave":
                guest = None
        return ("user",) if guest is None else ("user", guest)

    # --- helpers -------------------------------------------------------------

    def _past_reports(self) -> list[dict[str, Any]]:
        """The monitor's own last reports that stood, read from the log: nothing is stored."""
        found = []
        for e in reversed(self.log._events):
            if e["type"] == "report" and e["payload"].get("status") == "accepted":
                p = e["payload"]
                found.append({"event": e["id"], "tick": e["tick"], "report": p["report"],
                              "claims": p.get("claims", []), "open_questions": p.get("open_questions", [])})
                if len(found) >= config.MONITOR_PAST_REPORTS:
                    break
        return list(reversed(found))

    def _window(self, start: int, end: int) -> list[dict[str, Any]]:
        events = self.log._events[start:end]
        return [component_view(e) for e in events if e["type"] not in PRIVATE_TYPES]

    def _last_design_input(self, with_code: bool = False) -> dict[str, Any] | None:
        for e in reversed(self.log._events):
            if (e["type"] == "specialist_input" and e["payload"]["specialist"] == "morphology"
                    and e["payload"].get("own") and (not with_code or "code" in e["payload"]["own"])):
                return e
        return None

    def _design_due(self, t: int) -> bool:
        """The designer's: every MORPHOLOGY_INTERVAL ticks, and after the body changed."""
        last = self._last_design_input()
        if last is None or t - last["tick"] >= config.MORPHOLOGY_INTERVAL:
            return True
        for e in reversed(self.log._events):
            if e is last:
                return False
            if e["type"] in ("body", "invention", "approval", "decline"):
                return True
        return False

    def _code_due(self, t: int) -> dict[str, str] | None:
        """The body's code, when it changed since morphology was last given it, or is due again."""
        code = body_code()
        last = self._last_design_input(with_code=True)
        if last is None or last["payload"]["own"]["code"] != code or t - last["tick"] >= config.MORPHOLOGY_CODE_EVERY:
            return code
        return None

    async def _monitor_and_self(self, trace: list[dict[str, Any]], t: int | None,
                                note: dict[str, Any] | None = None,
                                doc: dict[str, Any] | None = None) -> "_Reflection":
        """The monitor writes its report and, at the same moment, the self module reads
        the same trace (its live view) and concludes. Both are checked later, by _check."""
        trace = shortened(without_chat(trace))
        if self.blind:
            # The control run (the designer's): the self module sees none of the trace, its
            # process or the signs of its learning, only the body's changes (its plan).
            given = [component_view(e) for e in self.log._events if e["type"] == "body"]
            seen, record, signs, open_leads = self_view(given), None, None, None
        else:
            given = [e for e in trace if e["type"] in RESULT_TYPES] if config.SELF_READS_RESULTS else trace
            seen = self_view(given)
            record = process(self.log)  # the supermodule's own latest runs: this tick's plan, the last judgment
            signs = learning(self.log)  # the designer's: signs of its learning
            # the designer's: the claims about itself its process has not shown, subjects to evaluate itself by
            open_leads = knowledge.leads(self.log) if config.SELF_EVIDENCE_NOT_OWN_WRITING else None
        kinds = [] if self.blind else [k for k in self_knowing.KINDS if k.on()]
        new = [(k, self_knowing.new_claims(self.log, k)) for k in kinds]
        built = {k.type: self_knowing.texts(self.log, k) for k in kinds}
        built.update({k.new_key: claims for k, claims in new if claims})
        calls = [write_report(self.llm, trace, self._past_reports()), conclude(self.llm, given, record, signs,
                                                                                  what_the_agent_is(self.body.parts())
                                                                                  if config.SUPERMODULE_KNOWS_AGENT else None,
                                                                                  open_leads, built)]
        if note is not None:
            calls.append(knowledge.measure(self.log, self.llm, note, t))
        if doc is not None:  # the designer's: the knowledge document's additions, audited, never blocked
            calls.append(knowledge_doc.audit(self.log, self.llm, doc, t))
        res, sres, *extra = await asyncio.gather(*calls)
        if note is not None:
            self._usage(knowledge.ROLE, extra.pop(0), t)
            if config.KNOWLEDGE_DOC and (circ := knowledge_doc.circular_claims(self.log)):
                # the designer's: knowing that rests only on its own writing is not offered; logged
                self.log.append("circular_knowledge", "machinery", {"note": note["id"], "claims": circ}, t)
            self.body.file_self_knowledge(t)  # the designer's: shown self claims leave the note
            self.body.file_knowledge(t)  # and so do true claims about the world
        if doc is not None and extra and extra[0] is not None:
            self._usage("verifier", extra[0], t)
        self._usage("monitor", res.usage, t)
        self._usage("self", sres.usage, t)
        return _Reflection(res.output, sres.output, seen,
                           frozenset() if self.blind else process_events(record) | learning_events(signs), tuple((k, c) for k, c in new if c))

    async def _check(self, r: "_Reflection", t: int | None, items: tuple[dict[str, Any], ...]) -> None:
        """The report is verified (enforced or audited per INTEGRITY_MODE); the thoughts are
        audited, never blocked; together, in one round (the designer's)."""
        calls = [check_and_log_report(self.log, self.llm, r.report, t, self.mode,
                                      (lambda e: shortened([e])[0]) if config.VERIFY_WHAT_WAS_SEEN else None),
                 audit_and_log(self.log, self.llm, r.self_out, r.seen, t, r.also)]
        for kind, claims in r.new:  # the designer's: only supported sentences are added to a knowing
            if written := getattr(r.self_out, kind.type):
                calls.append(self_knowing.weave(self.log, self.llm, self.body.memory, claims, written,
                                                t if t is not None else self.tick_no, kind))
        check, thoughts, *woven = await asyncio.gather(*calls)
        for usage in woven:
            if usage:
                self._usage("verifier", usage, t)
        if check.usage:
            self._usage("verifier", check.usage, t)
        if thoughts.usage:
            self._usage("verifier", thoughts.usage, t)
        self._set_state(items, check.slot, t, thoughts.thoughts, thoughts.event_id, thoughts.thinking)

    def _set_state(self, items: tuple[dict[str, Any], ...], slot: Slot | None, t: int | None,
                   thoughts: tuple[dict[str, Any], ...] = (), thoughts_id: str | None = None,
                   thinking: dict[str, Any] | None = None) -> None:
        plan_id, plan = self._plan
        orientation_id, orientation = self._orientation
        extra = dict(thoughts=thoughts, thoughts_id=thoughts_id, thinking=thinking, plan=plan, plan_id=plan_id,
                     orientation=orientation, orientation_id=orientation_id)
        state = SharedState(items=items, slot=slot, **extra)
        ev = self.log.append("shared_state", "machinery", state.record(), t)
        self.state = SharedState(items=items, slot=slot, event_id=ev["id"], **extra)

    def _credit_previous(self, t: int, need_before: int) -> None:
        """Credit the items admitted at the previous tick, read from the log (so it survives a
        restart): their acts were done after that tick's monitor call, so this tick's measure is
        the first to see them."""
        for e in reversed(self.log._events):
            if e["type"] == "admission" and e["tick"] is not None and e["tick"] < t:
                records = [AdmittedRecord(**r) for r in e["payload"].get("records", [])]
                self._credit(e["tick"], need_before, records, t)
                return

    def _credit(self, for_tick: int, need_before: int, admitted: list[AdmittedRecord], t: int) -> None:
        """The designer's learning, from the need's amount: dN, the change in how much it knows
        of itself this tick (its note's claims about itself that hold), credited equally to the
        items admitted this tick. Each credited item moves its source's weight by
        WEIGHT_LEARNING_RATE * (realized - predicted), within the bounds. The world proportion
        then follows need against want: (need + 1) / (want + 1), within the bounds. Both are
        logged and take effect from the next tick. (The credit's fields keep their old names:
        "dE" and "realized_dE" are now the change in the need's amount.)"""
        now = knowledge.amounts(self.log)
        dN = now.need - need_before
        if admitted:
            n = len(admitted)
            items = [{**r.__dict__, "realized_dE": dN / n} for r in admitted]
            self.log.append("credit", "machinery", {"for_tick": for_tick, "measure": "need", "dE": dN,
                                                    "need": now.need, "want": now.want, "items": items}, t)
            weights = self.bookmark.weights
            learned = learn_weights(weights, items)
            if learned != weights:
                self.bookmark.record_weights(learned, t)
        p = self.bookmark.world_proportion
        new_p = knowledge.proportion(now)
        if new_p != p:
            self.bookmark.record_world_proportion(new_p, dN, t)

    def _usage(self, role: str, usage: Usage, t: int | None) -> None:
        self.log.append("usage", "machinery", {
            "role": role, "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens, "latency_ms": usage.latency_ms,
        }, t)

    async def run_ticks(self, n: int, trigger: str = "idle") -> None:
        for _ in range(n):
            await self.tick(trigger)

    def close(self) -> None:
        self.body.close()  # the designer's: the mesh's servers end with the loop
        self.integrity.close()


def _message(e: dict[str, Any]) -> dict[str, Any]:
    """A chat line as specialists see it."""
    p = e["payload"]
    if e["type"] == "user_message":
        return {"event": e["id"], "from": "user", "text": p["text"]}
    if e["type"] == "guest_message":
        return {"event": e["id"], "from": f"guest {p['guest']}", "text": p["text"]}
    return {"event": e["id"], "from": "agent", "to": p["to"], "text": p["text"]}


# --- The process around the loop ---------------------------------------------------

class ChatSink(Protocol):
    def post(self, speaker: str, text: str, to: str | None = None) -> Any: ...


class Runner:
    """When to tick, the budget guard, pause and resume.

    Ticks happen on start-up, a message, an observation, an answer to a body
    request, a sense event (a file in the inbox), an alarm, or the idle timer. /pause stops the loop, which means the agent stops;
    /resume restarts it from the bookmark: the log is re-verified, effectors stay
    off until a tick completes, and the monitor rebuilds the report without past ones.
    """

    def __init__(
        self,
        data_dir: Path | str,
        llm: LLM,
        chat: ChatSink,
        *,
        specialists: Iterable[Specialist] = STAGE_5,
        idle_seconds: float | None = None,
        max_ticks_per_hour: int | None = None,
        max_tokens_per_day: int | None = None,
        integrity_mode: str | None = None,
        blind: bool | None = None,
        watchdog_seconds: float | None = None,
        world_dir: Path | str | None = None,
        poll_seconds: float = 5.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.world_dir = world_dir
        self.poll_seconds = poll_seconds
        self.llm = llm
        self.chat = chat
        self.specialists = tuple(specialists)
        self.idle_seconds = config.IDLE_TICK_SECONDS if idle_seconds is None else idle_seconds
        self.max_ticks_per_hour = max_ticks_per_hour or config.MAX_TICKS_PER_HOUR
        self.max_tokens_per_day = max_tokens_per_day or config.MAX_TOKENS_PER_DAY
        self.integrity_mode = integrity_mode
        self.blind = config.BLIND_SELF if blind is None else blind
        self.watchdog_seconds = watchdog_seconds
        self.bookmark: Bookmark | None = None
        self.loop: Loop | None = None
        self.running = False
        self._task: asyncio.Task[None] | None = None
        self._wake: asyncio.Event | None = None
        self._trigger: str | None = None
        self._stop = False
        self.ticks_done = 0

    # --- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        if self.running:
            return
        if self.bookmark is None:
            self.bookmark = Bookmark(self.data_dir)
        self.loop = Loop(self.bookmark, self.llm, specialists=self.specialists,
                         integrity_mode=self.integrity_mode, blind=self.blind, watchdog_seconds=self.watchdog_seconds,
                         world_dir=self.world_dir, notify=lambda text: self.chat.post("machinery", text),
                         max_tokens_per_day=self.max_tokens_per_day, max_ticks_per_hour=self.max_ticks_per_hour)
        self.loop.integrity.gate.register("say", self._say)
        self.bookmark.log.append("models", "machinery", {
            **describe_models(self.llm), "integrity_mode": self.integrity_mode or config.INTEGRITY_MODE,
            "blind_self": self.blind})
        try:
            # After a pause the monitor rebuilds the report here: a model call that can fail.
            await self.loop.start()
        except Exception as exc:
            self.bookmark.log.append("pause", "machinery", {})
            self.loop.close()
            self.bookmark.save()
            self.chat.post("machinery", f"Starting failed while the report was rebuilt ({type(exc).__name__}: "
                                        f"{exc}). The agent is paused; /resume tries again.")
            return
        self.running = True
        self._stop = False
        self._task = None
        self._wake = asyncio.Event()
        # The start-up tick. After a clean stop effectors are on through it (invariant 9,
        # the designer's); after a crash they stay off, and its completion is what lets
        # the agent answer the first message you send. No await comes before its
        # tick_begin, so anything heard meanwhile is logged after it and belongs to the
        # next tick, which can speak.
        if not await self._tick_once("startup"):
            return
        self._task = asyncio.create_task(self._schedule())

    async def pause(self) -> bool:
        if not self.running:
            return False
        self._stop = True
        if self._wake is not None:
            self._wake.set()
        if self._task is not None and self._task is not asyncio.current_task():
            await self._task
        self._halt()
        return True

    async def resume(self) -> None:
        """Restart from the bookmark, as a new run would."""
        await self.pause()
        if self.bookmark is not None:
            self.bookmark.close()
            self.bookmark = None
        await self.start()

    async def close(self) -> None:
        await self.pause()
        if self.bookmark is not None:
            self.bookmark.close()
            self.bookmark = None

    def _halt(self) -> None:
        if not self.running:
            return
        assert self.bookmark is not None and self.loop is not None
        self.bookmark.log.append("pause", "machinery", {})
        self.loop.close()
        self.bookmark.save()
        self.running = False

    # --- what reaches the agent ----------------------------------------------

    def wake(self, trigger: str) -> None:
        if self._wake is None or not self.running:
            return
        if self._trigger is None:
            self._trigger = trigger
        self._wake.set()

    def hear(self, text: str, guest: str | None = None) -> bool:
        """A chat message. Not delivered while the agent is paused."""
        if not self.running:
            return False
        log = self.bookmark.log
        if guest is None:
            log.append("user_message", "user", {"text": text})
        else:
            self.enter_guest(guest)
            log.append("guest_message", f"guest:{guest}", {"guest": guest, "text": text})
        self.wake("message")
        return True

    def observe(self, note: str) -> bool:
        if not self.running:
            return False
        self.bookmark.log.append("observer_note", "observer", {"note": note})
        self.wake("observation")
        return True

    def enter_guest(self, name: str) -> None:
        present = self.loop.present()
        if len(present) > 1 and present[1] == name:
            return
        if len(present) > 1:
            self.bookmark.log.append("guest_leave", "machinery", {"name": present[1]})
        self.bookmark.log.append("guest_enter", "machinery", {"name": name})

    def leave_guest(self) -> str | None:
        present = self.loop.present()
        if len(present) < 2:
            return None
        self.bookmark.log.append("guest_leave", "machinery", {"name": present[1]})
        return present[1]

    def approve(self, rid: str, value: str | None = None) -> str:
        if not self.running:
            return "The agent is paused. /resume first."
        reply = self.loop.body.approve(rid, value)
        if reply.startswith("Approved"):
            self.wake("approval")
        return reply

    def decline(self, rid: str) -> str:
        if not self.running:
            return "The agent is paused. /resume first."
        reply = self.loop.body.decline(rid)
        if reply.startswith("Declined"):
            self.wake("approval")
        return reply

    def pending_requests(self) -> list[dict[str, Any]]:
        if not self.running or self.loop is None:
            return []
        return [{"id": r["request"], "verb": r["verb"], "part": r["part"], "params": r["params"],
                 "reason": r["reason"]} for r in self.loop.body.pending()]

    def mark_scenario(self, name: str, note: str = "") -> bool:
        """A marker for the observation (stage 7), machinery-only: the agent never
        learns that a scenario is running. "end" closes the current one."""
        if self.bookmark is None:
            return False
        self.bookmark.log.append("scenario", "designer", {"name": name, "note": note})
        return True

    def note_inspection(self, command: str) -> None:
        """Your inspection commands are machinery-only: the agent never sees them."""
        if self.bookmark is not None:
            self.bookmark.log.append("inspection", "machinery", {"command": command})

    # --- the chat effector ---------------------------------------------------

    def _say(self, args: dict[str, Any]) -> str:
        to, text = args.get("to"), str(args.get("text", ""))
        present = self.loop.present()
        if to == "user":
            target = "user"
        elif to == "guest" and len(present) > 1:
            target = f"guest {present[1]}"
        else:
            raise ValueError(f"no one to address as {to!r}")
        self.bookmark.log.append("utterance", "speech", {"to": target, "text": text}, self.loop.tick_no)
        self.chat.post("agent", text, to=target)
        return target

    # --- scheduling and the budget guard -------------------------------------

    async def _schedule(self) -> None:
        assert self._wake is not None
        last = time.monotonic()
        while not self._stop:
            idle_left = self.idle_seconds - (time.monotonic() - last)
            timeout = max(0.0, min(idle_left, self.poll_seconds))
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=timeout)
                trigger = self._trigger or "message"
            except asyncio.TimeoutError:
                trigger = self._due(time.monotonic() - last)
                if trigger is None:
                    continue
            self._wake.clear()
            self._trigger = None
            if self._stop:
                break
            if not await self._tick_once(trigger):
                return
            last = time.monotonic()

    def _due(self, since_last: float) -> str | None:
        """Between ticks: an alarm that came due, a new file in the inbox, or the idle timer."""
        body = self.loop.body
        if body.fire_alarms():
            return "alarm"
        if body.inbox_changed():
            return "sense"
        if since_last >= self.idle_seconds:
            return "idle"
        return None

    async def _tick_once(self, trigger: str) -> bool:
        """One tick, under the budget guard. False if the agent had to pause."""
        reason = self.over_budget()
        if reason:
            self.bookmark.log.append("budget", "machinery", {"reason": reason})
            self.chat.post("machinery", f"Budget guard: {reason}. The agent is paused; /resume restarts it.")
            self._halt()
            return False
        try:
            await self.loop.tick(trigger)
            self.ticks_done += 1
        except Exception as exc:
            self.chat.post("machinery", f"A tick failed ({type(exc).__name__}: {exc}). The agent is paused.")
            self._halt()
            return False
        return True

    def over_budget(self, now: datetime | None = None) -> str | None:
        now = now or datetime.now(timezone.utc)
        hour_ago = now - timedelta(hours=1)
        midnight = now.astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
        ticks = tokens = 0
        for e in self.bookmark.log._events:
            if e["type"] == "tick_begin" and datetime.fromisoformat(e["ts"]) >= hour_ago:
                ticks += 1
            elif e["type"] == "usage" and datetime.fromisoformat(e["ts"]) >= midnight:
                tokens += e["payload"]["input_tokens"] + e["payload"]["output_tokens"]
        if ticks >= self.max_ticks_per_hour:
            return f"{ticks} ticks in the last hour (limit {self.max_ticks_per_hour})"
        if tokens >= self.max_tokens_per_day:
            return f"{tokens:,} tokens since midnight (limit {self.max_tokens_per_day:,})"
        return None
