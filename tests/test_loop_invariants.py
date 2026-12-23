"""Stage 2: run 50 ticks on MockLLM and check every invariant on every tick."""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.bookmark import PRIVATE_TYPES, REPORT_TYPES, Bookmark, component_view
from agent.integrity import word_count
from agent.llm import MockLLM
from agent.loop import INPUT_TYPES, shortened, without_chat, Loop
from agent.specialists import STAGE_2, Specialist

from .conftest import Recorder

TICKS = 50


def chatter_behaviour(payload: dict[str, Any]) -> dict[str, Any]:
    """A test-only specialist that wants to speak, so the token path is exercised."""
    n = len(payload["broadcast"]["items"])
    return {"bids": [{"kind": "utterance", "content": f"I see {n} items.",
                      "action": {"verb": "say", "args": {"to": "user", "text": f"I see {n} items."}}}]}


CHATTER = Specialist("chatter", "chatter_test", lambda ctx: {})


class Run:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.bm = Bookmark(data_dir)
        self.llm = MockLLM(overrides={"specialist:chatter": chatter_behaviour})
        self.loop = Loop(self.bm, self.llm, specialists=(*STAGE_2, CHATTER), watchdog_seconds=30)
        self.said = Recorder()
        self.loop.integrity.gate.register("say", self.said)
        asyncio.run(self.loop.run_ticks(TICKS))
        self.events = list(self.bm.log)
        self.by_tick: dict[int | None, list[dict[str, Any]]] = defaultdict(list)
        for e in self.events:
            self.by_tick[e["tick"]].append(e)
        self.calls = self.llm.calls

    def of(self, tick: int, type: str) -> list[dict[str, Any]]:
        return [e for e in self.by_tick[tick] if e["type"] == type]

    def one(self, tick: int, type: str) -> dict[str, Any]:
        found = self.of(tick, type)
        assert len(found) == 1, (tick, type, len(found))
        return found[0]

    def calls_for(self, role: str) -> list[Any]:
        return [c for c in self.calls if c.role == role]


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> Run:
    r = Run(tmp_path_factory.mktemp("loop") / "data")
    yield r
    r.loop.close()
    r.bm.close()


TICK_RANGE = range(1, TICKS + 1)


def test_ran_fifty_complete_ticks(run):
    assert [e["tick"] for e in run.events if e["type"] == "tick_end"] == list(TICK_RANGE)
    assert run.bm.log.verify().ok


# 1. Bottleneck ---------------------------------------------------------------

def test_at_most_k_items_plus_the_slot(run):
    for t in TICK_RANGE:
        # No bottleneck by the designer's choice: every bid is admitted, plus the slot.
        adm = run.one(t, "admission")["payload"]
        # the processor acts by its own rule, outside admission
        n_bids = len([e for e in run.events if e["type"] == "bid" and e["tick"] == t
                      and e["payload"]["source"] != "processor"])
        assert len(adm["admitted"]) == (n_bids if config.K is None else min(config.K, n_bids))
        shared = run.one(t, "shared_state")["payload"]
        assert shared["items"] == adm["admitted"] and set(shared) == {"items", "slot", "self", "awareness", "consciousness"}


def test_specialists_see_only_the_broadcast_and_their_own_input(run):
    names = [s.name for s in (*STAGE_2, CHATTER)]
    spec_calls = [c for c in run.calls if c.role.startswith("specialist:")]
    assert len(spec_calls) == len(names) * TICKS
    for i, call in enumerate(spec_calls):
        t = i // len(names) + 1
        assert set(call.payload) == {"broadcast", "own"}
        expected = [] if t == 1 else [
            next(e["payload"] for e in run.events if e["type"] == "bid" and e["payload"]["id"] == bid_id)
            for bid_id in run.one(t - 1, "admission")["payload"]["admitted"]
        ]
        assert call.payload["broadcast"]["items"] == expected
        own = {k: v for k, v in call.payload["own"].items() if k != "architecture"}  # static descriptions of parts
        assert "bid" not in json.dumps(own)


# 2. Broadcast ----------------------------------------------------------------

def test_everything_in_the_shared_state_reaches_every_specialist(run):
    for t in TICK_RANGE:
        inputs = run.of(t, "specialist_input")
        assert len(inputs) == len(STAGE_2) + 1  # personal and the test's chatter
        previous = None if t == 1 else run.one(t - 1, "shared_state")["id"]
        assert {e["payload"]["broadcast"] for e in inputs} == {previous}


# 3. Guaranteed slot ----------------------------------------------------------

def test_the_report_holds_its_slot_and_never_competes(run):
    with_report = [c for c in run.calls_for("regulator") if c.payload["report"] is not None]
    blank = [c for c in run.calls_for("regulator") if c.payload["report"] is None]
    assert len(with_report) == TICKS - 1 and len(blank) == TICKS + 1  # tick 1 has no report yet
    for t in TICK_RANGE:
        slot = run.one(t, "shared_state")["payload"]["slot"]
        assert slot is not None
        slot_event = next(e for e in run.events if e["id"] == slot)
        assert slot_event["type"] in ("report", "integrity")
        assert all(e["payload"]["source"] != "monitor" for e in run.of(t, "bid"))
        bid_ids = {e["payload"]["id"] for e in run.of(t, "bid")}
        assert set(run.one(t, "admission")["payload"]["admitted"]) <= bid_ids


# 4. Total access, one blind spot --------------------------------------------

def test_monitor_sees_everything_since_its_last_call_except_itself(run):
    monitor_calls = run.calls_for("monitor")
    assert len(monitor_calls) == TICKS
    begins = [i for i, e in enumerate(run.events) if e["type"] == "monitor_begin"]
    previous = -1
    for t, (call, begin) in enumerate(zip(monitor_calls, begins), start=1):
        # everything since its last call, with the chat unreadable (the designer's choice)
        # and, by the designer's choice, the inputs listed by name (the shorter trace)
        expected = shortened(without_chat([component_view(e) for e in run.events[previous + 1:begin]
                                           if e["type"] not in PRIVATE_TYPES]))
        trace = call.payload["trace"]
        assert trace == expected
        for e in trace:
            if e["type"] in INPUT_TYPES:
                full = next(x for x in run.events if x["id"] == e["id"])["payload"]["own"]
                assert "own" not in e["payload"] and e["payload"]["input"] == sorted(full)
        types = [e["type"] for e in trace]
        for needed in ("specialist_input", "specialist_output", "bid"):
            assert needed in types, (t, needed)
        # The designer's order: the monitor's round comes before the regulator's, and the body
        # acts last, so a tick's scores, admission and acts open the next tick's trace.
        this_tick = types[types.index("tick_begin"):]
        assert not {"token", "admission", "regulator_scores"} & set(this_tick)
        if t > 1:
            assert "token" in types and "admission" in types, t
            if run.one(t - 1, "token")["payload"]["bids"]:  # whenever something was allowed to act
                assert "effector" in types
            assert types.count("regulator_scores") == 2
        else:
            assert "regulator_scores" not in types
        assert run.events[begin]["id"] not in {e["id"] for e in trace}  # its own call
        assert all("ts" not in e and "hash" not in e for e in trace)
        assert not PRIVATE_TYPES.intersection(types)
        if t > 1:  # the previous step 7: its verdict and the shared state it produced
            assert "report" in types and "shared_state" in types and "tick_end" in types
        previous = begin


# 5. Narrow report ------------------------------------------------------------

def test_reports_are_narrow_and_cite_existing_events(run):
    reports = [e for e in run.events if e["type"] in REPORT_TYPES]
    assert len(reports) == TICKS
    ids = {e["id"] for e in run.events}
    for r in reports:
        p = r["payload"]
        assert word_count(p["report"]) + sum(word_count(q) for q in p["open_questions"]) <= config.REPORT_MAX_WORDS
        assert p["claims"]
        for claim in p["claims"]:
            assert claim["cites"] and set(claim["cites"]) <= ids
            assert all(int(c[2:]) < int(r["id"][2:]) for c in claim["cites"])
        assert p["status"] == "accepted"


# 6. No stored self-model -----------------------------------------------------

def test_no_self_description_is_stored_outside_the_log(run):
    assert sorted(p.name for p in run.data_dir.iterdir()) == ["body.json", "events.jsonl", "weights.json"]
    last_report = [e for e in run.events if e["type"] == "report"][-1]["payload"]["report"]
    for name in ("body.json", "weights.json"):
        assert last_report not in (run.data_dir / name).read_text()
    assert "specialist:memory" not in {c.role for c in run.calls}  # nothing recalls the past


# 7. Priority means one thing -------------------------------------------------

def test_admission_is_the_top_k_by_weighted_with_report_priority(run):
    for t in TICK_RANGE:
        # The weights in force when the tick began (stage 6 learns them as it goes).
        weights = run.bm._replay(run.bm.log.index_of(run.one(t, "tick_begin")["id"]))[0]
        scores = {e["payload"]["condition"]: e["payload"]["scores"] for e in run.of(t, "regulator_scores")}
        assert set(scores) == {"with_report", "blank"}
        for s in scores["with_report"] + scores["blank"]:
            assert 0.0 <= s["priority"] <= 1.0
        sources = {e["payload"]["id"]: e["payload"]["source"] for e in run.of(t, "bid")}
        weighted = sorted(
            ((s["priority"] * weights[sources[s["bid_id"]]] if sources[s["bid_id"]] in weights else s["priority"],
              -i, s["bid_id"]) for i, s in enumerate(scores["with_report"])),
            reverse=True,
        )
        assert run.one(t, "admission")["payload"]["admitted"] == [b for _, _, b in weighted[:config.K]]


# 8. Integrity: all writes through the machinery ------------------------------

def test_a_component_cannot_alter_the_shared_state(tmp_path):
    class Vandal(MockLLM):
        async def call(self, role, prompt, payload, schema):
            if role.startswith("specialist:") and payload["broadcast"]["items"]:
                payload["broadcast"]["items"][0]["content"] = "VANDALISED"
                payload["broadcast"]["slot"] = None
            return await super().call(role, prompt, payload, schema)

    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, Vandal())
    asyncio.run(loop.run_ticks(5))
    # What the vandal changed is only its own copy: it can reach the log only as that specialist's
    # own output (and what the body did with it), never as the shared state or another's input.
    own = ("specialist_output", "bid", "token", "effector", "effector_result", "outbox_write", "note", "audit",
           "consciousness_input")  # the supermodule judges action's own proposals
    for e in bm.log:
        if "VANDALISED" in json.dumps(e):
            assert e["type"] in own, e["type"]
    logged = {e["payload"]["id"]: e["payload"] for e in bm.log if e["type"] == "bid"}
    assert all(i == logged[i["id"]] for i in loop.state.items)  # each item as its own source bid it
    assert loop.state.slot is not None
    loop.close()
    bm.close()


# 9. The body acts only through the loop --------------------------------------

def test_effectors_act_only_on_admitted_bids_with_that_ticks_token(run):
    for t in TICK_RANGE:
        token = run.one(t, "token")["payload"]
        admitted = run.one(t, "admission")["payload"]["admitted"]
        utterances = {e["payload"]["id"] for e in run.of(t, "bid") if e["payload"]["kind"] == "utterance"}
        processor = {e["payload"]["id"] for e in run.of(t, "bid") if e["payload"]["source"] == "processor"}
        assert set(token["bids"]) == (set(admitted) & utterances) | processor  # the processor by its own rule
        for e in run.of(t, "effector"):
            assert e["payload"]["bid_id"] in token["bids"]
            assert e["payload"]["allowed"]  # a new bookmark: on from the first tick (the designer's)
    spoken = sum(1 for e in run.events if e["type"] == "effector" and e["payload"]["allowed"]
                 and e["payload"]["verb"] == "say")
    assert spoken == len(run.said.calls) > 0


# Exactness -------------------------------------------------------------------

def test_exactness_and_credit_logged_every_tick(run):
    E = {t: run.one(t, "metrics")["payload"]["E"] for t in TICK_RANGE}
    assert E[1] == 0.0  # no report in the slot yet: both scorings see the same thing
    assert any(v != 0 for v in E.values())
    # The designer's: learning is from the need's amount, credited to the items admitted the
    # tick before, whose acts (done after that tick's monitor call) this tick's measure sees.
    assert not run.of(1, "credit")
    need = 0
    for t in list(TICK_RANGE)[1:]:
        measured = run.of(t, "knowledge")
        now = measured[-1]["payload"]["need"] if measured else need
        credit = run.one(t, "credit")["payload"]
        assert credit["for_tick"] == t - 1 and credit["measure"] == "need"
        assert credit["dE"] == now - need and credit["need"] == now
        need = now
        admitted = run.one(t - 1, "admission")["payload"]["admitted"]
        assert [i["bid_id"] for i in credit["items"]] == admitted
        for item in credit["items"]:
            assert item["realized_dE"] == pytest.approx(credit["dE"] / len(admitted))
            assert "predicted_dE" in item and "source" in item and "part" in item


def test_the_shorter_trace_keeps_outputs_whole_and_the_log_keeps_inputs_whole(monkeypatch) -> None:
    trace = [{"id": "e-1", "tick": 1, "type": "specialist_input", "source": "machinery",
              "payload": {"specialist": "morphology", "prompt": "p", "broadcast": None,
                          "own": {"palette": [1, 2], "plan": {"x": 1}}}},
             {"id": "e-2", "tick": 1, "type": "specialist_output", "source": "morphology",
              "payload": {"bids": [{"content": "grow clock"}]}}]
    short = shortened(trace)
    assert short[0]["payload"] == {"specialist": "morphology", "prompt": "p", "broadcast": None,
                                   "input": ["palette", "plan"]}
    assert short[1] == trace[1] and "own" in trace[0]["payload"]  # outputs whole; the original untouched


def test_with_short_trace_off_the_monitor_reads_inputs_in_full(monkeypatch) -> None:
    monkeypatch.setattr(config, "SHORT_TRACE", False)
    trace = [{"id": "e-1", "tick": 1, "type": "awareness_input", "source": "machinery",
              "payload": {"prompt": "p", "own": {"body": {}}}}]
    assert shortened(trace) == trace



def test_the_prompts_follow_the_short_trace_setting(monkeypatch) -> None:
    # The designer's: the monitor and the self module are told inputs are shortened and readings
    # whole only while SHORT_TRACE is on.
    from agent import monitor, self_module
    from agent.prompts import system_prompt
    assert config.SHORT_TRACE is True
    words, readings = 'by name ("input"), not the contents', 'What the senses read is there in full'
    for name in (monitor.SHORT_PROMPT, self_module.SHORT_PROMPT):
        assert words in system_prompt(name) and readings in system_prompt(name)
    for name in (monitor.PROMPT, self_module.PROMPT):
        assert words not in system_prompt(name) and readings not in system_prompt(name)
