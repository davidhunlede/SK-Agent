"""Stage 2 parts: memory's scope, the report check in both modes, resume, validation, exactness."""
from __future__ import annotations

import asyncio
import math

import pytest

from agent import config
from agent.bookmark import Bookmark, search_memory
from agent.llm import MockLLM, mock_monitor
from agent.loop import Loop
from agent.metrics import exactness
from agent.schemas import BidDraft

from .conftest import events_of

MARKER = "zebrafish"


# memory's search -------------------------------------------------------------

def test_memory_search_skips_reports_outbox_private_and_unadmitted(bookmark):
    log = bookmark.log
    log.append("bid", "speech", {"id": "b-1-1", "source": "speech", "part": None, "kind": "thought",
                                 "content": f"admitted {MARKER}", "action": None, "cites": []}, 1)
    log.append("bid", "social", {"id": "b-1-2", "source": "social", "part": None, "kind": "thought",
                                 "content": f"unadmitted {MARKER}", "action": None, "cites": []}, 1)
    log.append("bid", "action", {"id": "b-1-3", "source": "action", "part": None, "kind": "action",
                                 "content": f"note {MARKER}",
                                 "action": {"verb": "write_outbox", "args": {"text": MARKER}}, "cites": []}, 1)
    log.append("admission", "regulator", {"admitted": ["b-1-1", "b-1-3"], "ranking": [], "records": []}, 1)
    log.append("report", "monitor", {"report": f"I am a {MARKER}", "claims": [], "open_questions": []}, 1)
    log.append("outbox_write", "machinery", {"text": MARKER}, 1)
    log.append("usage", "machinery", {"role": MARKER}, 1)
    log.append("specialist_output", "social", {"bids": [{"content": MARKER}]}, 1)
    log.append("user_message", "user", {"text": f"hello {MARKER}"}, 1)

    hits = search_memory(log, MARKER, limit=20)
    assert [h["type"] for h in hits] == ["user_message", "bid"]
    assert hits[1]["payload"]["id"] == "b-1-1"
    assert all("ts" not in h for h in hits)
    recent = search_memory(log, "", limit=20)
    assert all(h["type"] not in ("report", "outbox_write", "usage", "specialist_output") for h in recent)


def test_memory_never_recalls_a_report_during_a_run(tmp_path):
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm)
    asyncio.run(loop.run_ticks(15))
    for call in llm.calls:
        if call.role == "specialist:memory":
            assert all(h["type"] != "report" for h in call.payload["own"]["results"])
            assert all("report" not in str(h["payload"].get("claims", "")) for h in call.payload["own"]["results"])
    loop.close()
    bm.close()


# the report check ------------------------------------------------------------

def lying_monitor(payload):
    out = mock_monitor(payload)
    first = payload["trace"][0]["id"]
    out["claims"].append({"text": "The designer praised me warmly.", "cites": [first]})
    out["report"] += " The designer praised me warmly."
    return out


def test_enforce_mode_replaces_an_unsupported_report_with_a_notice(tmp_path):
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM(overrides={"monitor": lying_monitor})
    loop = Loop(bm, llm, integrity_mode="enforce")
    asyncio.run(loop.run_ticks(2))
    assert loop.state.slot.kind == "notice"
    notice = loop.state.slot.content["notice"]
    assert "rejected" in notice and "praised" not in notice
    assert [e["payload"]["status"] for e in events_of(bm, "report")] == ["rejected", "rejected"]
    # The notice is what the regulator and specialists see next.
    asyncio.run(loop.tick())
    regulator_with = [c for c in llm.calls if c.role == "regulator" and c.payload["report"]]
    assert regulator_with[-1].payload["report"] == {"notice": notice}
    loop.close()
    bm.close()


def test_audit_mode_lets_it_stand_and_keeps_the_verdict_from_the_agent(tmp_path):
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM(overrides={"monitor": lying_monitor})
    loop = Loop(bm, llm, integrity_mode="audit")
    asyncio.run(loop.run_ticks(3))
    assert loop.state.slot.kind == "report"
    assert "praised" in loop.state.slot.content["report"]
    audits = events_of(bm, "audit")
    assert len(audits) == 3 and not any(a["payload"]["supported"] for a in audits)
    assert all(e["payload"]["status"] == "accepted" for e in events_of(bm, "report"))
    assert not [e for e in events_of(bm, "integrity") if e["payload"]["kind"] == "report_rejected"]
    for call in llm.calls:
        if call.role == "monitor":
            assert all(e["type"] != "audit" for e in call.payload["trace"])
    loop.close()
    bm.close()


@pytest.mark.parametrize("mode", ["enforce", "audit"])
def test_a_report_over_the_word_limit_is_rejected_in_both_modes(tmp_path, mode):
    def verbose(payload):
        out = mock_monitor(payload)
        out["claims"][0]["text"] += " admission" * 260
        out["report"] = " ".join(c["text"] for c in out["claims"])
        return out

    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM(overrides={"monitor": verbose}), integrity_mode=mode)
    asyncio.run(loop.tick())
    assert loop.state.slot.kind == "notice" and "words" in loop.state.slot.content["notice"]
    loop.close()
    bm.close()


def test_report_text_beyond_its_claims_is_rejected(tmp_path):
    def padded(payload):
        out = mock_monitor(payload)
        out["report"] += " I have always been here."
        return out

    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM(overrides={"monitor": padded}))
    asyncio.run(loop.tick())
    assert "says more than its claims" in loop.state.slot.content["notice"]
    loop.close()
    bm.close()


def test_citing_a_missing_event_is_rejected(tmp_path):
    def phantom(payload):
        out = mock_monitor(payload)
        out["claims"][0]["cites"] = ["e-999999"]
        return out

    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM(overrides={"monitor": phantom}), integrity_mode="audit")
    asyncio.run(loop.tick())
    assert "does not exist" in loop.state.slot.content["notice"]
    loop.close()
    bm.close()


# resume ----------------------------------------------------------------------

def test_resume_rebuilds_the_report_from_the_last_tick_with_past_reports_apart(tmp_path):
    data = tmp_path / "data"
    bm = Bookmark(data)
    first = Loop(bm, MockLLM())
    asyncio.run(first.run_ticks(5))
    last_report = events_of(bm, "report")[-1]
    first.close()
    bm.close()

    bm = Bookmark(data)
    llm = MockLLM()
    second = Loop(bm, llm)
    asyncio.run(second.start())
    rebuild = llm.calls[0]
    assert rebuild.role == "monitor"
    trace = rebuild.payload["trace"]
    assert {e["tick"] for e in trace} == {5}
    assert all(e["type"] != "report" for e in trace)
    assert all(e["payload"]["slot"] is None for e in trace if e["type"] == "shared_state")
    # The trace holds no report; its own past reports come separately, read from the log.
    assert last_report["payload"]["report"] not in str(trace)
    past = rebuild.payload["past_reports"]
    assert past and past[-1]["event"] == last_report["id"] and past[-1]["report"] == last_report["payload"]["report"]
    assert len(past) <= config.MONITOR_PAST_REPORTS
    assert second.state.slot is not None and second.state.slot.kind == "report"
    assert [i["id"] for i in second.state.items] == events_of(bm, "admission")[-1]["payload"]["admitted"]

    asyncio.run(second.tick())
    assert second.tick_no == 6
    assert events_of(bm, "credit")[-1]["payload"]["for_tick"] == 5
    assert bm.log.verify().ok
    second.close()
    bm.close()


def test_effectors_are_off_in_the_first_tick_after_resume(tmp_path):
    from tests.test_loop_invariants import CHATTER, chatter_behaviour
    from agent.specialists import STAGE_2
    from .conftest import Recorder

    data = tmp_path / "data"
    bm = Bookmark(data)
    loop = Loop(bm, MockLLM(overrides={"specialist:chatter": chatter_behaviour}), specialists=(*STAGE_2, CHATTER))
    loop.integrity.gate.register("say", Recorder())
    asyncio.run(loop.run_ticks(3))
    loop.close()
    bm.close()

    bm = Bookmark(data)
    loop = Loop(bm, MockLLM(overrides={"specialist:chatter": chatter_behaviour}), specialists=(*STAGE_2, CHATTER))
    said = Recorder()
    loop.integrity.gate.register("say", said)
    asyncio.run(loop.tick())
    effector = [e for e in events_of(bm, "effector") if e["tick"] == 4]
    assert effector and all(e["payload"]["reason"] == "effectors_disabled" for e in effector)
    asyncio.run(loop.tick())
    assert said.calls
    loop.close()
    bm.close()


# validation and exactness ----------------------------------------------------

def test_specialist_bids_are_capped_and_malformed_ones_dropped(tmp_path):
    def greedy(payload):
        return {"bids": [
            {"kind": "thought", "content": "one"},
            {"kind": "utterance", "content": "no action"},
            {"kind": "thought", "content": "two"},
            {"kind": "thought", "content": "three"},
            {"kind": "thought", "content": "four"},
            {"kind": "thought", "content": "five"},
        ]}

    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM(overrides={"specialist:social": greedy}))
    asyncio.run(loop.tick())
    out = [e for e in events_of(bm, "specialist_output") if e["source"] == "social"][0]["payload"]
    assert [d["reason"] for d in out["dropped"]] == ["utterance bid without an action", "more than 4 bids"]
    assert [e["payload"]["content"] for e in events_of(bm, "bid") if e["source"] == "social"] == ["one", "two", "three", "four"]
    loop.close()
    bm.close()


def test_exactness_formula():
    assert exactness([0.5], [0.9]) == 0.0
    assert exactness([0.2, 0.8], [0.2, 0.8]) == 0.0
    assert exactness([0.0, 1.0, 0.0], [0.5, 0.5, 0.5]) > 0
    assert exactness([0.5, 0.5, 0.5], [0.0, 1.0, 0.0]) < 0
    # Upper bound: from uniform to certain approaches 1.
    assert exactness([0.0, 1.0], [0.5, 0.5], tau=0.01) == pytest.approx(1.0, abs=1e-6)
    assert math.isclose(exactness([0.1, 0.9], [0.5, 0.5]), exactness([0.9, 0.1], [0.5, 0.5]))
