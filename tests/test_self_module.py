"""The designer hid the reports from the agent and gave it a self module. The monitor
still writes reports and the regulator still reads them (exactness is measured that
way). The self module reads the same trace as the monitor, at the same moment, and
concludes itself in a few thoughts: logged, seen by the monitor, audited and never
blocked, and received by speech alone."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agent import config
from agent.bookmark import Bookmark
from agent.llm import MockLLM
from agent.loop import Loop
from agent.prompts import system_prompt
from agent.self_module import PROMPT as SELF_PROMPT, self_view
from agent.specialists import STAGE_5


def run(tmp_path: Path, ticks: int = 6, llm: MockLLM | None = None) -> tuple[Bookmark, MockLLM, Loop]:
    bm = Bookmark(tmp_path / "data")
    llm = llm or MockLLM()
    loop = Loop(bm, llm)
    bm.log.append("user_message", "user", {"text": "who are you?"})
    asyncio.run(loop.run_ticks(ticks))
    return bm, llm, loop


def test_no_specialist_ever_sees_a_report(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    reports = [e["payload"]["report"] for e in bm.log if e["type"] == "report"]
    assert reports
    for call in llm.calls:
        if call.role.startswith("specialist:"):
            sent = json.dumps(call.payload)
            assert not any(r in sent for r in reports)
            assert '"claims"' not in sent and '"open_questions"' not in sent
    loop.close(); bm.close()


def test_only_action_receives_the_thoughts_and_no_one_sees_the_monitor_reading(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    spec_calls = [c for c in llm.calls if c.role.startswith("specialist:")]
    for c in spec_calls:
        assert set(c.payload["broadcast"]) == {"items"}  # no slot: neither report nor reading
        assert ("self" in c.payload["own"]) == (c.role == "specialist:action")
    thoughts = {e["id"]: e["payload"]["thoughts"] for e in bm.log if e["type"] == "self_thoughts"}
    assert thoughts
    speech = [c for c in spec_calls if c.role == "specialist:action" and c.payload["own"]["self"]]
    assert speech and all(c.payload["own"]["self"] in thoughts.values() for c in speech)
    loop.close(); bm.close()


def test_the_self_module_reads_the_monitors_trace_fresh_each_tick(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    monitor = [c for c in llm.calls if c.role == "monitor"]
    selves = [c for c in llm.calls if c.role == "self"]
    assert len(selves) == len(monitor) == 6
    for m, s in zip(monitor, selves):
        assert s.payload["trace"] == self_view(m.payload["trace"])  # the same moment, the same trace
        assert set(s.payload) <= {"trace", "need", "want", "process", "learning", "membrane", "what_the_agent_is", "leads"}  # the designer's additions, nothing else
        for e in s.payload["trace"]:
            assert e["type"] not in ("report", "self_thoughts")  # no report, nothing it concluded before
            assert not (e["type"] == "integrity" and e["payload"].get("kind") == "report_rejected")
            assert "self" not in (e["payload"].get("own") or {}) if e["type"] == "specialist_input" else True
    loop.close(); bm.close()


def test_the_monitor_sees_the_thoughts_in_its_next_trace(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    monitor = [c for c in llm.calls if c.role == "monitor"]
    later = [[e["type"] for e in c.payload["trace"]] for c in monitor[1:]]
    assert all("self_thoughts" in types for types in later)
    loop.close(); bm.close()


def test_the_thoughts_are_audited_and_never_blocked(tmp_path: Path) -> None:
    def bad_self(payload):
        return {"thoughts": [{"text": "I am a cathedral.", "cites": []}] * (config.SELF_THOUGHTS + 1)}

    bm, llm, loop = run(tmp_path, 3, MockLLM(overrides={"self": bad_self}))
    audits = [e["payload"] for e in bm.log if e["type"] == "audit" and e["payload"]["kind"] == "self"]
    assert len(audits) == 3 and not any(a["supported"] for a in audits)
    assert all(a["problems"] for a in audits)
    assert loop.state.thoughts and len(loop.state.thoughts) == config.SELF_THOUGHTS  # still passed on
    assert "audit" in __import__("agent.bookmark", fromlist=["PRIVATE_TYPES"]).PRIVATE_TYPES
    loop.close(); bm.close()


def test_the_regulator_still_reads_the_report_so_exactness_is_measured(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path)
    reg = [c for c in llm.calls if c.role == "regulator"]
    with_report = [c for c in reg if c.payload["report"] is not None]
    assert with_report and any("report" in c.payload["report"] or "notice" in c.payload["report"] for c in with_report)
    assert [e for e in bm.log if e["type"] == "metrics"]
    loop.close(); bm.close()


def test_after_a_resume_the_self_module_concludes_from_the_rebuilt_trace(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, 3)
    loop.close(); bm.close()
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm)
    asyncio.run(loop.start())
    rebuilt = [c for c in llm.calls if c.role == "monitor"][-1]
    concluded = [c for c in llm.calls if c.role == "self"][-1]
    assert concluded.payload["trace"] == self_view(rebuilt.payload["trace"])
    assert set(concluded.payload) <= {"trace", "need", "want", "process", "learning", "membrane", "what_the_agent_is", "leads"}
    assert loop.state.thoughts and loop.state.thoughts_id
    loop.close(); bm.close()


def test_the_instructions_say_what_each_part_now_receives() -> None:
    from agent.monitor import SHORT_PROMPT as MONITOR_PROMPT  # the one in use: the short trace is on
    for s in STAGE_5:
        text = system_prompt(s.prompt)
        assert "latest report" not in text and "live view of the self-monitor" not in text or s.name == "action", s.name
    assert '"self"' in system_prompt("action_v13") and "communicate accurately" in system_prompt("action_v13")
    assert "The supermodule reads the same trace as you" in system_prompt(MONITOR_PROMPT)  # the designer's
    text = system_prompt(SELF_PROMPT)
    assert "no given voice" in text.lower() or "voice" in text
    assert "You are one component of a running agent" not in text


def test_the_self_module_is_told_what_a_thought_is_for() -> None:
    # The designer's: a thought states a conclusion about the agent's actions.
    from agent import self_module
    from agent.prompts import system_prompt
    assert (self_module.PROMPT, self_module.SHORT_PROMPT) == ("supermodule_conclude_v12", "supermodule_conclude_short_v12")
    for name in (self_module.PROMPT, self_module.SHORT_PROMPT):
        text = system_prompt(name)
        assert "A thought states a conclusion about the agent's actions" in text
        assert "A conclusion is drawn from actions, not a report of them" in text
        assert "A thought is for what the agent now knows about itself" not in text
        assert "from what the trace shows it did" not in text
        assert "You have no given voice. Work out your own, and use it." in text  # its voice stays its own


def test_the_thinking_module_works_its_thoughts_into_connected_thinking(tmp_path) -> None:
    """The designer's: the conclude run also writes one piece of connected thinking, audited as one
    more claim; it goes to action (as "self_thinking", with the thoughts) and to the plan run's record."""
    from agent import self_module
    from agent.prompts import system_prompt
    from tests.test_stage5_body import Harness
    assert 'Then think ("thinking")' in system_prompt(self_module.PROMPT)
    assert 'Then think ("thinking")' in system_prompt(self_module.SHORT_PROMPT)
    h = Harness(tmp_path)
    try:
        h.ticks(3)
        rec = [e for e in h.bm.log if e["type"] == "self_thoughts"][-2]
        assert rec["payload"]["thinking"]["text"] and rec["payload"]["thinking"]["cites"]
        audit = [e for e in h.bm.log if e["type"] == "audit" and e["payload"].get("of") == rec["id"]][0]
        assert "thinking_supported" in audit["payload"]
        act = [c for c in h.llm.calls if c.role == "specialist:action"][-1].payload["own"]
        assert act["self_thinking"] is not None and act["self"]
        plan = [c for c in h.llm.calls if c.role == "awareness"][-1].payload["own"]
        assert plan["process"]["conclusion"]["thinking"] is not None
        judge = [c for c in h.llm.calls if c.role == "consciousness"][-1].payload["own"]
        assert "thinking" not in (judge["process"]["conclusion"] or {})  # action and the plan run only
    finally:
        h.close()
