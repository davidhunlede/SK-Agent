"""The designer's changes after stage 7: no bottleneck, design first, past reports
for the monitor, and the agent's words about itself in its report."""
from __future__ import annotations

import asyncio
from typing import Any

from agent import config
from agent.bookmark import Bookmark
from agent.llm import MockLLM, mock_regulator
from agent.loop import Loop
from agent.prompts import system_prompt


def design_bid(payload: dict[str, Any]) -> dict[str, Any]:
    return {"bids": [{"kind": "design", "content": "grow self_meter", "cites": [],
                      "action": {"verb": "grow", "args": {"part": "self_meter", "params": [], "reason": "time"}}}]}


def say_bid(payload: dict[str, Any]) -> dict[str, Any]:
    return {"bids": [{"kind": "utterance", "content": "hi", "cites": [],
                      "action": {"verb": "say", "args": {"to": "user", "text": "hi"}}}]}


def design_last(payload: dict[str, Any]) -> dict[str, Any]:
    out = mock_regulator(payload)
    kinds = {b["id"]: b["kind"] for b in payload["bids"]}
    for s in out["scores"]:
        s["priority"] = 0.0 if kinds[s["bid_id"]] == "design" else 0.9
    return out


def test_every_bid_is_admitted_by_default(tmp_path) -> None:
    assert config.K is None and config.MAX_BIDS_PER_SPECIALIST == 4
    bm = Bookmark(tmp_path / "data")
    loop = Loop(bm, MockLLM())
    asyncio.run(loop.run_ticks(3))
    for t in (1, 2, 3):
        bids = [e["payload"]["id"] for e in bm.log if e["type"] == "bid" and e["tick"] == t
                and e["payload"]["kind"] != "design"]  # designs go to the central modeler
        adm = [e for e in bm.log if e["type"] == "admission" and e["tick"] == t][0]["payload"]
        assert sorted(adm["admitted"]) == sorted(bids)
    loop.close()
    bm.close()


def test_a_proposal_goes_to_the_central_modeler_not_the_regulator(tmp_path) -> None:
    from agent.specialists import MORPHOLOGY, ACTION
    import dataclasses
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM(overrides={"specialist:morphology": design_bid, "specialist:action": say_bid})
    loop = Loop(bm, llm, specialists=(ACTION, dataclasses.replace(MORPHOLOGY, every=1)))
    asyncio.run(loop.run_ticks(2))
    scored = {s["bid_id"] for e in bm.log if e["type"] == "regulator_scores" for s in e["payload"]["scores"]}
    proposals = [e["payload"]["id"] for e in bm.log if e["type"] == "bid" and e["source"] == "morphology"]
    assert proposals and not scored & set(proposals)
    modeler = [e for e in bm.log if e["type"] == "modeler" and e["tick"] == 2][0]
    assert modeler["source"] == "central_modeler" and modeler["payload"]["decision"]["verb"] == "grow"
    inputs = [e for e in bm.log if e["type"] == "specialist_input" and e["payload"]["specialist"] == "central_modeler"]
    own = inputs[-1]["payload"]["own"]
    assert own["membrane"] == config.MEMBRANE and own["proposals"] and "palette" in own["architecture"]
    assert [m.role for m in llm.calls if m.role == "modeler"]
    assert [e["payload"]["change"]["part"] for e in bm.log if e["type"] == "body"] == ["self_meter"]
    decided = [e["payload"] for e in bm.log if e["type"] == "bid" and e["source"] == "central_modeler"]
    assert decided and decided[-1]["kind"] == "design"
    audits = [e["payload"] for e in bm.log if e["type"] == "audit" and e["payload"].get("kind") == "modeler"]
    assert audits and audits[-1]["of"] == modeler["id"]
    loop.close()
    bm.close()


def test_the_modelers_decision_is_built_before_the_reply_is_spoken(tmp_path) -> None:
    from agent.specialists import MORPHOLOGY, ACTION
    import dataclasses
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM(overrides={"specialist:morphology": design_bid, "specialist:action": say_bid})
    loop = Loop(bm, llm, specialists=(ACTION, dataclasses.replace(MORPHOLOGY, every=1)))
    loop.integrity.gate.register("say", lambda args: "said")
    asyncio.run(loop.run_ticks(2))
    # a new bookmark: effectors are on from the first tick (the designer's), so tick 1 grows
    steps = [e["type"] if e["type"] != "effector" else e["payload"]["verb"] for e in bm.log if e["tick"] == 1]
    assert steps.index("modeler") < steps.index("token") < steps.index("grow") < steps.index("body") < steps.index("say")
    loop.close()
    bm.close()


def test_the_monitor_sees_its_own_past_reports_that_stood(tmp_path) -> None:
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM()
    loop = Loop(bm, llm)
    asyncio.run(loop.run_ticks(8))
    calls = [c for c in llm.calls if c.role == "monitor"]
    accepted = [e for e in bm.log if e["type"] == "report" and e["payload"]["status"] == "accepted"]
    last_call = calls[-1].payload["past_reports"]
    before = [e for e in accepted if e["tick"] < 8][-config.MONITOR_PAST_REPORTS:]
    assert [p["event"] for p in last_call] == [e["id"] for e in before]
    assert calls[0].payload["past_reports"] == []  # nothing before the first report
    loop.close()
    bm.close()


def test_a_rejected_report_is_not_among_the_past_reports(tmp_path) -> None:
    bm = Bookmark(tmp_path / "data")
    llm = MockLLM(overrides={"verifier": lambda p: {"claims": [{"index": i, "supported": False, "why": "x"}
                                                           for i in range(len(p["claims"]))],
                                                "text_within_claims": True, "why": "x"}})
    loop = Loop(bm, llm)
    asyncio.run(loop.run_ticks(3))
    assert all(c.payload["past_reports"] == [] for c in llm.calls if c.role == "monitor")
    loop.close()
    bm.close()


def test_the_monitor_is_told_to_account_for_what_the_agent_says_about_itself() -> None:
    text = system_prompt("monitor_v5")
    assert "past_reports" in text and "quote what it said and cite the utterance" in text
    assert "no given voice" in text


def test_the_prompts_restate_the_membrane_as_config_has_it() -> None:
    """The designer's membrane is given word for word in the input; the live prompts that
    restate its condition say the same."""
    from agent import config
    from agent.modeler import PROMPT
    from agent.prompts import system_prompt
    from agent.specialists import MORPHOLOGY
    condition = "survives only if " + config.MEMBRANE.split("survives only if ", 1)[1]
    for name in (PROMPT, MORPHOLOGY.prompt):
        text = system_prompt(name)
        assert condition in text, name
        assert "to manage its own internal processes." not in text.split("membrane surrounds the body")[1][:300], name


def test_the_modelers_job_follows_the_membrane() -> None:
    """The designer's: the central modeler keeps the body improving, its reach into the world
    growing and its understanding of itself expanding, and analyses the body by those three."""
    from agent.modeler import PROMPT
    from agent.prompts import system_prompt
    text = system_prompt(PROMPT)
    assert "You keep the body improving" in text
    assert ("whether the body is improving, whether its capacity to interact with the world is growing, and "
            "whether its understanding of itself is expanding") in text
    assert "internal processes" not in text and "exactness" not in text


def test_morphologys_job_follows_the_membrane() -> None:
    """The designer's: morphology designs the body to keep it improving, its reach into the world
    growing and its understanding of itself expanding, and says which each proposal serves."""
    from agent.prompts import system_prompt
    from agent.specialists import MORPHOLOGY
    text = system_prompt(MORPHOLOGY.prompt)
    assert "You design the body so that it keeps improving" in text
    assert "Say in each reason which of the three it serves" in text
    assert "to prune, to tune, to grow or to invent" in text


def test_the_regulator_scores_need_and_want_under_the_membrane(tmp_path) -> None:
    """The designer's: the regulator gets the membrane word for word, and is told the need is its
    understanding of itself expanding and the want its capacity to interact with the world growing.
    Priority still means the need and the want (invariant 7)."""
    from agent import config
    from agent.prompts import system_prompt
    from agent.regulator import PROMPT, score_twice
    text = system_prompt(PROMPT)
    assert "the need is its understanding of itself expanding, the want its capacity to interact" in text
    assert "A bid's priority means two things, in a set proportion" in text
    llm = MockLLM()
    asyncio.run(score_twice(llm, [], None))
    regs = [c for c in llm.calls if c.role == "regulator"]
    assert len(regs) == 2 and all(c.payload["membrane"] == config.MEMBRANE for c in regs)


def test_the_supermodule_runs_follow_the_membrane(tmp_path) -> None:
    """The designer's: each of the supermodule's three runs gets the membrane word for word; the plan
    aims at its three aims, the judge keeps need and want verdicts under it, the conclusion is how the
    agent's understanding of itself expands. The gate is unchanged (invariant 8)."""
    from agent import awareness, config, consciousness, self_module
    from agent.prompts import system_prompt
    tail = "survives only if " + config.MEMBRANE.split("survives only if ", 1)[1]
    for name in (awareness.PROMPT, consciousness.PROMPT, self_module.PROMPT, self_module.SHORT_PROMPT):
        assert tail in system_prompt(name), name
        assert 'given word for word in your input as "membrane"' in system_prompt(name)
    assert "plan, in steps, how to use them so that the body keeps improving" in system_prompt(awareness.PROMPT)
    judge = system_prompt(consciousness.PROMPT)
    assert "the need is the agent's understanding of itself expanding, and the want its capacity" in judge
    assert "whether it serves the need, the want, both, or neither" in judge
    assert "Your conclusion is how the agent's understanding of itself expands" in system_prompt(self_module.PROMPT)
    llm = MockLLM()
    asyncio.run(self_module.conclude(llm, []))
    assert llm.calls[-1].payload["membrane"] == config.MEMBRANE


def test_morphology_knows_the_bodys_code_and_the_modeler_does_not(tmp_path) -> None:
    """The designer's: morphology is given body.py and invention.py in full, read from disk each
    tick; the central modeler is not."""
    from pathlib import Path
    import agent
    from agent import config
    from agent.prompts import system_prompt
    from agent.specialists import MORPHOLOGY
    assert '"code" in your input is the current source' in system_prompt(MORPHOLOGY.prompt)
    from tests.test_stage5_body import Harness
    h = Harness(tmp_path)
    h.ticks(1)
    morph = [c for c in h.llm.calls if c.role == "specialist:morphology"]
    here = Path(agent.__file__).parent
    assert morph and morph[-1].payload["own"]["code"] == {
        n: (here / n).read_text(encoding="utf-8") for n in config.MORPHOLOGY_CODE_FILES}
    assert all("code" not in (c.payload.get("own") or c.payload) for c in h.llm.calls if c.role == "modeler")
