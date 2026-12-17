"""The designer's speech filter (invariant 11, now enforced): before speech acts, what the
agent would say is checked sentence by sentence, and what can't be shown true is cut. And the
designer's signs of learning, given to every run of the supermodule."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent import config
from agent.bookmark import PRIVATE_TYPES
from agent.integrity import SPEECH_FILTER_PROMPT, sentences
from agent.prompts import system_prompt
from agent.supermodule import learning
from tests.test_consciousness import of, run, say


def replying(*texts: str):
    """An action that replies with each text in turn, citing the message heard (so the
    chat floor admits it), and says nothing once they run out."""
    queue = list(texts)

    def action(payload: dict[str, Any]) -> dict[str, Any]:
        heard = payload["own"].get("heard") or []
        if not queue or not heard:
            return {"bids": []}
        return {"bids": [say(queue.pop(0), [heard[-1]["event"]])]}
    return action


def speaking(text: str):
    """An action that says the text every tick, citing nothing."""
    return lambda payload: {"bids": [say(text, [])]}


def test_an_untrue_sentence_is_cut_and_the_rest_is_said(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, **{"specialist:action": replying("Hello there. I UNTRUE have a body of glass. Ask me more.")})
    said = [e["payload"]["text"] for e in of(bm, "utterance")]
    assert said == ["Hello there. Ask me more."]
    audit = [e["payload"] for e in of(bm, "audit") if e["payload"]["kind"] == "utterance"][-1]
    assert audit["filtered"] and audit["cut"] == [2] and "glass" in audit["original"]  # the original, for the designer
    assert audit["verdict"] == "unsupported" and audit["self_unsupported"] == 1
    seen = of(bm, "speech_filter")[-1]["payload"]
    assert seen == {"of": audit["of"], "sentences": 3, "cut": 1, "said": True, "notice": False}
    assert "speech_filter" not in PRIVATE_TYPES and "audit" in PRIVATE_TYPES  # the agent sees how much, never what
    loop.close(); bm.close()


def test_it_is_checked_before_the_token_and_the_token_holds_what_is_said(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, **{"specialist:action": replying("Hi. UNTRUE claim.")})
    t = of(bm, "speech_filter")[-1]["tick"]
    order = [e["type"] for e in bm.log if e["tick"] == t]
    assert order.index("report") < order.index("speech_filter") < order.index("token") < order.index("utterance")
    assert [c for c in llm.calls if c.role == "speech_filter"][-1].prompt == SPEECH_FILTER_PROMPT
    assert not [a for a in of(bm, "audit") if a["payload"].get("version") == 6]  # no audit after the fact
    loop.close(); bm.close()


def test_a_reply_cut_to_nothing_says_the_notice(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, **{"specialist:action": replying("I am UNTRUE made of light.")})
    assert [e["payload"]["text"] for e in of(bm, "utterance")] == [config.SPEECH_FILTER_NOTICE]
    seen = of(bm, "speech_filter")[-1]["payload"]
    assert seen["notice"] and not seen["said"] and seen["cut"] == 1
    loop.close(); bm.close()


def test_other_speech_cut_to_nothing_is_not_said(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, message=None, **{"specialist:action": speaking("UNTRUE: I run on the moon.")})
    assert not of(bm, "utterance")
    filtered = of(bm, "speech_filter")
    assert filtered and all(not e["payload"]["said"] and not e["payload"]["notice"] for e in filtered)
    token_bids = {b for e in of(bm, "token") for b in e["payload"]["bids"]}
    assert not token_bids & {e["payload"]["of"] for e in filtered}  # never listed, never done
    loop.close(); bm.close()


def test_self_claims_are_checked_against_the_verified_report_and_the_thoughts(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, **{"specialist:action": replying("Hello.")})
    payload = [c for c in llm.calls if c.role == "speech_filter"][-1].payload
    assert payload["sentences"] == [{"n": 1, "text": "Hello."}]
    t = of(bm, "speech_filter")[-1]["tick"]
    report = [e for e in of(bm, "report") if e["payload"]["status"] == "accepted" and e["tick"] == t][-1]
    assert payload["self_knowledge"]["report"]["event"] == report["id"]
    assert "self_thoughts" in payload["self_knowledge"] and "world_knowledge" in payload
    words = system_prompt(SPEECH_FILTER_PROMPT)
    assert "will be cut" in words and "verified" in words
    loop.close(); bm.close()


def test_it_can_be_turned_off(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "SPEECH_FILTER", False)
    bm, llm, loop = run(tmp_path, **{"specialist:action": replying("Hello. UNTRUE claim.")})
    assert [e["payload"]["text"] for e in of(bm, "utterance")] == ["Hello. UNTRUE claim."]
    assert not of(bm, "speech_filter") and not [c for c in llm.calls if c.role == "speech_filter"]
    loop.close(); bm.close()


def test_sentences_split_at_their_ends() -> None:
    assert sentences("One. Two? Three!  Four") == ["One.", "Two?", "Three!", "Four"]
    assert sentences("") == []


# --- the signs of its learning (the designer's) ----------------------------------------------

def note(self_text: str):
    def action(payload: dict[str, Any]) -> dict[str, Any]:
        return {"bids": [{"kind": "action", "content": "note", "cites": [],
                          "action": {"verb": "write_note", "args": {"self": self_text, "world": "The user is here."}}}]}
    return action


def test_every_run_sees_the_signs_of_its_learning_and_may_cite_them(tmp_path: Path) -> None:
    bm, llm, loop = run(tmp_path, ticks=5, **{"specialist:action": note("I can write. I can read.")})
    signs = learning(bm.log)
    assert signs["knowledge"]["knows_of_itself"] == 2 and signs["last_credit"] is not None
    assert signs["world_proportion"] is not None
    for role in ("awareness", "consciousness"):
        last = [c for c in llm.calls if c.role == role][-1].payload["own"]["learning"]
        assert last["knowledge"]["event"] == signs["knowledge"]["event"]
    concluded = [c for c in llm.calls if c.role == "self"][-1].payload
    assert concluded["learning"]["knowledge"]["event"] == signs["knowledge"]["event"]
    # the knowledge check may draw on them too
    assert "its_learning" in [c for c in llm.calls if c.role == "knowledge"][-1].payload
    # the regulator never sees them, and the monitor's trace leaves the private events out
    for c in llm.calls:
        if c.role in ("regulator", "monitor"):
            assert "learning" not in c.payload and "knows_of_itself" not in json.dumps(c.payload)
    # Like every input, the supermodule's are logged whole and, under the short trace, reach the
    # monitor listed by name only.
    assert config.SHORT_TRACE
    loop.close(); bm.close()


def test_a_thought_citing_a_sign_is_within_what_it_was_given(tmp_path: Path) -> None:
    def cite_sign(payload: dict[str, Any]) -> dict[str, Any]:
        sign = (payload.get("learning") or {}).get("knowledge")
        cites = [sign["event"]] if sign else [payload["trace"][0]["id"]]
        return {"thoughts": [{"text": "It knows some of itself.", "cites": cites}] * config.SELF_THOUGHTS}
    bm, llm, loop = run(tmp_path, ticks=5, self=cite_sign, **{"specialist:action": note("I can write.")})
    last = [e["payload"] for e in of(bm, "audit") if e["payload"]["kind"] == "self"][-1]
    assert not any("outside what it was given" in p for p in last["problems"])
    loop.close(); bm.close()


def test_the_prompts_say_what_the_signs_are() -> None:
    from agent.awareness import PROMPT as PLAN
    from agent.consciousness import PROMPT as JUDGE
    from agent.self_module import PROMPT as CONCLUDE, SHORT_PROMPT
    for name in (PLAN, JUDGE, CONCLUDE, SHORT_PROMPT):
        words = system_prompt(name)
        assert '"learning" in your input' in words and "cite it as you cite any other event" in words
