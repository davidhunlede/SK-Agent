"""Stage 4: the Claude API client, without network or a key.

The SDK runs for real against a fake HTTP transport, so these tests check the
request the API would actually receive.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pydantic
import pytest
from anthropic import AsyncAnthropic
from anthropic.lib._parse._transform import transformed_json_schema

from agent import config
from agent.chat import ChatHub, Commands
from agent.llm import (DEFAULT_BEHAVIOURS, AnthropicLLM, LLMError, MissingAPIKey, load_api_key,
                       role_settings)
from agent.loop import Runner
from agent.prompts import ARCHITECTURE, ARCHITECTURES, PROMPTS, system_prompt
from agent.regulator import PROMPT as REGULATOR_PROMPT
from agent.monitor import PROMPT as MONITOR_PROMPT
from agent.integrity import VERIFIER_PROMPT
from agent.schemas import MonitorOut, RegulatorOut, SpecialistOut, UtteranceAuditOut, VerifierOut
from agent.specialists import STAGE_3, STAGE_5


# --- a fake API ------------------------------------------------------------------

_SUPER_ROLES = {"supermodule_plan": "awareness", "supermodule_judge": "consciousness", "supermodule_conclude": "self",
                "supermodule_conclude_short": "self", "knowledge": "knowledge"}  # the designer's supermodule and measure


def role_of(body: dict[str, Any]) -> str:
    """Which component a request came from, by its system prompt."""
    system = body["system"] if isinstance(body["system"], str) else body["system"][0]["text"]
    for name in PROMPTS:
        if PROMPTS[name] in system:
            if name.startswith("utterance_audit"):
                return "auditor"
            role = name.rsplit("_", 1)[0]
            role = _SUPER_ROLES.get(role, role)
            if role in ("knowledge", "speech_filter", "regulator", "monitor", "verifier", "self", "modeler", "awareness", "consciousness"):
                return role
            return "specialist:" + role
    raise AssertionError("unknown system prompt")


def payload_of(body: dict[str, Any]) -> dict[str, Any]:
    text = body["messages"][0]["content"]
    if isinstance(text, str):
        return json.loads(text.split("\n\n", 1)[1])
    out: dict[str, Any] = {}  # the part that rarely changes comes first, apart from the rest
    for block in text:
        for k, v in json.loads(block["text"].split("\n\n", 1)[1]).items():
            out[k] = {**out.get(k, {}), **v} if k == "own" else v
    return out


class FakeAPI:
    """Answers each request with the mock component's output, as the API would:
    a JSON text block, with usage. Records every request body."""

    def __init__(self, *, stop_reason: str = "end_turn", tokens: int = 100) -> None:
        self.requests: list[dict[str, Any]] = []
        self.stop_reason = stop_reason
        self.tokens = tokens

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append({"headers": dict(request.headers), "body": body})
        role = role_of(body)
        out = DEFAULT_BEHAVIOURS[role](payload_of(body))
        content = [] if self.stop_reason == "refusal" else [{"type": "text", "text": json.dumps(out)}]
        return httpx.Response(200, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
            "content": content, "stop_reason": self.stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": self.tokens, "output_tokens": self.tokens // 4},
        })


def client_for(api: FakeAPI, key: str = "sk-test") -> AsyncAnthropic:
    return AsyncAnthropic(api_key=key, max_retries=0,
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(api)))


# --- schemas -----------------------------------------------------------------------

def _objects(schema: Any) -> list[dict[str, Any]]:
    found = []
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            found.append(schema)
        for v in schema.values():
            found += _objects(v)
    elif isinstance(schema, list):
        for v in schema:
            found += _objects(v)
    return found


@pytest.mark.parametrize("model", [SpecialistOut, RegulatorOut, MonitorOut, VerifierOut, UtteranceAuditOut])
def test_every_output_schema_is_closed_and_has_no_empty_objects(model: type[pydantic.BaseModel]) -> None:
    schema = transformed_json_schema(pydantic.TypeAdapter(model))
    for obj in _objects(schema):
        assert obj.get("additionalProperties") is False
        assert obj.get("properties"), f"an object with no properties could only ever be empty: {obj}"


def test_the_say_action_carries_its_arguments() -> None:
    schema = transformed_json_schema(pydantic.TypeAdapter(SpecialistOut))
    action = schema["$defs"]["ActionSpec"]
    assert action["properties"]["verb"].get("enum") == ["say"] or action["properties"]["verb"].get("const") == "say"
    args = schema["$defs"]["SayArgs"]
    assert set(args["properties"]) == {"to", "text"}
    assert args["properties"]["to"]["enum"] == ["user", "guest"]


# --- prompts ------------------------------------------------------------------------

def test_every_prompt_the_components_name_exists() -> None:
    names = {s.prompt for s in STAGE_5} | {REGULATOR_PROMPT, MONITOR_PROMPT, VERIFIER_PROMPT}
    for name in names:
        assert name in PROMPTS
        # Since version 7 no component is told what the agent is.
        assert "You are one component of a running agent" not in system_prompt(name)


def test_speech_is_not_told_what_the_agent_is_and_has_no_given_voice() -> None:
    text = system_prompt("speech_v3").lower()
    for word in ("agent", "specialist", "regulator", "monitor", "tick", "need", "assistant"):
        assert word not in text, word
    assert "no given voice" in text
    assert "say" in text and "may_address" in text  # it can still do its job


def test_the_report_has_no_given_voice_and_the_old_prompts_are_kept() -> None:
    assert system_prompt("monitor_v3").startswith(ARCHITECTURES["v3"])
    assert "no given voice" in PROMPTS["monitor_v3"] and PROMPTS["monitor_v4"] == PROMPTS["monitor_v3"]
    assert PROMPTS["monitor_v3"].startswith(PROMPTS["monitor_v2"])
    assert "voice" not in PROMPTS["speech_v2"] and "voice" not in PROMPTS["monitor_v2"]


def test_the_regulator_is_told_what_priority_means() -> None:
    text = PROMPTS[REGULATOR_PROMPT]
    # The designer's: the need and the want measured by amount, the world as what its parts reach outward.
    assert "exactness" not in text and "measured by amount" in text and "world_proportion" in text
    assert "whatever its parts reach outward" in text and "Its environment is its body" in text
    assert "from the designer" in text  # the designer's messages get no special weight


def test_the_version_1_prompts_stay_as_they_were() -> None:
    from agent.prompts import ARCHITECTURE_V1, ARCHITECTURE_V2
    # Old events name the v1 prompts, so their text must still resolve unchanged.
    assert "means one thing only" in PROMPTS["regulator_v1"]
    assert system_prompt("social_v1").startswith(ARCHITECTURE_V1)
    assert "only need" in ARCHITECTURE_V1 and "only need" not in ARCHITECTURE_V2
    assert "knowledge of the world" in system_prompt("social_v2")
    for n in ("user_in", "speech", "social", "monitor", "verifier"):
        assert PROMPTS[f"{n}_v1"] == PROMPTS[f"{n}_v2"]


# --- the key ------------------------------------------------------------------------

def test_the_key_comes_from_the_env_file_not_the_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-the-shell")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token-from-the-shell")
    env = tmp_path / ".env"
    with pytest.raises(MissingAPIKey) as exc:
        load_api_key(env)
    assert "ANTHROPIC_API_KEY=" in str(exc.value) and "--mock" in str(exc.value)
    assert "export" not in str(exc.value)
    env.write_text("# a comment\nANTHROPIC_API_KEY=sk-from-the-file\n")
    assert load_api_key(env) == "sk-from-the-file"
    monkeypatch.setattr(config, "ENV_FILE", env)
    llm = AnthropicLLM()
    assert llm.client.api_key == "sk-from-the-file"
    assert llm.client.auth_token is None  # the shell's token is ignored too
    env.write_text("ANTHROPIC_API_KEY=\n")
    with pytest.raises(MissingAPIKey):
        load_api_key(env)


async def test_the_request_carries_the_key_from_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-the-shell")
    api = FakeAPI()
    llm = AnthropicLLM(client=client_for(api, key="sk-from-the-file"))
    await llm.call("specialist:personal", "personal_v1", {"broadcast": {"items": [], "slot": None}, "own": {"grown": [], "interest": "x"}}, SpecialistOut)
    headers = api.requests[0]["headers"]
    sent = headers.get("x-api-key") or headers.get("authorization", "")
    assert "sk-from-the-file" in sent and "sk-from-the-shell" not in json.dumps(headers)


# --- the requests -------------------------------------------------------------------

async def test_each_role_gets_its_model_effort_schema_and_prompt() -> None:
    api = FakeAPI()
    llm = AnthropicLLM(client=client_for(api))
    payload = {"broadcast": {"items": [], "slot": None}, "own": {"readings": [
        {"event": "e-3", "part": "user_in", "reading": {"from": "user", "text": "hello"}}]}}
    res = await llm.call("specialist:perception", "perception_v13", payload, SpecialistOut)
    assert isinstance(res.output, SpecialistOut) and res.output.bids
    assert res.usage.input_tokens == 100 and res.usage.output_tokens == 25 and res.usage.latency_ms >= 0

    body = api.requests[-1]["body"]
    assert body["model"] == "claude-haiku-5-5"
    assert body["max_tokens"] == config.SPECIALIST_MAX_TOKENS
    assert body["output_config"]["effort"] == "low"
    fmt = body["output_config"]["format"]  # effort and the schema travel together
    assert fmt["type"] == "json_schema" and "bids" in fmt["schema"]["properties"]
    assert PROMPTS["perception_v13"] in (body["system"] if isinstance(body["system"], str) else body["system"][0]["text"])
    assert payload_of(body) == payload
    for banned in ("temperature", "top_p", "top_k", "thinking"):
        assert banned not in body

    llm.tuning = lambda: {"level": "minimal", "max_tokens": 700}  # the processor's setting
    await llm.call("specialist:perception", "perception_v13", payload, SpecialistOut)
    body = api.requests[-1]["body"]
    assert body["model"] == "claude-haiku-5-5" and body["max_tokens"] == 700
    assert body["output_config"]["effort"] == "low"

    await llm.call("monitor", MONITOR_PROMPT, {"trace": []}, MonitorOut)
    body = api.requests[-1]["body"]  # the whole body takes the processor's step
    assert body["model"] == "claude-haiku-5-5" and body["output_config"]["effort"] == "low"
    assert body["max_tokens"] == int(config.MONITOR_MAX_TOKENS * 700 / config.SPECIALIST_MAX_TOKENS)

    llm.tuning = None
    await llm.call("monitor", MONITOR_PROMPT, {"trace": []}, MonitorOut)
    body = api.requests[-1]["body"]
    assert body["model"] == "claude-haiku-5-5"
    assert "effort" not in body["output_config"]  # the model's default
    assert "claims" in body["output_config"]["format"]["schema"]["properties"]


def test_role_settings_follow_config() -> None:
    assert role_settings("specialist:action").model == config.SPECIALIST_MODEL
    assert role_settings("regulator").model == config.REGULATOR_MODEL
    assert role_settings("verifier").model == config.VERIFIER_MODEL
    assert role_settings("monitor").model == config.MONITOR_MODEL
    for role in ("monitor", "self", "modeler"):  # the designer's choice: the light model
        assert role_settings(role).model == config.SPECIALIST_MODEL == "claude-haiku-5-5"
    with pytest.raises(KeyError):
        role_settings("someone else")


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
async def test_no_usable_output_raises(stop_reason: str) -> None:
    api = FakeAPI(stop_reason=stop_reason)
    if stop_reason == "max_tokens":
        api_call = api.__call__

        def truncated(request: httpx.Request) -> httpx.Response:
            resp = api_call(request)
            data = json.loads(resp.content)
            data["content"] = [{"type": "text", "text": '{"bids": [{"kind"'}]
            return httpx.Response(200, json=data)
        llm = AnthropicLLM(client=AsyncAnthropic(api_key="k", max_retries=0, http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(truncated))))
    else:
        llm = AnthropicLLM(client=client_for(api))
    with pytest.raises((LLMError, pydantic.ValidationError, ValueError)):
        await llm.call("specialist:personal", "personal_v1", {"broadcast": {"items": [], "slot": None}, "own": {"grown": [], "interest": "x"}}, SpecialistOut)


# --- the whole agent on the API client ----------------------------------------------

async def test_the_agent_runs_on_the_api_client_and_counts_real_usage(data_dir: Path) -> None:
    api = FakeAPI(tokens=1000)
    hub = ChatHub()
    runner = Runner(data_dir, AnthropicLLM(client=client_for(api)), hub, idle_seconds=30)
    cmd = Commands(runner, hub)
    await runner.start()
    try:
        n = len([e for e in runner.bookmark.log if e["type"] == "tick_end"])
        await cmd.handle("hello")
        while len([e for e in runner.bookmark.log if e["type"] == "tick_end"]) == n:
            await asyncio.sleep(0.02)
        log = list(runner.bookmark.log)
        roles = {r["body"]["model"] for r in api.requests}
        assert roles == {"claude-haiku-5-5"}  # every role on the light model
        usage = [e for e in log if e["type"] == "usage"]
        # Every request is counted, from the API's own figures.
        assert len(usage) == len(api.requests)
        assert all(e["payload"]["input_tokens"] == 1000 for e in usage)
        assert runner.bookmark.log.verify().ok
    finally:
        await runner.close()


async def test_the_budget_guard_counts_api_tokens(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeAPI(tokens=10_000)
    hub = ChatHub()
    runner = Runner(data_dir, AnthropicLLM(client=client_for(api)), hub, idle_seconds=30,
                    max_tokens_per_day=50_000)
    cmd = Commands(runner, hub)
    await runner.start()  # the start-up tick alone spends more than 50,000
    try:
        await cmd.handle("hello")
        for _ in range(500):
            if not runner.running:
                break
            await asyncio.sleep(0.01)
        assert not runner.running
        budget = [e for e in runner.bookmark.log if e["type"] == "budget"]
        assert budget and "tokens since midnight" in budget[0]["payload"]["reason"]
        assert any("Budget guard" in e.text for e in hub.entries)
    finally:
        await runner.close()


async def test_a_failed_call_pauses_the_agent_and_says_so(data_dir: Path) -> None:
    api = FakeAPI()
    hub = ChatHub()
    runner = Runner(data_dir, AnthropicLLM(client=client_for(api)), hub, idle_seconds=30)
    await runner.start()
    try:
        api.stop_reason = "refusal"
        await Commands(runner, hub).handle("hello")
        for _ in range(500):
            if not runner.running:
                break
            await asyncio.sleep(0.01)
        assert not runner.running
        assert any("A tick failed" in e.text for e in hub.entries)
        assert [e for e in runner.bookmark.log
                if e["type"] == "integrity" and e["payload"]["kind"] == "tick_aborted"]
    finally:
        await runner.close()


async def test_a_failed_report_rebuild_on_resume_pauses_instead_of_crashing(data_dir: Path) -> None:
    # First run: a few ticks on the mock, so there is a last tick to rebuild from.
    from agent.llm import MockLLM
    hub = ChatHub()
    runner = Runner(data_dir, MockLLM(), hub, idle_seconds=30)
    await runner.start()
    await runner.close()

    def overloaded(payload: dict[str, Any]) -> dict[str, Any]:
        raise LLMError("the monitor's model is overloaded")
    hub = ChatHub()
    runner = Runner(data_dir, MockLLM(overrides={"monitor": overloaded}), hub, idle_seconds=30)
    await runner.start()  # must not raise
    try:
        assert not runner.running
        assert any("Starting failed" in e.text and "/resume" in e.text for e in hub.entries)
        assert runner.bookmark.log.verify().ok
        runner.llm = MockLLM()  # the model is back
        await runner.resume()
        assert runner.running
    finally:
        await runner.close()


async def test_the_web_start_prints_why_the_agent_is_paused(data_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from agent.__main__ import run_web
    from agent.llm import MockLLM
    hub = ChatHub()
    runner = Runner(data_dir, MockLLM(), hub, idle_seconds=30)
    await runner.start()
    await runner.close()

    def broken(payload: dict[str, Any]) -> dict[str, Any]:
        raise LLMError("the monitor's model is overloaded")
    hub = ChatHub()
    runner = Runner(data_dir, MockLLM(overrides={"monitor": broken}), hub, idle_seconds=30)
    commands = Commands(runner, hub)
    task = asyncio.create_task(run_web(runner, hub, commands, 0))
    for _ in range(200):
        if runner.bookmark is not None and any(e.speaker == "machinery" for e in hub.entries):
            break
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.1)
    commands.quit_event.set()
    await task
    out = capsys.readouterr().out
    assert "could not start" in out and "overloaded" in out
