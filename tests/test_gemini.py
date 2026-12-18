"""The Gemini option (`--models gemini`), without network or a key.

The google-genai SDK runs for real against a fake HTTP transport, so these
tests check the request Google's Interactions API would actually receive.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from google import genai
from google.genai import types

from agent import config
from agent.__main__ import main
from agent.bookmark import PRIVATE_TYPES
from agent.chat import ChatHub, Commands
from agent.llm import (DEFAULT_BEHAVIOURS, GeminiLLM, LLMError, MissingAPIKey, Pacer, RateLimited,
                       load_api_key)
from agent.loop import Runner
from agent.prompts import PROMPTS
from agent.schemas import RegulatorOut, SpecialistOut


_SUPER_ROLES = {"supermodule_plan": "awareness", "supermodule_judge": "consciousness", "supermodule_conclude": "self",
                "supermodule_conclude_short": "self", "knowledge": "knowledge"}  # the designer's supermodule and measure


def role_of(body: dict[str, Any]) -> str:
    for name in PROMPTS:
        if PROMPTS[name] in body["system_instruction"]:
            if name.startswith("utterance_audit"):
                return "auditor"
            role = name.rsplit("_", 1)[0]
            role = _SUPER_ROLES.get(role, role)
            return role if role in ("knowledge", "speech_filter", "regulator", "monitor", "verifier", "self", "modeler", "awareness", "consciousness") else "specialist:" + role
    raise AssertionError("unknown system prompt")


class FakeGemini:
    """Answers like the Interactions API: the mock component's output as JSON
    text in a model_output step, with usage. Records every request body."""

    def __init__(self, *, status: str = "completed", text: str | None = None, code: int = 200,
                 tokens: int = 100) -> None:
        self.requests: list[dict[str, Any]] = []
        self.status, self.text, self.code, self.tokens = status, text, code, tokens

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if self.code != 200:
            return httpx.Response(self.code, json={"error": {"code": self.code, "status": "RESOURCE_EXHAUSTED",
                                                             "message": "quota"}})
        payload = json.loads(body["input"].split("\n\n", 1)[1])
        text = self.text if self.text is not None else json.dumps(DEFAULT_BEHAVIOURS[role_of(body)](payload))
        return httpx.Response(200, json={
            "id": "int_test", "status": self.status,
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": text}]}],
            "usage": {"total_input_tokens": self.tokens, "total_output_tokens": self.tokens // 4,
                      "total_thought_tokens": self.tokens // 10},
        })


@pytest.fixture(autouse=True)
def no_real_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests run many calls at once; pacing is tested on its own, on a virtual clock."""
    monkeypatch.setattr(config, "GEMINI_CALLS_PER_MINUTE", None)
    monkeypatch.setattr(config, "GEMINI_RATE_WAIT_SECONDS", 0.0)
    monkeypatch.setattr(config, "GEMINI_OVERLOAD_WAIT_SECONDS", 0.0)


class VirtualTime:
    def __init__(self) -> None:
        self.now, self.slept = 0.0, []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def client_for(api: FakeGemini, key: str = "g-test") -> genai.Client:
    return genai.Client(api_key=key, http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=1),
        httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(api))))


def test_the_gemini_key_comes_from_the_env_file_not_the_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "from-the-shell")
    env = tmp_path / ".env"
    with pytest.raises(MissingAPIKey, match="GEMINI_API_KEY"):
        load_api_key(env, name="GEMINI_API_KEY")
    env.write_text("ANTHROPIC_API_KEY=a\nGEMINI_API_KEY=from-the-file\n")
    assert load_api_key(env, name="GEMINI_API_KEY") == "from-the-file"


async def test_each_role_gets_its_model_schema_prompt_and_no_stored_copy() -> None:
    api = FakeGemini()
    llm = GeminiLLM(client=client_for(api, key="g-secret"))
    await llm.call("specialist:social", "social_v2", {"broadcast": {"items": [], "slot": None}, "own": {"present": ["user"], "recent": []}}, SpecialistOut)
    await llm.call("regulator", "regulator_v2", {"bids": [], "report": None}, RegulatorOut)
    spec, reg = (r["body"] for r in api.requests)
    assert api.requests[0]["headers"]["x-goog-api-key"] == "g-secret"
    assert api.requests[0]["url"].endswith("/interactions")
    assert spec["model"] == config.GEMINI_SPECIALIST_MODEL and reg["model"] == config.GEMINI_REGULATOR_MODEL
    assert spec["generation_config"].get("thinking_level") == config.GEMINI_SPECIALIST_THINKING
    assert "thinking_level" not in reg["generation_config"]
    assert spec["store"] is False and reg["store"] is False
    assert PROMPTS["social_v2"] in spec["system_instruction"]
    assert spec["response_format"]["mime_type"] == "application/json"
    assert spec["response_format"]["schema"] == SpecialistOut.model_json_schema()


async def test_the_reply_is_validated_and_thinking_counts_as_output() -> None:
    res = await GeminiLLM(client=client_for(FakeGemini(tokens=1000))).call(
        "regulator", "regulator_v2", {"bids": [], "report": None}, RegulatorOut)
    assert isinstance(res.output, RegulatorOut)
    assert (res.usage.input_tokens, res.usage.output_tokens) == (1000, 250 + 100)


@pytest.mark.parametrize("api", [FakeGemini(status="incomplete"), FakeGemini(text='{"scores": "nope"}'),
                                 FakeGemini(text="")])
async def test_no_usable_output_raises(api: FakeGemini) -> None:
    with pytest.raises(LLMError):
        await GeminiLLM(client=client_for(api)).call("regulator", "regulator_v2",
                                                     {"bids": [], "report": None}, RegulatorOut)


async def test_a_usage_limit_is_a_rate_limit_error() -> None:
    with pytest.raises(RateLimited, match="usage limit"):
        await GeminiLLM(client=client_for(FakeGemini(code=429))).call(
            "regulator", "regulator_v2", {"bids": []}, RegulatorOut)


async def test_the_agent_runs_on_gemini_and_the_log_says_so(data_dir: Path) -> None:
    api = FakeGemini(tokens=1000)
    hub = ChatHub()
    runner = Runner(data_dir, GeminiLLM(client=client_for(api)), hub, idle_seconds=30)
    cmd = Commands(runner, hub)
    await runner.start()
    try:
        n = len([e for e in runner.bookmark.log if e["type"] == "tick_end"])
        await cmd.handle("hello")
        while len([e for e in runner.bookmark.log if e["type"] == "tick_end"]) == n:
            await asyncio.sleep(0.02)
        log = list(runner.bookmark.log)
        assert {r["body"]["model"] for r in api.requests} == {config.GEMINI_SPECIALIST_MODEL,
                                                               config.GEMINI_MONITOR_MODEL}
        models = [e for e in log if e["type"] == "models"]
        assert models and models[0]["payload"]["provider"] == "gemini"
        assert models[0]["payload"]["models"]["monitor"] == config.GEMINI_MONITOR_MODEL
        assert "models" in PRIVATE_TYPES  # recorded for the designer, outside the agent's trace
        assert len([e for e in log if e["type"] == "usage"]) == len(api.requests)
        assert any(e.text for e in hub.entries if e.speaker == "agent")
        assert runner.bookmark.log.verify().ok
    finally:
        await runner.close()


async def test_hitting_the_free_limit_pauses_the_agent_and_says_so(data_dir: Path) -> None:
    hub = ChatHub()
    runner = Runner(data_dir, GeminiLLM(client=client_for(FakeGemini(code=429))), hub, idle_seconds=30)
    await runner.start()
    try:
        assert not runner.running
        assert any("usage limit" in e.text and "paused" in e.text for e in hub.entries)
    finally:
        await runner.close()


def test_without_a_gemini_key_it_says_which_key_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=only-claude\n")
    assert main(["--models", "gemini", "--data", str(tmp_path / "data")]) == 4
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_claude_stays_the_default() -> None:
    from agent.__main__ import parse
    assert parse([]).models == "claude"
    assert parse(["--models", "gemini"]).models == "gemini"


async def test_an_overloaded_model_is_retried_then_named(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.llm import Overloaded
    api = FakeGemini(code=503)
    client = genai.Client(api_key="g", http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=3, initial_delay=0.01, max_delay=0.02,
                                             http_status_codes=[503]),
        httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(api))))
    with pytest.raises(Overloaded, match="overloaded"):
        await GeminiLLM(client=client).call("monitor", "monitor_v2", {"trace": []}, RegulatorOut)
    assert len(api.requests) == 3


def test_a_usage_limit_is_not_retried_but_an_overload_is() -> None:
    llm = GeminiLLM(api_key="g")
    retry = llm.client._api_client._http_options.retry_options
    assert retry.attempts == config.GEMINI_ATTEMPTS
    assert 503 in retry.http_status_codes and 429 not in retry.http_status_codes


async def test_the_processors_setting_reaches_every_gemini_call() -> None:
    api = FakeGemini()
    llm = GeminiLLM(client=client_for(api))
    llm.tuning = lambda: {"level": "minimal", "max_tokens": 700}
    await llm.call("specialist:social", "social_v2", {"broadcast": {"items": [], "slot": None}, "own": {"present": ["user"], "recent": []}}, SpecialistOut)
    await llm.call("regulator", "regulator_v2", {"bids": [], "report": None}, RegulatorOut)
    spec, reg = (r["body"] for r in api.requests)
    assert spec["model"] == config.GEMINI_SPECIALIST_MODEL  # the model never changes
    assert spec["generation_config"]["thinking_level"] == "minimal"
    assert spec["generation_config"]["max_output_tokens"] == 700
    assert reg["model"] == config.GEMINI_REGULATOR_MODEL
    assert reg["generation_config"]["thinking_level"] == "minimal"
    assert reg["generation_config"]["max_output_tokens"] == int(config.REGULATOR_MAX_TOKENS * 700 / config.SPECIALIST_MAX_TOKENS)


async def test_a_model_without_minimal_thinks_at_low_on_the_lowest_step(monkeypatch) -> None:
    """gemini-3.8-flash refuses "minimal" (a 400), so the processor's lowest step runs it at
    "low"; the light model keeps "minimal"."""
    from agent.monitor import PROMPT as MONITOR_PROMPT
    from agent.schemas import MonitorOut
    api = FakeGemini()
    llm = GeminiLLM(client=client_for(api))
    monkeypatch.setattr(config, "GEMINI_MONITOR_MODEL", "gemini-3.8-flash")
    llm.tuning = lambda: {"level": "minimal", "max_tokens": 512}
    await llm.call("monitor", MONITOR_PROMPT, {"trace": []}, MonitorOut)
    await llm.call("specialist:social", "social_v2", {"broadcast": {"items": [], "slot": None}, "own": {"present": ["user"], "recent": []}}, SpecialistOut)
    mon, spec = (r["body"] for r in api.requests)
    assert mon["model"] in config.GEMINI_MODELS_WITHOUT_MINIMAL
    assert mon["generation_config"]["thinking_level"] == "low"
    assert spec["generation_config"]["thinking_level"] == "minimal"


def test_every_role_runs_on_the_light_model() -> None:
    """The designer's choice: the monitor, the self module and the central modeler too."""
    assert (config.GEMINI_MONITOR_MODEL == config.GEMINI_SELF_MODEL == config.GEMINI_MODELER_MODEL
            == config.GEMINI_SPECIALIST_MODEL == "gemini-3.5-flash-lite")


async def test_calls_are_paced_within_the_minutes_allowance() -> None:
    vt = VirtualTime()
    pacer = Pacer(vt.clock, vt.sleep)
    for _ in range(10):
        assert await pacer.wait(10) == 0.0  # the first ten start at once
    vt.now = 20.0
    waited = await pacer.wait(10)  # the eleventh waits until the first is a minute old
    assert 40.0 <= waited <= 40.1 and vt.now >= 60.0
    assert await pacer.wait(None) == 0.0  # None: no pacing


class RefusingFirst(FakeGemini):
    def __init__(self, refusals: int) -> None:
        super().__init__()
        self.refusals = refusals

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.refusals:
            self.refusals -= 1
            self.requests.append({"body": json.loads(request.content)})
            return httpx.Response(429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                       "message": "quota"}})
        return super().__call__(request)


async def test_a_refused_call_waits_for_the_limit_and_tries_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "GEMINI_CALLS_PER_MINUTE", 10)
    monkeypatch.setattr(config, "GEMINI_RATE_WAIT_SECONDS", 30.0)
    api, vt = RefusingFirst(refusals=1), VirtualTime()
    llm = GeminiLLM(client=client_for(api))
    llm.pacer = Pacer(vt.clock, vt.sleep)
    res = await llm.call("regulator", "regulator_v2", {"bids": [], "report": None}, RegulatorOut)
    assert isinstance(res.output, RegulatorOut) and len(api.requests) == 2
    assert vt.slept == [config.GEMINI_RATE_RETRY_SECONDS]


async def test_a_limit_that_does_not_free_up_still_pauses_and_says_probably_daily(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "GEMINI_RATE_WAIT_SECONDS", 30.0)
    vt = VirtualTime()
    llm = GeminiLLM(client=client_for(FakeGemini(code=429)))
    llm.pacer = Pacer(vt.clock, vt.sleep)
    with pytest.raises(RateLimited, match="after waiting 30 seconds, so probably the daily limit"):
        await llm.call("regulator", "regulator_v2", {"bids": []}, RegulatorOut)
    assert sum(vt.slept) == 30.0


def test_pacing_is_on_and_its_waits_fit_inside_the_watchdog() -> None:
    import importlib

    import agent.config as fresh
    fresh = importlib.reload(fresh)  # the module's own values, not this file's fixture
    try:
        assert fresh.GEMINI_CALLS_PER_MINUTE == 10
        # back-to-back ticks of 15 calls at 10 a minute take about 90 s, plus the refusal wait
        assert 90 + fresh.GEMINI_RATE_WAIT_SECONDS < fresh.WATCHDOG_SECONDS
    finally:
        importlib.reload(fresh)


def test_on_gemini_the_daily_budget_is_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    async def fake_amain(args: Any, llm: Any) -> None:
        seen["max"] = args.max_tokens_per_day

    import agent.__main__ as entry
    (tmp_path / ".env").write_text("GEMINI_API_KEY=g-test\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(entry, "amain", fake_amain)
    assert main(["--models", "gemini", "--data", str(tmp_path / "data")]) == 0
    assert seen["max"] == config.GEMINI_MAX_TOKENS_PER_DAY > config.MAX_TOKENS_PER_DAY


class OverloadedFirst(FakeGemini):
    """Google overloaded for the first few calls, then answering."""

    def __init__(self, busy: int) -> None:
        super().__init__()
        self.busy = busy

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.busy:
            self.busy -= 1
            self.requests.append({"body": json.loads(request.content)})
            return httpx.Response(503, json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}})
        return super().__call__(request)


async def test_an_overload_is_waited_out_before_the_agent_pauses(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """The designer's: after the client's own tries, keep trying every 30 s for up to 5 minutes."""
    monkeypatch.setattr(config, "GEMINI_OVERLOAD_WAIT_SECONDS", 300.0)
    api, vt = OverloadedFirst(busy=3), VirtualTime()
    llm = GeminiLLM(client=client_for(api))
    llm.pacer = Pacer(vt.clock, vt.sleep)
    res = await llm.call("regulator", "regulator_v2", {"bids": [], "report": None}, RegulatorOut)
    assert isinstance(res.output, RegulatorOut) and len(api.requests) == 4
    assert vt.slept == [config.GEMINI_OVERLOAD_RETRY_SECONDS] * 3
    assert "is busy (HTTP 503); trying again in 30 s" in capsys.readouterr().err


async def test_an_overload_that_lasts_still_pauses_and_says_how_long_it_waited(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.llm import Overloaded
    monkeypatch.setattr(config, "GEMINI_OVERLOAD_WAIT_SECONDS", 300.0)
    vt = VirtualTime()
    llm = GeminiLLM(client=client_for(FakeGemini(code=503)))
    llm.pacer = Pacer(vt.clock, vt.sleep)
    with pytest.raises(Overloaded, match="5 minutes of waiting"):
        await llm.call("regulator", "regulator_v2", {"bids": []}, RegulatorOut)
    assert sum(vt.slept) == 300.0


def test_a_usage_limit_is_not_waited_out_as_an_overload() -> None:
    from agent.llm import OVERLOAD_CODES
    assert 429 not in OVERLOAD_CODES and 503 in OVERLOAD_CODES
