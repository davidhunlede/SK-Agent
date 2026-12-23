"""Every model call goes through here.

`AnthropicLLM` calls the Claude API (stage 4), the default. `GeminiLLM` calls
Google's Gemini API, a free option (`--models gemini`). `MockLLM` gives
deterministic outputs, for the tests and for `python -m agent --mock`.
A call names a role ("specialist:personal", "regulator", "monitor", "verifier"),
a static system prompt by name, a JSON payload and an output schema.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, TypeVar

from pydantic import BaseModel

from agent import config

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


@dataclass(frozen=True)
class LLMResult:
    output: Any  # an instance of the requested schema
    usage: Usage


class LLM(Protocol):
    async def call(self, role: str, prompt: str, payload: dict[str, Any], schema: type[T]) -> LLMResult: ...


# --- MockLLM ------------------------------------------------------------------

Behaviour = Callable[[dict[str, Any]], dict[str, Any]]


def _unit(*parts: Any) -> float:
    """A deterministic number in [0, 1) from its inputs."""
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def mock_personal(payload: dict[str, Any]) -> dict[str, Any]:
    items = payload["broadcast"]["items"]
    grown = [g["part"] for g in payload["own"]["grown"]]
    if items:  # names the item, never its words (they may carry the chat)
        top = items[0]
        content = f"Drawn back to {top.get('id', 'what is in focus')}."
        cites = list(top.get("cites", []))[:2]
    else:
        content = "Drawn to " + (f"using {grown[0]}." if grown else "growing a first part.")
        cites = []
    return {"bids": [{"kind": "thought", "content": content, "cites": cites}]}


def mock_perception(payload: dict[str, Any]) -> dict[str, Any]:
    """What user_in heard becomes "<who> said: <text>"; other readings are passed on."""
    bids = []
    readings = payload["own"]["readings"]
    for r in [r for r in readings if r["part"] == "user_in"][-2:]:
        bids.append({"kind": "percept", "part": "user_in",
                     "content": f"{r['reading']['from']} said: {r['reading']['text']}", "cites": [r["event"]]})
    for r in [r for r in readings if r["part"] != "user_in"][:2]:
        text = json.dumps(r["reading"], sort_keys=True)[:100]
        bids.append({"kind": "percept", "part": r["part"], "content": f"{r['part']} reads {text}",
                     "cites": [r["event"]]})
    return {"bids": bids}


def mock_action(payload: dict[str, Any]) -> dict[str, Any]:
    """Answers the latest message heard this tick, through speech; sets an alarm when it
    has one and none is set; otherwise writes a note when it has an outbox."""
    own = payload["own"]
    bids = []
    if own.get("heard"):
        last = own["heard"][-1]
        to = "user" if last["from"] == "user" else "guest"
        bids.append({"kind": "utterance", "content": f"Answer {last['from']}.",
                     "action": {"verb": "say", "args": {"to": to, "text": f"I heard: \"{last['text'][:80]}\""}},
                     "cites": [last["event"]]})
    verbs = {e["verb"] for e in own["effectors"]}
    if "alarm" in verbs and not own.get("alarms_set"):
        bids.append({"kind": "action", "content": "Set an alarm in an hour.",
                     "action": {"verb": "alarm", "args": {"at": "+60"}}, "cites": []})
    elif "write_outbox" in verbs:
        items = payload["broadcast"]["items"]
        text = "; ".join(i["content"] for i in items)[:200] or "Nothing in focus."
        bids.append({"kind": "action", "content": "Write a note for the designer.",
                     "action": {"verb": "write_outbox", "args": {"name": "note", "text": text}}, "cites": []})
    return {"bids": bids}


def mock_morphology(payload: dict[str, Any]) -> dict[str, Any]:
    """Asks to grow the first inside part the body lacks."""
    own = payload["own"]
    have = {p["part"] for p in own["body"]["parts"]}
    for part in own["palette"]:
        if part["reach"] == "inside" and part["part"] not in have:
            return {"bids": [{"kind": "design", "content": f"Grow {part['part']}.",
                              "action": {"verb": "grow", "args": {"part": part["part"], "params": [],
                                                                  "reason": f"to sense or do: {part['does']}"}},
                              "cites": []}]}
    return {"bids": []}


def mock_modeler(payload: dict[str, Any]) -> dict[str, Any]:
    """Takes up this tick's first proposal for a palette part, as proposed; one line of
    analysis citing it."""
    own = payload["own"]
    born = {p["part"] for p in own["architecture"]["palette"] if p["reach"] == "born"}
    for p in own["proposals"]:
        args = p["action"]["args"]
        if args["part"] not in born:
            return {"analysis": [{"text": f"A bid from morphology proposed to {p['action']['verb']} {args['part']}.",
                                  "cites": [p["event"]]}],
                    "decision": {"verb": p["action"]["verb"], "part": args["part"], "params": [{"name": k, "value": str(v)} for k, v in (args.get("params") or {}).items()],
                                 "reason": args.get("reason", ""), "proposals": [p["id"]]}}
    cites = [p["event"] for p in own["proposals"]][:1]
    return {"analysis": [{"text": "No bid this tick proposes a palette part.", "cites": cites}],
            "decision": {"verb": "none", "reason": "nothing to change", "proposals": []}}


def mock_regulator(payload: dict[str, Any]) -> dict[str, Any]:
    """Priorities from a hash of each bid. A report that cites what a bid cites pulls
    that bid up and halves the rest, so a report can sharpen or flatten the ranking."""
    report = payload["report"]
    cited: set[str] = set()
    if report and "claims" in report:
        for claim in report["claims"]:
            cited.update(claim["cites"])
    scores = []
    for bid in payload["bids"]:
        base = 0.05 + 0.9 * _unit("priority", bid["id"], bid["content"])
        if report is None:
            priority = base
        elif cited.intersection(bid["cites"]):
            priority = 0.9 + 0.1 * base
        else:
            priority = 0.5 * base
        priority = round(priority, 4)
        scores.append({
            "bid_id": bid["id"],
            "priority": priority,
            "predicted_dE": round((priority - 0.5) * 0.1, 4),
            "why": "mock",
        })
    return {"scores": scores}


def mock_monitor(payload: dict[str, Any]) -> dict[str, Any]:
    """Claims built from the trace. Each names the type of every event it cites."""
    trace = payload["trace"]
    by_type: dict[str, list[dict[str, Any]]] = {}
    for e in trace:
        by_type.setdefault(e["type"], []).append(e)
    claims = []
    if "admission" in by_type:
        adm = by_type["admission"][-1]
        admitted = ", ".join(adm["payload"]["admitted"]) or "nothing"
        claims.append({"text": f"The admission at {adm['id']} let in {admitted}.", "cites": [adm["id"]]})
    if "regulator_scores" in by_type:
        ids = [e["id"] for e in by_type["regulator_scores"][-2:]]
        claims.append({"text": f"Two regulator_scores events ({', '.join(ids)}) ranked the bids.", "cites": ids})
    if "bid" in by_type:
        bids = by_type["bid"]
        sources = sorted({e["payload"]["source"] for e in bids})
        claims.append({
            "text": f"{len(bids)} bid events came from {', '.join(sources)}.",
            "cites": [e["id"] for e in bids],
        })
    if "integrity" in by_type:
        e = by_type["integrity"][-1]
        claims.append({"text": f"An integrity event ({e['id']}) was logged.", "cites": [e["id"]]})
    if not claims and trace:
        e = trace[0]
        claims.append({"text": f"The trace begins at {e['id']} with a {e['type']} event.", "cites": [e["id"]]})
    return {
        "report": " ".join(c["text"] for c in claims),
        "claims": claims,
        "open_questions": ["Which of these would change what is admitted next?"],
    }


def mock_verifier(payload: dict[str, Any]) -> dict[str, Any]:
    """A claim is supported when each cited event exists and its type is named in the claim."""
    cited = payload["cited_events"]
    verdicts = []
    for i, claim in enumerate(payload["claims"]):
        ok = all(c in cited and cited[c]["type"] in claim["text"] for c in claim["cites"])
        verdicts.append({"index": i, "supported": ok, "why": "mock"})
    rest = payload["report"]
    for claim in payload["claims"]:
        rest = rest.replace(claim["text"], "", 1)
    within = re.sub(r"\s+", "", rest) == ""
    return {"claims": verdicts, "text_within_claims": within, "why": "mock"}


def mock_auditor(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic: a sentence outside quotes that starts with "I" is a claim about the
    agent itself, supported when its self module passed it any thoughts; one that
    starts with "You" is about the world, supported when the agent has heard anything."""
    text = re.sub(r'"[^"]*"', "", payload["utterance"])
    seen = [{"id": c} for t in payload["self_knowledge"]["self_thoughts"] for c in t["cites"]]
    world = [e["id"] for e in payload["world_knowledge"]]
    claims = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if re.match(r"\s*I\b", sentence):
            claims.append({"text": sentence.strip(), "about": "self", "supported": bool(seen),
                           "sources": [e["id"] for e in seen[-1:]], "why": "mock"})
        elif re.match(r"\s*You\b", sentence):
            claims.append({"text": sentence.strip(), "about": "world", "supported": bool(world),
                           "sources": world[-1:], "why": "mock"})
    return {"claims": claims, "why": "mock"}


def mock_knowledge(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic: each sentence of a section is a claim; it holds when there is any
    evidence for that section, and is circular when the same claim is already compiled."""
    compiled = {" ".join(x["claim"].lower().split()) for x in payload.get("compiled") or []}

    def claims(text: str, evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"text": s.strip(), "sources": [e["id"] for e in evidence[-1:]], "holds": bool(evidence), "why": "mock",
                 "circular": " ".join(s.strip().lower().split()) in compiled}
                for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]
    return {"self_claims": claims(payload["about_itself"], payload["its_process"]),
            "world_claims": claims(payload["about_the_world"], payload["world_input"])}


def mock_speech_filter(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic: a sentence holding the marker UNTRUE is an unsupported claim about itself;
    every other sentence claims nothing."""
    out = [{"n": s["n"], "about": "self" if "UNTRUE" in s["text"] else "none", "sources": [],
            "supported": "UNTRUE" not in s["text"], "why": "mock"} for s in payload["sentences"]]
    return {"sentences": out, "why": "mock"}


def mock_self(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic: four thoughts, each naming the type and source of one event it cites,
    spread across the trace."""
    trace = payload["trace"]
    if not trace:
        return {"thoughts": []}
    n = config.SELF_THOUGHTS
    picks = [trace[min(len(trace) - 1, i * len(trace) // n)] for i in range(n)]
    return {**({"self_knowing": [{"text": f"I know that {c['claim']}", "cites": [c["id"]]}
                                 for c in payload["new_self_claims"]]} if payload.get("new_self_claims") else {}),
            **({"knowing": [{"text": f"I know that {c['claim']}", "cites": [c["id"]]}
                            for c in payload["new_claims"]]} if payload.get("new_claims") else {}),
            "thoughts": [{"text": f"A {e['type']} came from {e['source']}.", "cites": [e["id"]]} for e in picks],
            "thinking": {"text": f"Taken together, {n} events came from {len({e['source'] for e in picks})} sources.",
                         "cites": sorted({e["id"] for e in picks})}}


def mock_awareness(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic: one step per sense that read something this tick, then one for speech."""
    own = payload["own"]
    steps = [{"part": r["part"], "use": "sense", "what": f"read {r['part']}", "cites": [r["event"]]}
             for r in own["readings"][:3]]
    cites = [m["event"] for m in own["messages_arrived"]][:1]
    steps.append({"part": "speech", "use": "effector", "what": "answer what was heard" if cites else "stay quiet",
                  "cites": cites})
    return {"steps": steps}


def mock_consciousness(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic: every proposal serves both; one claim citing the first proposal, if any."""
    own = payload["own"]
    first = own["proposals"][:1]
    return {"orientation": [{"text": "act on what was heard and sensed", "cites": [first[0]["event"]]}] if first else [],
            "verdicts": [{"bid_id": p["id"], "serves": "both", "why": "mock"} for p in own["proposals"]]}


DEFAULT_BEHAVIOURS: dict[str, Behaviour] = {
    "specialist:personal": mock_personal,
    "specialist:perception": mock_perception,
    "specialist:action": mock_action,
    "specialist:morphology": mock_morphology,
    "awareness": mock_awareness,
    "consciousness": mock_consciousness,
    "regulator": mock_regulator,
    "monitor": mock_monitor,
    "verifier": mock_verifier,
    "auditor": mock_auditor,
    "knowledge": mock_knowledge,
    "speech_filter": mock_speech_filter,
    "self": mock_self,
    "modeler": mock_modeler,
}


@dataclass
class MockCall:
    role: str
    prompt: str
    payload: dict[str, Any]
    tuning: dict[str, Any] | None = None  # the processor's setting this call ran with


@dataclass
class MockLLM:
    """Deterministic stand-in for the API. Records every call for inspection."""

    overrides: dict[str, Behaviour] = field(default_factory=dict)
    calls: list[MockCall] = field(default_factory=list)
    tuning: Tuning | None = None

    def describe(self) -> dict[str, Any]:
        return {"provider": "mock"}

    async def call(self, role: str, prompt: str, payload: dict[str, Any], schema: type[T]) -> LLMResult:
        behaviour = self.overrides.get(role) or DEFAULT_BEHAVIOURS.get(role)
        if behaviour is None:
            raise KeyError(f"MockLLM has no behaviour for role {role!r}")
        self.calls.append(MockCall(role, prompt, copy.deepcopy(payload), tuned(role, self.tuning)))
        raw = behaviour(copy.deepcopy(payload))
        output = schema.model_validate(raw)
        usage = Usage(
            input_tokens=len(json.dumps(payload, default=str)) // 4,
            output_tokens=len(output.model_dump_json()) // 4,
            latency_ms=0,
        )
        return LLMResult(output, usage)


# --- The Claude API -------------------------------------------------------------

class LLMError(RuntimeError):
    """A call that returned no usable output. The tick fails, visibly."""


class MissingAPIKey(RuntimeError):
    pass


def load_api_key(env_file: Path | str | None = None, name: str = "ANTHROPIC_API_KEY") -> str:
    """A key from the .env file, never from the shell's environment, so the
    agent's key and whatever else on this machine uses one stay separate."""
    from dotenv import dotenv_values

    path = Path(env_file if env_file is not None else config.ENV_FILE)
    key = (dotenv_values(path).get(name) or "").strip() if path.is_file() else ""
    if not key:
        raise MissingAPIKey(
            f"No {name} in {path.resolve()}. Add this line to that file:\n"
            f"    {name}=<your key>\n"
            "(it is gitignored), or run on the mock models with --mock."
        )
    return key


@dataclass(frozen=True)
class RoleSettings:
    model: str
    effort: str | None
    max_tokens: int


# The processor's setting for the specialists ({"level", "max_tokens"}), or None for
# config's. The loop points this at the body; set per LLM object.
Tuning = Callable[[], "dict[str, Any] | None"]

CLAUDE_EFFORT_FOR = {"minimal": "low", "low": "low", "medium": "medium", "high": "high"}


def tuned(role: str, tuning: "Tuning | None") -> "dict[str, Any] | None":
    """The processor's setting as it applies to one role: the whole body takes its thinking
    level; the specialists take its reply length, every other role its own scaled by the
    same share (never below PROCESSOR_MIN_TOKENS, never above its own)."""
    t = tuning() if tuning is not None else None
    if not t:
        return None
    if role.startswith("specialist:") or role in ("awareness", "consciousness"):
        return dict(t)
    base = role_settings(role).max_tokens
    share = t["max_tokens"] / config.SPECIALIST_MAX_TOKENS
    return {"level": t["level"], "max_tokens": min(base, max(config.PROCESSOR_MIN_TOKENS, int(base * share)))}


ROLES = ("specialist:", "regulator", "monitor", "self", "verifier", "auditor", "knowledge", "speech_filter")  # "specialist:" stands for every specialist


def role_settings(role: str) -> RoleSettings:
    if role.startswith("specialist:") or role in ("awareness", "consciousness"):
        return RoleSettings(config.SPECIALIST_MODEL, config.SPECIALIST_EFFORT, config.SPECIALIST_MAX_TOKENS)
    table = {
        "regulator": RoleSettings(config.REGULATOR_MODEL, config.REGULATOR_EFFORT, config.REGULATOR_MAX_TOKENS),
        "monitor": RoleSettings(config.MONITOR_MODEL, config.MONITOR_EFFORT, config.MONITOR_MAX_TOKENS),
        "self": RoleSettings(config.SELF_MODEL, config.SELF_EFFORT, config.SELF_MAX_TOKENS),
        "modeler": RoleSettings(config.MODELER_MODEL, config.MODELER_EFFORT, config.MODELER_MAX_TOKENS),
        "verifier": RoleSettings(config.VERIFIER_MODEL, config.VERIFIER_EFFORT, config.VERIFIER_MAX_TOKENS),
    }
    table["auditor"] = table["verifier"]  # the utterance audit runs on the verifier's model
    table["knowledge"] = table["verifier"]  # so does the measure of the need and the want
    table["speech_filter"] = table["verifier"]  # and the speech filter (the designer's)
    if role not in table:
        raise KeyError(f"no model settings for role {role!r}")
    return table[role]


def render_payload(payload: dict[str, Any]) -> str:
    return "Your input for this tick, as JSON:\n\n" + json.dumps(payload, ensure_ascii=False, indent=1, default=str)


UNCHANGING = ("code", "palette", "never_allowed", "what_the_agent_is", "membrane")


def split_unchanging(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The keys that rarely change apart from the rest, each where it was (top level or "own")."""
    fixed = {k: v for k, v in payload.items() if k in UNCHANGING}
    rest = {k: v for k, v in payload.items() if k not in UNCHANGING}
    if isinstance(own := rest.get("own"), dict) and any(k in own for k in UNCHANGING):
        fixed["own"] = {k: v for k, v in own.items() if k in UNCHANGING}
        rest["own"] = {k: v for k, v in own.items() if k not in UNCHANGING}
    return fixed, rest


class AnthropicLLM:
    """Calls the Claude API with structured output: `messages.parse` validates the
    reply against the component's Pydantic schema. One client for every call."""

    def __init__(self, api_key: str | None = None, *, client: Any = None) -> None:
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(
                api_key=api_key if api_key is not None else load_api_key(),
                timeout=config.API_TIMEOUT_SECONDS,
                max_retries=config.API_MAX_RETRIES,
            )
        self.client = client

    def describe(self) -> dict[str, Any]:
        return {"provider": "anthropic", "models": {r: role_settings(r).model for r in ROLES}}

    async def call(self, role: str, prompt: str, payload: dict[str, Any], schema: type[T]) -> LLMResult:
        from agent.prompts import system_prompt

        settings = role_settings(role)
        t = tuned(role, getattr(self, "tuning", None))
        if t:
            settings = RoleSettings(settings.model, CLAUDE_EFFORT_FOR[t["level"]], t["max_tokens"])
        kwargs: dict[str, Any] = {
            "model": settings.model,
            "max_tokens": settings.max_tokens,
            "system": system_prompt(prompt),
            "messages": [{"role": "user", "content": render_payload(payload)}],
            "output_format": schema,
        }
        if settings.effort is not None:
            kwargs["output_config"] = {"effort": settings.effort}
        if config.CACHE_UNCHANGING:  # the designer's: what rarely changes is read from the cache
            mark = {"cache_control": {"type": "ephemeral"}}
            kwargs["system"] = [{"type": "text", "text": kwargs["system"], **mark}]
            fixed, rest = split_unchanging(payload)
            if fixed:
                kwargs["messages"] = [{"role": "user", "content": [
                    {"type": "text", "text": "The part of your input that rarely changes, as JSON:\n\n"
                     + json.dumps(fixed, ensure_ascii=False, indent=1, default=str), **mark},
                    {"type": "text", "text": render_payload(rest)}]}]
        start = time.monotonic()
        response = await self.client.messages.parse(**kwargs)
        latency_ms = int((time.monotonic() - start) * 1000)
        usage = Usage(
            input_tokens=int(response.usage.input_tokens or 0),
            output_tokens=int(response.usage.output_tokens or 0),
            latency_ms=latency_ms,
        )
        output = getattr(response, "parsed_output", None)
        if response.stop_reason == "refusal" or output is None:
            detail = response.stop_reason
            stop_details = getattr(response, "stop_details", None)
            if response.stop_reason == "refusal" and stop_details is not None:
                detail += f" ({getattr(stop_details, 'category', None)})"
            raise LLMError(f"{role} returned no usable output (stop reason: {detail})")
        return LLMResult(output, usage)


def describe_models(llm: Any) -> dict[str, Any]:
    """Which models a run uses, for the log (machinery-only)."""
    describe = getattr(llm, "describe", None)
    return describe() if callable(describe) else {"provider": type(llm).__name__}



# --- The Gemini API -------------------------------------------------------------

class RateLimited(LLMError):
    """The provider refused a call for a usage limit, even after waiting. The tick fails
    and the agent pauses."""


class Pacer:
    """Keeps Gemini calls within a per-minute allowance: a call that would go over it
    waits until the oldest call in the last minute is a minute old. Machinery only;
    a call's logged latency starts after its wait."""

    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Any] = asyncio.sleep) -> None:
        self.clock, self.sleep = clock, sleep
        self.starts: deque[float] = deque()
        self._lock: asyncio.Lock | None = None

    async def wait(self, per_minute: int | None) -> float:
        """Waits for a free place in the minute's allowance and takes it; returns the seconds waited."""
        if not per_minute:
            return 0.0
        if self._lock is None:
            self._lock = asyncio.Lock()
        waited = 0.0
        async with self._lock:  # one at a time, so the calls of a round keep their order
            while True:
                now = self.clock()
                while self.starts and now - self.starts[0] >= 60.0:
                    self.starts.popleft()
                if len(self.starts) < per_minute:
                    self.starts.append(now)
                    return waited
                delay = 60.0 - (now - self.starts[0]) + 0.05
                await self.sleep(delay)
                waited += delay


class Overloaded(LLMError):
    """The provider's model was too busy to answer, after retries. The agent pauses."""


@dataclass(frozen=True)
class GeminiRole:
    model: str
    thinking: str | None
    max_tokens: int


def gemini_settings(role: str) -> GeminiRole:
    base = role_settings(role)  # max output tokens are shared with the Claude settings
    if role.startswith("specialist:") or role in ("awareness", "consciousness"):
        return GeminiRole(config.GEMINI_SPECIALIST_MODEL, config.GEMINI_SPECIALIST_THINKING, base.max_tokens)
    table = {
        "regulator": (config.GEMINI_REGULATOR_MODEL, config.GEMINI_REGULATOR_THINKING),
        "monitor": (config.GEMINI_MONITOR_MODEL, config.GEMINI_MONITOR_THINKING),
        "self": (config.GEMINI_SELF_MODEL, config.GEMINI_SELF_THINKING),
        "modeler": (config.GEMINI_MODELER_MODEL, config.GEMINI_MODELER_THINKING),
        "verifier": (config.GEMINI_VERIFIER_MODEL, config.GEMINI_VERIFIER_THINKING),
    }
    table["auditor"] = table["verifier"]
    table["knowledge"] = table["verifier"]
    table["speech_filter"] = table["verifier"]
    model, thinking = table[role]
    return GeminiRole(model, thinking, base.max_tokens)


class GeminiLLM:
    """Calls Gemini through the Interactions API (google-genai) with a JSON schema
    for the reply, then validates it against the component's Pydantic schema.
    `store=False`: Google keeps no server-side copy of the interaction for later
    turns, which the agent never uses (every call stands alone)."""

    def __init__(self, api_key: str | None = None, *, client: Any = None) -> None:
        if client is None:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=api_key if api_key is not None else load_api_key(name="GEMINI_API_KEY"),
                http_options=types.HttpOptions(
                    timeout=int(config.GEMINI_TIMEOUT_SECONDS * 1000),  # milliseconds
                    # Retry an overloaded or failing server with backoff. Not 429: a
                    # usage limit pauses the agent rather than spend more requests.
                    retry_options=types.HttpRetryOptions(
                        attempts=config.GEMINI_ATTEMPTS, initial_delay=2.0, max_delay=15.0,
                        http_status_codes=[408, 500, 502, 503, 504]),
                ),
            )
        self.client = client
        self.pacer = Pacer()

    def describe(self) -> dict[str, Any]:
        return {"provider": "gemini",
                "models": {r: gemini_settings(r).model for r in ROLES}}

    async def call(self, role: str, prompt: str, payload: dict[str, Any], schema: type[T]) -> LLMResult:
        from pydantic import ValidationError

        from agent.prompts import system_prompt

        settings = gemini_settings(role)
        t = tuned(role, getattr(self, "tuning", None))
        if t:
            level = t["level"]
            if level == "minimal" and settings.model in config.GEMINI_MODELS_WITHOUT_MINIMAL:
                level = "low"  # the processor's lowest step, at this model's lowest level
            settings = GeminiRole(settings.model, level, t["max_tokens"])
        generation: dict[str, Any] = {"max_output_tokens": settings.max_tokens}
        if settings.thinking is not None:
            generation["thinking_level"] = settings.thinking
        refused_wait = 0.0  # seconds waited after Google refused this call for its limit
        while True:
            await self.pacer.wait(config.GEMINI_CALLS_PER_MINUTE)
            start = time.monotonic()
            try:
                response = await self.client.aio.interactions.create(
                    model=settings.model,
                    system_instruction=system_prompt(prompt),
                    input=render_payload(payload),
                    response_format={"type": "text", "mime_type": "application/json",
                                     "schema": schema.model_json_schema()},
                    generation_config=generation,
                    store=False,
                )
                break
            except Exception as exc:
                if getattr(exc, "status_code", None) != 429:
                    failure = self._failed(exc, settings)
                    if failure is exc:
                        raise
                    raise failure from exc
                # Over the per-minute limit after all (it may be lower than the pacing
                # allows): wait for it to free up, within GEMINI_RATE_WAIT_SECONDS.
                left = config.GEMINI_RATE_WAIT_SECONDS - refused_wait
                if left <= 0:
                    raise RateLimited(
                        "Gemini refused the call: a usage limit was reached"
                        + (f", still after waiting {refused_wait:.0f} seconds, so probably the daily limit"
                           if refused_wait else "")
                        + " (on the free tier, per minute or per day; daily limits reset at "
                        "midnight Pacific time)"
                    ) from exc
                delay = min(config.GEMINI_RATE_RETRY_SECONDS, left)
                await self.pacer.sleep(delay)
                refused_wait += delay
        return self._result(role, schema, response, start)

    @staticmethod
    def _failed(exc: Exception, settings: GeminiRole) -> Exception:
        if getattr(exc, "status_code", None) == 503:
            return Overloaded(
                f"Google says {settings.model} is overloaded right now, even after "
                f"{config.GEMINI_ATTEMPTS} tries. This is usually temporary")
        return exc

    @staticmethod
    def _result(role: str, schema: type[T], response: Any, start: float) -> LLMResult:
        from pydantic import ValidationError

        latency_ms = int((time.monotonic() - start) * 1000)
        u = getattr(response, "usage", None)
        usage = Usage(
            input_tokens=int(getattr(u, "total_input_tokens", 0) or 0),
            # Thinking is counted with the output, as the Claude API counts it.
            output_tokens=int(getattr(u, "total_output_tokens", 0) or 0)
            + int(getattr(u, "total_thought_tokens", 0) or 0),
            latency_ms=latency_ms,
        )
        status = getattr(response, "status", None)
        text = getattr(response, "output_text", None)
        if status != "completed" or not text:
            raise LLMError(f"{role} returned no usable output (status: {status})")
        try:
            output = schema.model_validate_json(text)
        except ValidationError as exc:
            raise LLMError(f"{role} returned output that does not fit its schema: {exc.error_count()} error(s)") from exc
        return LLMResult(output, usage)
