"""Every model call goes through here.

`MockLLM` gives deterministic outputs (stages 1-3). The API client arrives in stage 4.
A call names a role ("specialist:memory", "regulator", "monitor", "verifier"),
a static system prompt by name, a JSON payload and an output schema.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, TypeVar

from pydantic import BaseModel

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


def mock_memory(payload: dict[str, Any]) -> dict[str, Any]:
    bids = []
    for hit in payload["own"]["results"][:2]:
        bids.append({
            "kind": "thought",
            "content": f"Recalled {hit['id']}: a {hit['type']} event from {hit['source']}.",
            "cites": [hit["id"]],
        })
    if not bids:
        bids.append({"kind": "thought", "content": "Nothing to recall yet.", "cites": []})
    return {"bids": bids}


def mock_user_in(payload: dict[str, Any]) -> dict[str, Any]:
    bids = []
    for m in payload["own"]["messages"][-2:]:
        bids.append({"kind": "percept", "part": "chat",
                     "content": f"{m['from']} said: {m['text']}", "cites": [m["event"]]})
    return {"bids": bids}


def mock_speech(payload: dict[str, Any]) -> dict[str, Any]:
    """Answers the latest message if it hasn't been answered yet."""
    recent = payload["own"]["recent"]
    if not recent or recent[-1]["from"] == "agent":
        return {"bids": []}
    last = recent[-1]
    to = "user" if last["from"] == "user" else "guest"
    text = f"I heard: \"{last['text'][:80]}\""
    return {"bids": [{"kind": "utterance", "content": f"Answer {last['from']}.",
                      "action": {"verb": "say", "args": {"to": to, "text": text}},
                      "cites": [last["event"]]}]}


def mock_social(payload: dict[str, Any]) -> dict[str, Any]:
    own = payload["own"]
    others = [p for p in own["present"] if p != "user"]
    if not others:
        items = payload["broadcast"]["items"]
        content = "No one else is present." if not items else f"No one else is present; {len(items)} items hold attention."
        return {"bids": [{"kind": "thought", "content": content, "cites": []}]}
    names = ", ".join(others)
    return {"bids": [{"kind": "thought", "content": f"Present besides the designer: {names}.", "cites": []}]}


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


DEFAULT_BEHAVIOURS: dict[str, Behaviour] = {
    "specialist:user_in": mock_user_in,
    "specialist:speech": mock_speech,
    "specialist:memory": mock_memory,
    "specialist:social": mock_social,
    "regulator": mock_regulator,
    "monitor": mock_monitor,
    "verifier": mock_verifier,
}


@dataclass
class MockCall:
    role: str
    prompt: str
    payload: dict[str, Any]


@dataclass
class MockLLM:
    """Deterministic stand-in for the API. Records every call for inspection."""

    overrides: dict[str, Behaviour] = field(default_factory=dict)
    calls: list[MockCall] = field(default_factory=list)

    async def call(self, role: str, prompt: str, payload: dict[str, Any], schema: type[T]) -> LLMResult:
        behaviour = self.overrides.get(role) or DEFAULT_BEHAVIOURS.get(role)
        if behaviour is None:
            raise KeyError(f"MockLLM has no behaviour for role {role!r}")
        self.calls.append(MockCall(role, prompt, copy.deepcopy(payload)))
        raw = behaviour(copy.deepcopy(payload))
        output = schema.model_validate(raw)
        usage = Usage(
            input_tokens=len(json.dumps(payload, default=str)) // 4,
            output_tokens=len(output.model_dump_json()) // 4,
            latency_ms=0,
        )
        return LLMResult(output, usage)
