"""Structured outputs of the components (CLAUDE.md, Interfaces)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

BidKind = Literal["percept", "thought", "action", "utterance", "design"]


class SayArgs(BaseModel):
    to: Literal["user", "guest"]
    text: str


class ActionSpec(BaseModel):
    """The verbs the body has. Born with `chat`, the only verb is `say`; stage 5's
    parts add theirs. Each verb's arguments are spelled out, because structured
    output closes every object: a free-form dict could only ever come back empty."""

    verb: Literal["say"]
    args: SayArgs


class BidDraft(BaseModel):
    """A bid as a specialist writes it; the machinery adds id and source."""

    kind: BidKind
    content: str
    part: str | None = None
    action: ActionSpec | None = None
    cites: list[str] = Field(default_factory=list)


class SpecialistOut(BaseModel):
    bids: list[BidDraft]


class Score(BaseModel):
    bid_id: str
    priority: float = Field(ge=0.0, le=1.0)
    predicted_dE: float
    why: str


class RegulatorOut(BaseModel):
    scores: list[Score]


class Claim(BaseModel):
    text: str
    cites: list[str]


class MonitorOut(BaseModel):
    report: str
    claims: list[Claim]
    open_questions: list[str] = Field(default_factory=list)


class ClaimVerdict(BaseModel):
    index: int
    supported: bool
    why: str


class VerifierOut(BaseModel):
    claims: list[ClaimVerdict]
    text_within_claims: bool  # the report text asserts nothing beyond its claims
    why: str
