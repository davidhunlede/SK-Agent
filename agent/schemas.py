"""Structured outputs of the components (CLAUDE.md, Interfaces)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

BidKind = Literal["percept", "thought", "action", "utterance", "design"]


class SayArgs(BaseModel):
    to: Literal["user", "guest"]
    text: str


class ActionSpec(BaseModel):
    """Speech: the verb the agent was born with, in the `chat` part."""

    verb: Literal["say"]
    args: SayArgs


# Each verb's arguments are spelled out, because structured output closes every
# object: a free-form dict could only ever come back empty. A grown part's verb is
# offered to every specialist's schema, but only runs if the body has that part.

class Param(BaseModel):
    name: str
    value: str  # the builder converts it to the parameter's type and checks its bounds


class DesignArgs(BaseModel):
    part: str
    params: list[Param] = Field(default_factory=list)
    reason: str


class DesignSpec(BaseModel):
    verb: Literal["grow", "prune", "tune"]
    args: DesignArgs


class AlarmArgs(BaseModel):
    at: str  # "+30" (minutes from now), "14:05" (local time today or tomorrow) or an ISO time


class AlarmSpec(BaseModel):
    verb: Literal["alarm"]
    args: AlarmArgs


class OutboxArgs(BaseModel):
    name: str
    text: str


class OutboxSpec(BaseModel):
    verb: Literal["write_outbox"]
    args: OutboxArgs


class WebArgs(BaseModel):
    url: str


class WebSpec(BaseModel):
    verb: Literal["read_web"]
    args: WebArgs


class FileArgs(BaseModel):
    path: str


class FileSpec(BaseModel):
    verb: Literal["read_file"]
    args: FileArgs


class ThinkingArgs(BaseModel):
    level: Literal["minimal", "low", "medium", "high"]
    max_tokens: int


class ThinkingSpec(BaseModel):
    verb: Literal["set_thinking"]
    args: ThinkingArgs


class InventArgs(BaseModel):
    part: str
    kind: Literal["sense", "act"]
    does: str
    code: str  # Python: a sense defines sense(ctx), an effector act(input, ctx)
    reason: str


class InventSpec(BaseModel):
    """morphology invents a part (the designer's): added to the palette; its code runs only once approved."""
    verb: Literal["invent"]
    args: InventArgs


class UseArgs(BaseModel):
    part: str
    input: str


class UseSpec(BaseModel):
    """Using an invented effector."""
    verb: Literal["use"]
    args: UseArgs


class Correction(BaseModel):
    """The designer's: a lead (a claim about itself its process has not shown) and what replaces it."""
    lead: str  # the lead, as the note words it
    with_: str = Field("", alias="with")  # what its process shows instead; empty takes the lead out

    model_config = {"populate_by_name": True}


class NoteArgs(BaseModel):
    self: str | None = None  # what it has newly learned about itself, added to that section
    world: str | None = None  # what it has newly learned about the world, added to that section
    condense: bool | None = None  # the designer's: true replaces a full section with a shorter text
    corrects: list[Correction] | None = None  # the designer's: leads corrected in the self section


class NoteSpec(BaseModel):
    """The writer (the designer's): adds to its note; a full section may be condensed; one left out stays."""
    verb: Literal["write_note"]
    args: NoteArgs


class KnowledgeEntry(BaseModel):
    claim: str  # a claim of its note that held
    knowledge: str  # the knowledge behind it, in its own words, quoting its sources
    cites: list[str] = Field(default_factory=list)  # the events it draws on
    quotes: list[str] | None = None  # the designer's: the words of each cited web page section, exact


class KnowledgeArgs(BaseModel):
    entries: list[KnowledgeEntry]
    condense: bool | None = None  # true replaces a full document with shorter entries


class KnowledgeSpec(BaseModel):
    """The writer's knowledge document (the designer's): adds what composes each held claim."""
    verb: Literal["record_knowledge"]
    args: KnowledgeArgs


AnyAction = (ActionSpec | DesignSpec | InventSpec | AlarmSpec | OutboxSpec | WebSpec | FileSpec
             | UseSpec | NoteSpec | KnowledgeSpec)  # set_thinking is the processor's own


class BidDraft(BaseModel):
    """A bid as a specialist writes it; the machinery adds id and source."""

    kind: BidKind
    content: str
    part: str | None = None
    action: AnyAction | None = None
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


class SelfOut(BaseModel):
    """The self module's conclusions: a few thoughts, each citing the events it draws on."""
    thoughts: list[Claim]
    # The designer's: the thoughts worked into one piece of connected thinking, for the next tick.
    thinking: Claim | None = None
    # The designer's: sentences to add to the agent's self-knowing, each citing the new claims' ids.
    self_knowing: list[Claim] = Field(default_factory=list)
    knowing: list[Claim] = Field(default_factory=list)  # and to its knowing of the world


class PlanStep(BaseModel):
    part: str  # a part of the body
    use: Literal["sense", "effector", "architecture"]
    what: str  # what it is used for in this step
    cites: list[str] = Field(default_factory=list)


class ProposalVerdict(BaseModel):
    bid_id: str
    serves: Literal["need", "want", "both", "neither"]
    why: str


class ConsciousnessOut(BaseModel):
    """The consciousness module: an orientation for action, and a verdict on each of
    action's proposals this tick."""
    orientation: list[Claim]
    verdicts: list[ProposalVerdict]


class AwarenessOut(BaseModel):
    """The awareness module: a plan, in steps, coordinating the body's parts by their use."""
    steps: list[PlanStep]


class ModelerDecision(BaseModel):
    """At most one change a tick, to a palette part; "none" changes nothing."""
    verb: Literal["grow", "prune", "tune", "none"]
    part: str = ""
    params: list[Param] = Field(default_factory=list)
    reason: str
    proposals: list[str] = Field(default_factory=list)  # the proposal bid ids it answers


class ModelerOut(BaseModel):
    """The central modeler: its analysis of the body's capacity, and its decision."""
    analysis: list[Claim]
    decision: ModelerDecision


class ClaimVerdict(BaseModel):
    index: int
    supported: bool
    why: str


class UtteranceClaim(BaseModel):
    text: str  # the factual claim, as said or closely paraphrased
    about: Literal["world", "self"]  # its environment, or itself
    sources: list[str] = Field(default_factory=list)  # event ids in the context that support it
    supported: bool
    why: str


class NoteClaim(BaseModel):
    text: str  # the claim, as written or closely paraphrased
    sources: list[str] = Field(default_factory=list)  # event ids in the evidence that support it
    holds: bool
    why: str
    # The designer's: it restates knowing already compiled in the knowledge document
    circular: bool = False


class KnowledgeOut(BaseModel):
    """The designer's measure of the need and the want: the claims in each section of the
    agent's note, each checked against its evidence."""
    self_claims: list[NoteClaim]  # from the section about itself
    world_claims: list[NoteClaim]  # from the section about the world


class SentenceVerdict(BaseModel):
    n: int  # the sentence's number, as given
    about: Literal["world", "self", "none"]  # what it claims about; "none" claims nothing
    sources: list[str] = Field(default_factory=list)  # event ids that support it
    supported: bool  # a sentence that claims nothing is supported
    why: str


class SpeechFilterOut(BaseModel):
    """The designer's speech filter: a verdict per sentence; an unsupported one is cut."""
    sentences: list[SentenceVerdict]
    why: str


class UtteranceAuditOut(BaseModel):
    """The utterance audit (version 2): only its factual claims are checked."""
    claims: list[UtteranceClaim]  # empty when it makes no factual claim
    why: str


class VerifierOut(BaseModel):
    claims: list[ClaimVerdict]
    text_within_claims: bool  # the report text asserts nothing beyond its claims
    why: str
