"""All settings, in one place (CLAUDE.md, Conventions).

Stage 1 uses the paths, the specialists, the weight bounds and WATCHDOG_SECONDS.
The rest are listed now so there is a single place to look.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

# --- Paths (runtime data, gitignored) ---
DATA_DIR = Path("data")
WORLD_DIR = Path("world")

# --- The workspace ---
# No bottleneck (the designer's choice, replacing K = 3): every bid is admitted, in
# the order of the regulator's priorities. A number here brings a bottleneck back.
K: int | None = None  # admitted items per tick, plus the reserved monitor slot
MAX_BIDS_PER_SPECIALIST = 4
# `memory` was removed by the designer: no specialist recalls the agent's past.
# `user_in` and `speech` are no longer specialists (the designer's choice): user_in is
# the agent's born sense, read by perception; speech its born effector, used by action.
SPECIALISTS: tuple[str, ...] = (
    "personal", "perception", "action", "morphology",
)
# The designer replaced `social` with `personal`: a bookmark that has social gives its
# learned weight to personal on open, logged (the designer's choice).
RENAMED_SPECIALISTS: dict[str, str] = {"social": "personal"}
MORPHOLOGY_EVERY = 1  # ticks; was 5, the designer made it every tick
REPORT_MAX_WORDS = 250

# --- Exactness and learning ---
TAU = 0.25
WEIGHT_INITIAL = 1.0
WEIGHT_LEARNING_RATE = 0.05
WEIGHT_MIN = 0.25
WEIGHT_MAX = 4.0
# The chat floor (invariant 7). When set, each tick the best percept of a heard
# chat message and the best reply to one (an utterance citing a message heard
# that tick) are admitted at no less than this priority: at most one of each, so
# one slot is always left to compete for. Applies to the designer and to guests.
# It changes admission only: the regulator's scores, and so exactness, are its own.
# None turns it off.
USER_PRIORITY_FLOOR: float | None = 1.0
# How much the agent wants to know the world, in proportion to its need to know
# itself: 1.0 means equally. Given to the regulator in its input with every
# scoring and logged with the scores. This is its starting value: stage 6 learns
# it by the rule the designer agreed, "rise with a met need": after each tick,
# p = clip(p + WORLD_PROPORTION_LEARNING_RATE * dE, WORLD_PROPORTION_MIN, WORLD_PROPORTION_MAX).
# The dE add up to the change in E, so p stays near 1 + (E now - E at the start):
# at 0.05 that was within 0.9 to 1.1, so the designer raised the rate to 1.0.
WORLD_PROPORTION: float = 1.0
WORLD_PROPORTION_LEARNING_RATE = 1.0
WORLD_PROPORTION_MIN = 0.25
WORLD_PROPORTION_MAX = 4.0

# --- Integrity ---
INTEGRITY_MODE: Literal["enforce", "audit"] = "enforce"
# The designer's control run for whether the agent develops knowledge inward (DESIGN.md):
# with True, the self module is blind: it gets no trace, no process and no signs of
# learning, only the need and want and the body's changes (its plan). If the need
# grows as much blind as sighted, the knowledge comes from the model's priors.
# Set by `python -m agent --blind` on a copy of data/ and world/.
BLIND_SELF = False
# 180 by the designer's choice (was 120): a tick on Gemini's free tier can run longer.
WATCHDOG_SECONDS = 180.0
# The designer's (invariant 9): effectors are on from the first tick of a run when the last
# run stopped cleanly (/pause, /quit, Ctrl+C, a budget pause) or the bookmark is new. After a
# crash, a watchdog trip or an aborted tick they stay off until a tick completes. False: off
# on the first tick after every start, as before.
EFFECTORS_ON_AFTER_CLEAN_STOP = True

# --- The process ---
IDLE_TICK_SECONDS = 300
MAX_TICKS_PER_HOUR = 60
MAX_TOKENS_PER_DAY = 2_000_000

# --- The body ---
BODY_CHANGE_MIN_TICKS = 1  # was 20; the designer dropped the limit
# The agent's own design bids come first: the best one each tick is ranked at no
# less than this, and admitted designs are acted on (and inside parts built)
# before anything else, replies included. None turns the floor off.
DESIGN_PRIORITY_FLOOR: float | None = 1.0
# The monitor sees its own last few reports, read from the log each tick.
MONITOR_PAST_REPORTS = 5
# The shorter trace (the designer's choice): the monitor and the self module read each
# specialist's and module's input listed by name, not copied in full; what the senses read
# (the web, the library folder, the inbox and the rest) stays in full, as each `sense` event.
# Outputs, bids and everything else stay whole, and the log keeps the inputs whole.
# False: the full trace.
SHORT_TRACE = True
# The self module (the designer's addition): it reads the full trace the monitor is
# reading, at the same moment, never the report, and concludes about itself in a few
# thoughts. They sit in a slot of their own; only speech receives them; the monitor
# sees them in the next trace. Audited, never blocked. No past thoughts are kept.
SELF_THOUGHTS = 7  # exactly this many each tick (the designer's choice, 4 before); fewer or more is logged
# The utterance audit checks claims about the world against the agent's input:
# the most recent world events up to the reply (its knowledge of the world).
AUDIT_WORLD_EVENTS = 40
# The designer's measure of the need (knowledge.py): the recent events of its own process that a
# claim about itself in its note is checked against.
KNOWLEDGE_PROCESS_EVENTS = 80
# The agent's body is its architecture (the designer's choice): it is born with all of
# it, its sense (user_in) and its effector (speech) included. The chat is not part of
# its body: it is part of the world, which user_in and speech reach.
BORN_PARTS: tuple[str, ...] = (
    "user_in", "speech", "processor", "personal", "perception", "action", "morphology",
    "regulator", "monitor", "central_modeler",
    "supermodule",  # the designer's: one module in place of the self, awareness and consciousness modules
    "writer",  # the designer's: one note about itself and the world, reread and corrected every tick
    "self_memory",  # the designer's: keeps its self-knowing, in body/memory/
)
# Parts the designer took off the palette; a body that grew one has it pruned on open, logged.
REMOVED_PARTS: tuple[str, ...] = ("clock", "self_module", "awareness_module", "consciousness_module",
                                  "social",  # social: replaced by personal
                                  # the designer pruned the invented stats senses; their names can't be invented again
                                  "note_stats", "outbox_stats", "disk_stats", "event_stats", "library_stats",
                                  "outbox_count")
# The designer's: every part removed from the body is registered, once, as pruned by the agent, so it
# learns from the removal: on open, a body with a history gets one `prune` change per part, with why.
# The designer_mark event (machinery-only) lists which prunes were registered this way. {} turns it off.
_COUNTED = "it only counted things; a count added nothing to what the body knows of itself or the world"
_FOLDED = "it was folded into the supermodule, which does its job as one of three runs"
REGISTERED_AS_PRUNED: dict[str, str] = {
    "clock": "the time it gave added nothing to what the body knows of itself or the world",
    "self_module": _FOLDED, "awareness_module": _FOLDED, "consciousness_module": _FOLDED,
    "social": "it was replaced by personal, which follows what the body is drawn to",
    "memory": "it searched the past; the body now keeps what it knows in its note and knowledge document",
    "note_stats": _COUNTED, "outbox_stats": _COUNTED, "disk_stats": _COUNTED, "event_stats": _COUNTED,
    "library_stats": _COUNTED, "outbox_count": _COUNTED,
}
WRITER_MAX_CHARS = 2000  # each section of the writer's note ("self" and "world")
# The designer's: a write adds to a section; a section may be condensed (rewritten shorter) only once
# it is at least this full.
WRITER_CONDENSE_AT = 0.75
# The designer's: an addition that would take a section past WRITER_MAX_CHARS pushes that section's
# oldest lines out until it fits, logged with what was dropped (the note event's "dropped"). False:
# the addition fails and the section must be condensed first.
WRITER_DROP_OLDEST = True
# Then only as many characters as the new lines need are removed from the start, the oldest, to the
# next word boundary; the knowledge document does the same with its oldest entries. Condensing is off
# (the agent condensed a full section to one sentence and lost the rest); True offers it again.
WRITER_CONDENSE = False
# On open, a section that was condensed gets back the text it held before, from the log, once.
WRITER_RESTORE_CONDENSED = True
# On open, self claims that a correction took out (with no replacement, which is no longer allowed)
# go back into the note, once, so the next check makes them leads to be replaced.
WRITER_RESTORE_DELETED_LEADS = True
# The knowledge document keeps claims about the world only; self claims it held are taken out on open.
KNOWLEDGE_DOC_WORLD_ONLY = True
# A self claim that the check finds shown moves out of the note into
# world/outbox/self_knowledge.md, which action and perception read back.
SELF_KNOWLEDGE_DOC = True
# The designer's: the machinery itself files each world claim the check finds true into the
# knowledge document, with the check's reason and sources, and takes it out of the note; the
# agent no longer records entries. False: action records them (record_knowledge), as before.
KNOWLEDGE_FILED_BY_MACHINERY = True
SELF_KNOWLEDGE_MAX_CHARS = 8000
# The agent's self-knowing (world/outbox/self_knowing.md): the conclude run builds it from the new
# claims of the self-knowledge document; only supported sentences are added, nothing is ever removed,
# and the supermodule's runs and action read all of it.
SELF_KNOWING = True
# The speech filter also counts the two knowings action had as support, beside the report and thoughts.
SPEECH_FILTER_KNOWINGS = True
# The senses whose readings perception is not given (they stay in the trace).
PERCEPTION_SKIPS: tuple[str, ...] = ("self_meter",)
# The agent's knowing of the world (body/memory/knowing.md): the same, built from the knowledge document.
KNOWING = True
# action is given every part of its body with what each does, and the speech filter counts it.
ACTION_KNOWS_PARTS = True
# The designer's optimization against what recurred and was sent twice.
VERIFY_WHAT_WAS_SEEN = True  # the verifier gets a cited input event as the short trace shows it
ACTION_SENTENCE_ONCE = True  # action is not given a documented claim a knowing already says
CACHE_UNCHANGING = True  # Claude: the prompt and the input that rarely changes are marked for caching
MORPHOLOGY_INTERVAL = 5  # morphology runs this often, and the tick after the body changes
MORPHOLOGY_CODE_EVERY = 10  # it is given the body's code when changed, else this often
PLAN_ACTIONS_ONLY = True  # the plan's steps are actions; senses read by themselves
WEB_READ_AGAIN = False  # a page read to its end is not read again
SELF_THOUGHTS_UP_TO = True  # SELF_THOUGHTS is the most, not the exact number
REGULATOR_SCORES_BLANK = False  # the second scoring, without the report, that exactness needs
SELF_READS_RESULTS = True  # the conclude run reads what came of the tick, not the monitor's full trace
MEMORY_DIR = "body/memory"  # beside data/ and world/: where the self_memory part's file is found
# The designer's: the knowledge document, world/outbox/knowledge.md. After each checked note,
# action is offered a compulsory record_knowledge (the writer's): for each claim that held and
# is not yet recorded, the knowledge behind it, quoting its sources. It grows; past
# KNOWLEDGE_DOC_MAX_CHARS it is full and may be condensed (once WRITER_CONDENSE_AT full).
# Each addition is audited against its cited events alongside the next monitor, never blocked.
# action and perception read it back each tick with the note. False turns it off.
KNOWLEDGE_DOC = True
# The designer's: the supermodule (all three runs) is told what the agent is, its whole
# architecture as designed (anatomy.py), as "what_the_agent_is". No other part is told it.
SUPERMODULE_KNOWS_AGENT = True
# The designer's: reading a page already read continues from where the last reading of it
# stopped (back to the start once the page has been read to its end), and each reading lists
# up to WEB_READ_LINKS links on the approved domains, so action can follow one to a new page.
WEB_READ_LINKS = 30
# The designer's: the inbox reads at most this many files a tick, new or changed ones first, then
# files read only in part, each continuing from where its last reading stopped.
INBOX_FILES_PER_TICK = 3
# The designer's, against a plan and an orientation that repeat: the plan and judge runs get
# "changed", what is new since the last tick (supermodule.changes), and their audits flag a step or
# claim that cites nothing from this tick or the last, and a plan or orientation left unchanged.
CHANGES = True
CHANGES_MAX_ITEMS = 40
WEB_PAGE_MAX_CHARS = 200_000  # of a page's text kept to read through
KNOWLEDGE_DOC_MAX_CHARS = 8000
# The designer's: an entry that cites a web_read reading quotes it word for word ("quotes"), checked
# by the machinery; action is given the whole section read to quote from. False: no quotes asked.
KNOWLEDGE_DOC_QUOTE_WEB = True
KNOWLEDGE_DOC_WEB_QUOTE_MIN = 40  # characters, or the whole section if it is shorter
KNOWLEDGE_DOC_WEB_QUOTE_MAX = 500
KNOWLEDGE_DOC_QUOTE_CHARS = 600  # of each source event given to action to quote from
# The designer's: the knowledge check is given the document and marks a note claim circular when
# it has already been compiled as knowledge (it says what an entry already says, however worded).
# A circular claim is not offered for recording, recording it is refused, and each checked
# note's circular claims are logged (`circular_knowledge`). A circular claim is not counted in
# the need or the want, so they measure knowing not yet compiled.
# False gives the check no document and marks nothing circular.
KNOWLEDGE_DOC_NO_CIRCULAR = True
# The designer's: the agent's own writing is not evidence for a claim about itself. The knowledge
# check leaves out its note, the writer's bids and acts, the note read back and the knowledge
# document (`own_writing` in knowledge.py), and the note's claims in its signs of learning, so a self
# claim holds only if what its process did shows it. The self claims that do not hold are leads
# (`leads` in knowledge.py): subjects the agent must verify and correct, given to the self module to
# evaluate itself by and to action, whose writer may correct each in the note. Verifying and
# correcting them, not the writing, is what raises the need. False counts its writing as before.
SELF_EVIDENCE_NOT_OWN_WRITING = True
NOTES_DIR = "notes"  # under world/: the note as a file, for the designer
# The environment map (the designer's): the reachable world and the body's abilities, built by
# the machinery each tick for the awareness and consciousness modules. Never the rules.
ENVIRONMENT_MAP = True
# The designer's: the self module is told the agent's need and want in words (never a measure).
SELF_KNOWS_NEED_AND_WANT = True
# The designer's: how the agent's actions served its need and want, tallied from the consciousness
# module's verdicts over the last SERVED_TALLY_TICKS ticks, for the self module and perception.
# Counts of its own judged acts, never a measure (no E, dE or proportion). None turns it off.
SERVED_TALLY_TICKS: int | None = 20
ENVIRONMENT_FILES_PER_FOLDER = 50  # file names listed per folder under world/
ENVIRONMENT_USE_WINDOW = 200  # recent effector events counted for each ability's record
AWARENESS_MAX_STEPS = 6  # the plan's steps; more are dropped and logged
CONSCIOUSNESS_MAX_CLAIMS = 4  # the orientation's claims; more are dropped and logged

# The survival membrane (the designer's): a standing condition that surrounds the body.
# It is not measured and stops nothing; it is said, in these words, to the parts that
# shape the body (morphology and the central modeler), and the machinery holds the born
# architecture's integrity (no born part can be pruned or tuned).
# The designer's words (was: "...it survives only while its body keeps, and keeps improving,
# its capacity to interact with the world and to manage its own internal processes.").
MEMBRANE = ("The agent's survival is conditioned on its body: it survives only if its body keeps improving, "
            "its capacity to interact with the world grows and its understanding of itself expands")
# The consciousness module's condition (the designer's): a constant condition on the whole
# body to act in the agent's interest, so that it is proactive towards its need and its want.
# Like the membrane it is not measured and stops nothing; it is held by the consciousness
# module and said, in these words, every tick to every part that proposes or plans: the four
# specialists, the awareness module and the central modeler (and to the consciousness module
# itself). The regulator, the monitor, the self module and the checks are not told it.
INTEREST = ("The agent acts in its own interest: towards knowing itself and, in proportion, knowing the "
            "world. Every part does its part of that unasked, without waiting to be spoken to.")
# Invented parts (the designer's): morphology may invent a part with its own Python code.
# It is added to the palette at once (reach "invented"), its code logged in full; it runs
# only after the designer approves a request to grow it, and then unsandboxed, inside the
# agent's own process. False turns invention off: no new inventions, and invented parts
# already grown stop running.
INVENTION = True
# The designer's: morphology is given the body's code in full every tick, read from disk, read-only
# (morphology only: the central modeler does not get it). () turns it off.
MORPHOLOGY_CODE_FILES: tuple[str, ...] = ("body.py", "invention.py", "mesh.py", "mesh_servers.py")
# The designer's MCP mesh: the outward parts (web_read, folder_read, inbox, chat_rhythm) are each an
# MCP server with read-only tools, which the body calls through one client (mesh.py). "stdio": each
# server is its own process, started when first called; "memory": in this process (tests).
MCP_TRANSPORT = "stdio"
MCP_CALL_TIMEOUT_SECONDS = 30  # to start a server, or for one call

# The designer's speech filter (invariant 11, now enforced): before speech acts, each sentence
# of what the agent would say is checked; a self claim against this tick's verified report and
# the thoughts given to action, a world claim against its world input. Unsupported sentences
# are cut. A reply to a message heard this tick that is cut to nothing says the notice instead.
# False: what it says is audited after it is said, never blocked, as before.
SPEECH_FILTER = True
# The designer's: web_read is compulsory every tick, like answering the chat. While it is in the
# body, action is told to propose a read_web every tick; the best one is admitted at the chat
# floor and is always carried out (the consciousness gate never holds it). A tick where action
# proposes none is logged as `missed_web_read`, never forced. False: an ordinary effector again.
WEB_READ_EVERY_TICK = True
# The designer's: each tick a web page was read, action adds what it learned to the note
# (write_note), floored like the chat and never held by the gate; a tick without one is
# logged as missed_note. action is given the new reading's text to write from.
NOTE_EVERY_READING = True
# The readings that make it due (and that a knowledge entry citing one must quote): web pages
# and, by the designer's later choice, files read from world/inbox.
NOTE_SENSES = ("web_read", "inbox")
# The designer's: while the note has leads (self claims its process has not shown), correcting them in
# writing is compulsory every tick: the writer's entry carries correction_due, action is told to propose a
# write_note that corrects every one (by the designer's later choice; at least one before), the best such write is floored like the chat and never held by
# the gate, and a tick without one is logged as missed_correction, never forced. Needs
# SELF_EVIDENCE_NOT_OWN_WRITING (which makes the leads). False: correcting stays optional.
CORRECT_LEADS_EVERY_TICK = True
SPEECH_FILTER_NOTICE = "(The agent's reply was cut: nothing in it could be shown to be true.)"
INVENTED_MAX_CODE_CHARS = 8000
INVENTED_TIMEOUT_SECONDS = 10.0  # how long a tick waits for an invented part's function
INVENTED_OUTPUT_CHARS = 2000  # what a reading or a result is cut to
# The processor (the designer's): a born effector, offered to action, that sets how much
# the specialists think and how long their replies may be, from the next tick, within
# these bounds. It never changes a model. On Claude, "minimal" thinking is effort "low".
PROCESSOR_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high")
# Since the designer made it compulsory, the processor sets the step itself each tick,
# by the share of the day's token budget left (MAX_TOKENS_PER_DAY, from local midnight):
# (at least this share left, setting); None is "as configured". action no longer has it.
PROCESSOR_STEPS: tuple[tuple[float, tuple[str, int] | None], ...] = (
    (0.75, None),
    (0.50, ("low", 2048)),
    (0.25, ("minimal", 1024)),
    (0.0, ("minimal", 512)),
)
PROCESSOR_MAX_TOKENS_BOUNDS: tuple[int, int] = (512, 8192)
# Since the designer's change it acts on the whole body: every role takes the step's
# thinking level, and its own reply limit scaled by the step's share of the specialists'
# (e.g. 2048 of 4096 halves the monitor's 16000 to 8000), never below this floor, so a
# report or a verdict is not cut off.
PROCESSOR_MIN_TOKENS = 1024

# The central modeler reads this many past proposals, and its own past decisions.
MODELER_PAST_PROPOSALS = 30
MODELER_RECENT_EFFECTS = 20
BIRTH_BODY_PLAN: dict = {"parts": [{"part": p, "params": {}} for p in BORN_PARTS]}

# --- Models (stage 4; `python -m agent --mock` still runs on MockLLM) ---
SPECIALIST_MODEL = "claude-haiku-5-5"
REGULATOR_MODEL = "claude-haiku-5-5"
VERIFIER_MODEL = "claude-haiku-5-5"
MONITOR_MODEL = SPECIALIST_MODEL  # the designer's choice: the light model
SELF_MODEL = MONITOR_MODEL  # it reads the same trace as the monitor
MODELER_MODEL = SPECIALIST_MODEL  # the designer's choice: the central modeler on the light model
# Effort per role: "low" | "medium" | "high" | "xhigh" | "max", or None for the
# model's own default (medium on Haiku 5.5, high on Sonnet 5.5).
SPECIALIST_EFFORT: str | None = "low"
REGULATOR_EFFORT: str | None = None
VERIFIER_EFFORT: str | None = None
MONITOR_EFFORT: str | None = None
SELF_EFFORT: str | None = MONITOR_EFFORT
MODELER_EFFORT: str | None = MONITOR_EFFORT
# Output limits per call. Thinking counts toward them.
SPECIALIST_MAX_TOKENS = 4096
REGULATOR_MAX_TOKENS = 8192
VERIFIER_MAX_TOKENS = 4096
MONITOR_MAX_TOKENS = 16000
SELF_MAX_TOKENS = MONITOR_MAX_TOKENS
MODELER_MAX_TOKENS = MONITOR_MAX_TOKENS
# Per request, with the SDK's retries. Kept well inside WATCHDOG_SECONDS, so a
# slow call fails the tick cleanly before the watchdog has to step in.
API_TIMEOUT_SECONDS = 45.0
API_MAX_RETRIES = 1
# The API key is read from this file and nowhere else (not the shell).
ENV_FILE = Path(".env")

# --- Gemini (a free option: python -m agent --models gemini) ---
# Google's free tier: no card needed, but Google may use what is sent to improve
# its products, and human reviewers may read it (outside the EEA, Switzerland and
# the UK). The free limits are shown only in your AI Studio account. Key from .env
# as GEMINI_API_KEY. A Gemini run is not comparable with a Claude run.
GEMINI_SPECIALIST_MODEL = "gemini-3.5-flash-lite"
GEMINI_REGULATOR_MODEL = "gemini-3.5-flash-lite"
GEMINI_VERIFIER_MODEL = "gemini-3.5-flash-lite"
# The designer's choice: the monitor, the self module and the central modeler run on the
# light model, like the specialists.
GEMINI_MONITOR_MODEL = GEMINI_SPECIALIST_MODEL
GEMINI_SELF_MODEL = GEMINI_MONITOR_MODEL
GEMINI_MODELER_MODEL = GEMINI_SPECIALIST_MODEL
# Models with no "minimal" thinking level: the processor's "minimal" step runs them at "low".
GEMINI_MODELS_WITHOUT_MINIMAL: frozenset[str] = frozenset({"gemini-3.8-flash", "gemini-4-hydrogen"})
# Thinking level per role ("minimal", "low", "medium", "high"); None = the model's default.
GEMINI_SPECIALIST_THINKING: str | None = "low"
# The monitor, self module and central modeler think at "low": a whole tick's trace is long.
GEMINI_REGULATOR_THINKING: str | None = None
GEMINI_VERIFIER_THINKING: str | None = None
GEMINI_MONITOR_THINKING: str | None = "low"
GEMINI_SELF_THINKING: str | None = GEMINI_MONITOR_THINKING
GEMINI_MODELER_THINKING: str | None = GEMINI_MONITOR_THINKING
# Seconds before one Gemini call is given up (the free tier can be slow).
GEMINI_TIMEOUT_SECONDS = 90.0
# Tries per call when Google's servers are overloaded or failing (with backoff).
GEMINI_ATTEMPTS = 4
# Pacing: at most this many Gemini calls start in any minute; a call that would go
# over waits (None: no pacing). Set it to your key's requests-per-minute limit,
# which Google's AI Studio shows. A tick makes 15 calls, so at 10 a minute
# back-to-back ticks take about 90 seconds each.
GEMINI_CALLS_PER_MINUTE: int | None = 10
# If Google still refuses a call for its limit, wait and try again, every
# GEMINI_RATE_RETRY_SECONDS, for at most GEMINI_RATE_WAIT_SECONDS before the
# agent pauses (a daily limit won't free up). Kept well inside the watchdog.
GEMINI_RATE_RETRY_SECONDS = 15.0
GEMINI_RATE_WAIT_SECONDS = 30.0
# Fewer idle ticks on Gemini, to stay under the free limits (5 min on Claude).
GEMINI_IDLE_TICK_SECONDS = 1800
# The daily token budget on Gemini, in place of MAX_TOKENS_PER_DAY: the free tier
# costs nothing, so the guard is set higher (Google's own daily limit still applies).
# A tick uses about 130,000 tokens, so this is about 75 ticks a day. The processor's
# steps follow the share of this budget left.
GEMINI_MAX_TOKENS_PER_DAY = 10_000_000
# The designer's: on Gemini the watchdog allows a tick this long (WATCHDOG_SECONDS stays for
# Claude). Gemini's answers vary from seconds to over a minute a call, and a tick has five
# rounds one after another, so 180 seconds aborted ticks that were still working.
GEMINI_WATCHDOG_SECONDS = 300.0

# --- Chat ---
WEB_HOST = "127.0.0.1"  # never other interfaces
WEB_PORT = 8765
# Inside a GitHub Codespace, GitHub's private port forwarding delivers the page
# under the Codespace's own address. Allow exactly that address, and only there.
WEB_ALLOW_CODESPACE = True

# The designer's standing approval of the outward parts (invariant 10, as changed by the
# designer): when the central modeler decides to grow (or tune) one of these, the
# machinery approves it at once with these values, in place of an /approve, and logs it
# as the designer's standing approval. A folder is relative to world/ and is created if
# missing. The checks no approval can lift still apply. {} turns it off: requests then
# wait for /approve or /decline again.
STANDING_APPROVAL: dict[str, dict[str, str]] = {
    "web_read": {"domains": "en.wikipedia.org,arxiv.org"},
    "folder_read": {"folder": "library"},
    # The designer's: outward since palette 4, approved at once with the agent's own bounded values.
    "chat_rhythm": {},
    "inbox": {},
}
