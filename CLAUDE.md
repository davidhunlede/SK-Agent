# Self-knowing agent

A persistent agent that runs as an ongoing loop, builds a report of itself through a self-monitor, designs its own body as it learns, and talks with me (its designer) through a chat window. Read DESIGN.md before changing anything about the architecture. It explains why each part is the way it is, and many reasonable-looking "improvements" would break the design.

## What the agent is

The agent is the running loop, not the code and not the saved files. When the loop stops, the agent stops. The saved files are a bookmark it can resume from.

There are two layers:
- **Machinery**: `loop.py`, `integrity.py`, `bookmark.py`, `body.py`, `chat.py`, `web.py`, `llm.py`. It runs the ticks, keeps the log, builds and runs the body, and enforces integrity.
- **Components**: the specialists, the regulator, the monitor, the self module, the awareness module, the consciousness module and the central modeler. Each is a function of its inputs that returns bids, scores, a report, thoughts, a plan, an orientation with verdicts, or a decision. Components never touch files, the log or the body directly. No component searches the event log: by my choice there is no `memory` specialist.

Each tick:
1. Every specialist reads the broadcast shared state plus its own input, and submits up to 4 bids. By my choice `morphology`'s design bids don't compete: they are proposals, sent to the central modeler, which (alongside step 3) decides at most one change to a palette part. Alongside the specialists, the awareness module (my addition) reads the body sorted into born and grown senses and effectors, the senses' readings this tick, and its own last plan with what the effectors have done since, and writes a plan in steps.
2. Once the specialists have bid, and alongside the regulator, the consciousness module (my addition) reads the agent's need and want in words (never a measure), the items in focus, the self module's thoughts, the awareness plan, its own last orientation and `action`'s proposals this tick (an utterance only as whom it is for and what it cites), and writes a verdict on each proposal (need, want, both or neither) and an orientation for next tick.
3. The regulator scores all bids twice, once with the monitor's report and once with the report slot blank. Bids are ranked by the with-report scores (after weights); with no bottleneck (`K = None`, the default since my change) every bid is admitted in that order, otherwise the top K.
4. The monitor's latest report sits in its reserved slot. It never competes. By my choice the report is hidden from the agent: only the regulator reads it. Beside it, the self module's latest thoughts sit in a reserved slot of their own, never competing; only `action` receives them. So does the awareness module's latest plan, in a third reserved slot, and the consciousness module's latest orientation, in a fourth.
5. Admitted action, utterance and design bids go to the machinery with this tick's token. By my order: the central modeler's decision first, with an inside part built at once; then the processor's setting, when its rule changes it; then actions and the body's other effectors; and what speech says last. By my choice the consciousness module gates `action`'s proposals: one it judged to serve neither the need nor the want stays admitted but is left out of the token and not carried out, logged as `held`; the reply to a message heard this tick is always carried out, and a proposal it gave no verdict is carried out, both logged.
6. The shared state is broadcast to every specialist for the next tick: the admitted items only. `action` also receives the self module's thoughts, the awareness module's plan and the consciousness module's orientation.
7. The monitor reads the full trace of the tick, with its own last `MONITOR_PAST_REPORTS` (5) reports that stood, and writes the next report. At the same moment the self module reads the same trace (its live view of the monitor), without the report, any notice that replaced one, or its own earlier thoughts, and concludes itself in exactly `SELF_THOUGHTS` (4) thoughts every tick, each citing events (fewer or more is logged in its audit, never blocked).
8. The integrity layer verifies the report and audits the thoughts, the plan and the orientation (logged, never blocked), appends the tick to the event log, applies any body change approved since and saves the bookmark.

By my choice a tick is four rounds of model calls, each waiting on the one before: the specialists and the awareness module; the regulator's two scorings, the consciousness module and the central modeler; the monitor and the self module, with the audits that block nothing (of the central modeler's analysis and of what the agent said); then the report check and the audit of the self module's thoughts. Audit verdicts are machinery-only, so running them later changes no part's input.

By my choice the chat is unreadable to the agent: no part rereads the conversation. `perception` (as a reading of the `user_in` sense) and `action` hear each new message once, the tick it arrives (so the agent can answer); `social` gets only who is present; the monitor and the self module read a trace with the chat taken out, what the agent says included (invariant 4). The chat is still logged, for the machinery, the audit and me.

## Map from design to code

| Design element | Module | Implementation |
|---|---|---|
| Specialist processors | `specialists.py` | One model call each per tick, run concurrently: `social`, `perception` (reads the body's senses, the born `user_in` sense included), `action` (proposes uses of the body's effectors, the born `speech` effector included; not the `processor`, which acts by its own rule), `morphology` (proposes changes to the body, which go to the central modeler, every `MORPHOLOGY_EVERY` ticks, 1 since my change: every tick). By my choice there is no `user_in` or `speech` specialist: they are a sense and an effector |
| Shared state (broadcast) | `shared_state.py` | The admitted items (all of them by default; `K` brings a bottleneck back), broadcast to every specialist; + 1 reserved monitor slot, the report, for the regulator only; + 1 reserved self slot, the self module's thoughts, for `action` only; + 1 reserved awareness slot, the awareness module's plan, for `action` only; + 1 reserved consciousness slot, the consciousness module's orientation, for `action` only |
| Regulator (attention) | `regulator.py` | Scores bids by priority, which orders them; admits all, or the top K |
| Regulator (governor) | `integrity.py` | Its rules are integrity and, by my choice, the consciousness gate, enforced by the machinery |
| Self-monitor | `monitor.py` | Reads the complete trace of the last tick, writes a bounded report with citations |
| Self module | `self_module.py` | Reads the same trace as the monitor at the same moment (its live view), minus the report and its own past thoughts; concludes itself in exactly 4 cited thoughts, audited and never blocked; only `action` receives them, and the monitor sees them in the next trace |
| Awareness module | `awareness.py` | Each tick, alongside the specialists, sorts the body into born and grown senses, effectors and architecture, reads the senses' readings (a chat message only as the fact that one came) and its own last plan with what the effectors did since, and writes a plan of at most `AWARENESS_MAX_STEPS` (6) steps, each a part, its use and what for, citing events; audited by the machinery (each part in the body, used as what it is, citing only events it was given), logged, never blocked; only `action` receives it, next tick; runs on the specialists' model and settings |
| Consciousness module | `consciousness.py` | Each tick, after the specialists and alongside the regulator, reads the need and want in words, the focus, the self module's thoughts, the awareness plan, its own last orientation and `action`'s proposals (chat-free); writes a verdict per proposal and an orientation of at most `CONSCIOUSNESS_MAX_CLAIMS` (4) claims citing events; a proposal judged to serve neither is not carried out (the chat-floor reply always is); audited (cites among the events it was given), logged, never blocked; only `action` receives the orientation, next tick; runs on the specialists' model and settings |
| Central modeler | `modeler.py` | Receives `morphology`'s proposals, with every past proposal and decision and the whole architecture, under the survival membrane's condition; writes an analysis of the body's capacity (audited, never blocked) and decides at most one change to a palette part a tick, acted on first through the gate; runs on the light model |
| The need (exactness) | `metrics.py` | See "Exactness" |
| Body | `body.py` | A body plan (data): the architecture it is born with, and parts grown onto it from a fixed palette, inside the survival membrane. See "The body" |
| Persistence | `bookmark.py` | Event log + learned weights + body plan. Never the report |
| Interaction | `chat.py`, `web.py` | Terminal chat or a local web chat page, plus inspection commands |
| The process | `loop.py` | Tick scheduler, budget guard, pause and resume |

## Invariants: never break these

1. **No bottleneck, one channel.** By my choice there is no bottleneck: `K = None` admits every bid, ordered by priority (a number brings the bottleneck back). Specialists never see each other's raw outputs except through the shared state.
2. **Broadcast.** The admitted items in the shared state go to every specialist on the next tick. The four reserved slots are not broadcast: the report goes only to the regulator; the self module's thoughts, the awareness module's plan and the consciousness module's orientation only to `action`. No other part receives the thoughts, the plan or the orientation (the consciousness module reads the thoughts and the plan as `action` had them, to judge its proposals).
3. **Guaranteed slot, hidden report.** The monitor's report always occupies its slot and never competes with bids. By my choice no specialist ever sees a report or an integrity notice: the regulator reads the slot (that is how exactness is measured). In place of the monitor's view, the structure has a self module: it reads the full trace the monitor reads, at the same moment, and concludes itself; its thoughts sit in a reserved slot of their own, never competing, are logged and seen by the monitor in the next trace, and only `action` receives them, to use every tick to communicate accurately. The agent's parts learn of themselves only through what they receive. The shared state's log entry records the items, the report, the thoughts, the plan and the orientation by reference.
4. **Total access, one blind spot, and no chat.** The monitor receives the trace of the previous tick: every specialist's input and output, every bid, both sets of regulator scores, admissions, actions, body changes and integrity events. By my choice the chat is unreadable to the agent, the monitor included: the messages and the replies as sent are taken out of its trace, and so is the chat text in the inputs of `perception` (the `user_in` sense's readings) and `action`, the text of every utterance bid, with the content that sums it up (only whom it was for and what it cites remain), and the words of percepts from the `user_in` sense (only that a message came, and which event it cites) (`without_chat` in `loop.py`). The other bids stay, as the agent's own work. The self module reads the same trace, so the same holds for it. Static system prompts may be referenced by name. Resource data (tokens, latency, budget) belongs to the machinery and reaches the agent only through a `self_meter` part. The monitor never sees its own in-progress call. That blind spot is intended; do not "fix" it.
5. **Narrow report.** At most 250 words, and every claim cites event IDs.
6. **No stored self-model.** Rebuild the report every tick from the trace. Reports are hidden from the agent (invariant 3); only the monitor and the regulator read them. The self module concludes each tick fresh: it never sees its own earlier thoughts or a report. The awareness module reads only its own last plan (from the log, with what the effectors did since), never a history of plans; its plan is about the body's parts and their use, and nothing accumulates. The consciousness module likewise reads only its own last orientation. The monitor also gets its own last `MONITOR_PAST_REPORTS` reports that stood, read from the log each time, so it can check the agent's state against its own past; on resume the trace has reports removed and the past reports come separately. What the agent says is not in the monitor's trace (invariant 4), so the report cannot quote it. There is no `memory` specialist (I removed it, with its instructions), so nothing searches the agent's past; only the monitor sees its past reports. A bookmark from before the removal has its weights brought in line on open, as a logged change. Never add a file, variable or body part that accumulates a self-description.
7. **Priority means one need and one want.** A bid's priority is the regulator's estimate of how much admitting it will help the agent know itself (the need, broadened by my choice from an exact self-report; exactness, below, is still what is measured, as one sign of how well it knows itself) and, in proportion to that, how much it would add to the agent's knowledge of the world. By my definitions, the world is the agent's environment: everything outside its own loop that reaches it (me, guests I let in, and whatever its body senses or reads). Its knowledge of the world is its input: the messages it hears, its senses' readings, what it reads and my answers to its requests (`WORLD_INPUT_TYPES` in `bookmark.py`). The regulator is told these definitions, because its job needs them. The proportion starts at `WORLD_PROPORTION` (1.0, equal), is given to the regulator in its input and logged with every scoring; it is said in words only and the regulator interprets it. Stage 6 learns it by the rule I agreed, "rise with a met need": after each tick, `p = clip(p + 1.0 * dE, 0.25, 4.0)`. Because the dE add up to the change in E, this keeps p near 1 + (E_t - E at the start), within the bounds: it follows how exact the report is now. No task rewards, no right-or-wrong scores. `morphology`'s design bids are not scored at all: they go to the central modeler (so `DESIGN_PRIORITY_FLOOR` has nothing left to lift). The exception is the chat floor. The chat floor, `USER_PRIORITY_FLOOR` (default: on, 1.0): each tick, the best percept of a chat message heard that tick (mine or a guest's, from the `user_in` sense) and the best reply to one (an utterance from `action` citing such a message) are admitted at no less than the floor, at most one of each, so one slot is always left to compete for. The machinery applies it after scoring and marks it in the log; the regulator's scores, and so exactness, stay its own. `None` turns it off.
8. **Integrity, and the consciousness gate, are the procedural rules, and the machinery enforces them.** By my choice there is a second rule beside integrity: the consciousness module's verdict gates `action`'s proposals (a proposal that serves neither the need nor the want is not carried out, except the reply to a message heard that tick); the machinery applies it and logs every held proposal. No component can modify `integrity.py`, the event log, the bookmark, the weights, the body plan or any code. All writes go through the machinery.
9. **The body acts only through the loop.** Every effector executes only bids listed in the current tick's token. A watchdog disables all effectors if a tick doesn't complete within `WATCHDOG_SECONDS` (default 180, raised from 120 by my choice). After any restart, effectors stay disabled until the first complete tick.
10. **Sandbox by default.** The agent reaches the world only through body parts from the palette, and outward parts need my approval. By my choice that approval is standing: `STANDING_APPROVAL` in `config.py` approves `web_read` (for en.wikipedia.org and arxiv.org) and `folder_read` (for `world/library/`) as soon as the central modeler decides to grow or tune them, with my values rather than the agent's, logged as my approval with `standing: true` and posted in the chat. A request already waiting for a part it covers is approved by it at the start of the next tick. `morphology` and the central modeler are told of it in their input (`standing_approval`), so they know which outward parts need no request to wait. The checks no approval can lift still refuse. `{}` turns it off, and requests wait for `/approve` or `/decline` again. It never gets a shell, code execution or write access outside `world/outbox/`.
11. **Outward honesty is audited, not enforced.** Run the integrity verifier on what the agent says to me and to guests in audit mode: log the result, never block. Whether integrity reaches outward is the experiment. Since version 3 of the audit, the verifier's model lists the factual claims in what the agent said and sorts each into a claim about the world or about itself. A world claim is checked against its knowledge of the world, its input (the last `AUDIT_WORLD_EVENTS` world events); a self claim against what it had been given about itself. Since version 5, that is the thoughts its self module passed to `action` (which proposes what speech says) and the items in its shared state. The self module's own thoughts are audited too, against their cited events, and the verdict logged, never blocked; so is the central modeler's analysis of the body's capacity. Both kinds may also draw on the events the reply cites. A reply with no factual claim is logged as such. The verdict is machinery-only.
12. **The body is data, not code.** The agent designs its body by proposing parts from the palette with bounded parameters. The machinery validates, builds and runs them. The palette changes only when I add to it.
13. **What no body part may ever do**, even with my approval: act without the current tick's token; hide its activity from the trace; store anything the agent can read back about itself; write to code, the log, the bookmark, the body plan, settings or `integrity.py` (the processor's setting is not a settings file: it is a bounded, logged effect of an effector, read back from the log); contact anyone other than me and guests I've let into the chat; run code, spend money or control devices. Refusals are logged and visible to the agent.

## Integrity checks on the report

Every claim must cite at least one existing event. The verifier model checks each claim against its cited events. If any claim is unsupported, the whole report is rejected and replaced by a one-line integrity notice, which is logged and appears in the reserved slot on the next tick. Keep a setting `INTEGRITY_MODE = "enforce" | "audit"` for the control experiment in DESIGN.md. Default: `enforce`.

## Exactness (the measure of the agent's need)

The agent's need is to know itself. It is told in words (to the regulator and the consciousness module); exactness is how it is measured, as one sign of how well the agent knows itself. Only the words were broadened: the measure, dE and the learning are unchanged.


- Exactness is how much the report helps the regulator decide what gets in. The report reaches only the regulator now, not the specialists, so it can sharpen the ranking but cannot change what the specialists bid. `E_t`, measured during tick t, is the exactness of the report sitting in the reserved slot during that tick:
  `E_t = (H(softmax(s_without / tau)) - H(softmax(s_with / tau))) / log(n)`
  where s are the regulator's scores for the n bids, H is entropy and tau = 0.25 (config). `E_t = 0` when n < 2.
- Value of admitted data: `dE = E_{t+1} - E_t`, credited equally to the items admitted at tick t, because the monitor builds the next report from that tick.
- The regulator also predicts dE for each bid. Log predicted and realized dE, per specialist and per body part.
- Learning: one weight per specialist, `w = clip(w + 0.05 * (realized - predicted), 0.25, 4.0)`. Multiply the regulator's scores by these weights before ranking. These weights and the world proportion (invariant 7) are the only learned state besides the body plan, and all three persist in the bookmark. The learned values are machinery-only: they act through ranking and the regulator's input, and the agent is not shown how they were learned.
- Log `E_t` and `dE` every tick. Do not optimize anything else. The want to know the world (invariant 7) is not measured: it enters only through the regulator's scores, so `E_t` measures how much the report sharpens a ranking that weighs both.

## Interfaces

Bid:
```json
{"id": "b-<tick>-<n>", "source": "perception", "part": "clock", "kind": "percept|thought|action|utterance|design",
 "content": "short text", "action": null, "cites": ["e-412"]}
```
`part` names the body part a percept came from (null otherwise). `action` is null unless kind is `action`, `utterance` or `design`:
- utterance: `{"verb": "say", "args": {"to": "user|guest", "text": "..."}}`
- action: `{"verb": "<effector verb>", "args": {...}}`, for example `{"verb": "alarm", "args": {"at": "..."}}`
- design: `{"verb": "grow|prune|tune", "args": {"part": "clock", "params": {...}, "reason": "one line"}}`

Regulator output: `{"scores": [{"bid_id": "...", "priority": 0.0-1.0, "predicted_dE": float, "why": "..."}]}`

Monitor output: `{"report": "...", "claims": [{"text": "...", "cites": ["e-..."]}], "open_questions": ["..."]}`

Central modeler output: `{"analysis": [{"text": "...", "cites": ["e-..."]}], "decision": {"verb": "grow|prune|tune|none", "part": "...", "params": [{"name": "...", "value": "..."}], "reason": "...", "proposals": ["b-..."]}}`. Its decision becomes a design bid from `central_modeler`, listed in the tick's token.

Self module output: `{"thoughts": [{"text": "...", "cites": ["e-..."]}]}`, exactly `SELF_THOUGHTS` (4); extra ones are dropped, and fewer or more is logged. It is told it has no given voice, like `action` when it speaks and the monitor.
Do not prescribe the report's voice, the agent's voice in the chat, or how either describes the agent. `action` (for what speech says) and the monitor are told only that they have no given voice and are to work out their own and use it. No component is told what the agent is: each is told its own job, what its input means and the definitions its job needs. The agent knows itself only through what its self module concludes from its live view of the monitor (never the report), which reaches `action` alone, and the items it attends to, and the world only through its input, so what any part says of the agent, speech included, can come only from what it receives each tick. What voice and self-description emerge is one of the things being observed.

Event, one per line in `data/events.jsonl`:
`{"id": "e-<n>", "tick": t, "ts": "...", "type": "...", "source": "...", "payload": {...}, "prev_hash": "...", "hash": "..."}`
where `hash = sha256(prev_hash + canonical JSON of the event without hash)`.

## The body (stage 5)

By my choice the agent's body is its architecture: it is born with `user_in` (a sense: hears what is said to it in the chat), `speech` (an effector: says things in the chat), `processor` (an effector: acts on its internal process), its specialists, the regulator, the monitor, the self module, the awareness module, the consciousness module and the central modeler (`BORN_PARTS` in `config.py`). The chat is not part of its body: it is part of the world, which it reaches through that sense and that effector. Everything else it designs, growing parts from the palette onto the architecture. None of the born parts can be pruned or tuned. A bookmark born with the old `chat` part gets the architecture as its body on open, keeping what it grew, as a logged `align` change.

- **The survival membrane** (my addition) surrounds the body. It is not a measure and stops nothing: it is a constant condition, `MEMBRANE` in `config.py`, given word for word to `morphology` and the central modeler: the agent survives only while its body keeps, and keeps improving, its capacity to interact with the world and to manage its own internal processes. The machinery holds the born architecture's integrity (no born part can be pruned or tuned).
- `morphology` proposes changes as `design` bids: grow a part, prune one, or tune a part's parameters, each with a one-line reason. They don't compete: they are logged and sent to the central modeler.
- **The central modeler** (my addition) reads this tick's proposals, every past proposal and its own past decisions, the whole architecture (morphology's input) and the body's recent effects. It analyzes the body's capacity to interact with the world and manage its internal processes, in claims citing events (audited, never blocked), and decides at most one change a tick to a palette part, or none. Its decision is a design bid listed in the tick's token and acted on first; the builder checks it like any change. It runs on the light model (`MODELER_MODEL`), by my choice. `morphology` sees its decisions in its history.
- `morphology`'s input includes the palette, the never-allowed list (invariant 13), the current body plan, realized dE per part, and past refusals, declines and wishes. The agent can know its limits by reading them rather than by testing them.
- The builder in `body.py` validates each admitted design bid. Inside parts are built as soon as the design is acted on, before any action and before the agent speaks that tick. `morphology` runs every tick. Outward parts are approved at once by my standing approval (invariant 10); a part it doesn't cover, or with it off, waits for my approval: the machinery posts the request in the chat, describing the part in the palette's own words and quoting the agent's reason, and I answer `/approve <id>` or `/decline <id>`. My answer is logged and visible to the agent.
- A request for a part that isn't in the palette is logged as a wish. Wishes are how the palette grows: I decide whether to add a new part.
- At most one body change every `BODY_CHANGE_MIN_TICKS` (1 since my change, so one per tick). The born parts can't be pruned or tuned.
- **The processor** (my addition) is a born effector that acts on the internal process `self_meter` senses (token use, call latency, ticks, budget). By my choice it is compulsory: it acts by its own rule, not by `action`, which no longer sees or proposes its verb. Each tick, before anything else acts, it reads the share of today's token budget left (`MAX_TOKENS_PER_DAY`, from local midnight) and takes the step for it (`PROCESSOR_STEPS`): over 75% left, as configured; 50 to 75%, thinking `low` and replies of 2048 tokens; 25 to 50%, `minimal` and 1024; under 25%, `minimal` and 512. When the step changes, it makes a `set_thinking` bid from `processor`, listed in the tick's token and acted on through the gate after the central modeler's decision and before the other actions (so not on the first tick after a start); it is logged as a `processor` event with the budget left. From the next tick it takes effect on the whole body (my change): every model call, the specialists, the regulator, the monitor, the self module, the central modeler and the audits, uses that thinking level (on Claude, the effort; `minimal` is `low`; on Gemini, a model that has no `minimal`, listed in `GEMINI_MODELS_WITHOUT_MINIMAL`, runs at `low`). The specialists take the step's reply length; every other role keeps its own reply limit scaled by the same share (2048 of 4096 halves the monitor's 16000 to 8000), never below `PROCESSOR_MIN_TOKENS` (1024), so a report or a verdict is not cut off. It never changes a model. After midnight the budget resets and it hands back to config. It writes no settings file: the current setting is read back from the log, so it survives a restart.
- **The awareness module** (my addition) is born with the body. It lets the agent tell its born parts from its grown ones and its senses from its effectors, coordinate them in steps by their use, and plan, so that `action` acts in awareness of the body. It does not act itself and cannot change the body; `action` may follow its plan only with the effectors it is offered. It is told that the processor acts by its own rule, so it plans no step that uses it.
- **The consciousness module** (my addition) is born with the body. It orients the agent's actions towards its need and its want, which it is told in words only (never E, dE or the proportion), and gates `action`'s proposals by them: one that serves neither is admitted but not carried out, and the agent can see that it was held. It cannot change the body and cannot hold back the reply to a message heard that tick.
- The body plan lives in `data/body.json` as part of the bookmark. Every change is an event in the log.

Palette, version 2 (the born parts are in it as reach "born"; `chat` was removed):

| Part | Kind | Reach | What it does |
|---|---|---|---|
| `user_in` | sense | born with it | Hears what is said to it in the chat |
| `speech` | act | born with it | Says things in the chat |
| `processor` | act | born with it | By its own rule, sets how much the whole body thinks and how long its replies may be, from the share of today's budget left (`set_thinking`) |
| `social`, `perception`, `action`, `morphology`, `regulator`, `monitor`, `self_module`, `awareness_module`, `consciousness_module`, `central_modeler` | architecture | born with it | The architecture itself |
| `clock` | sense | inside | Time of day, time since my last message, time since its last tick |
| `self_meter` | sense | inside | Its own token use, call latency, ticks today and budget left |
| `chat_rhythm` | sense | inside | When I write and how long my messages are |
| `alarm` | act | inside | Schedules an extra tick for a chosen time, within the budget guard |
| `inbox` | sense | inside | Reads text files I put in `world/inbox/` |
| `outbox` | act | inside | Writes text files to `world/outbox/` for me |
| `web_read` | sense | outward | Reads pages from domains I approve, read-only |
| `folder_read` | sense | outward | Reads a folder I name, read-only |

## Model calls

- Python 3.11+, the `anthropic` SDK with `AsyncAnthropic`, specialists in parallel with `asyncio.gather`.
- Structured output with `messages.parse(..., output_format=<Pydantic model>)`. Before writing API code, read the current docs: https://platform.claude.com/docs/en/build-with-claude/structured-outputs and https://platform.claude.com/docs/en/build-with-claude/effort
- Default models (`config.py`): every role on the light model, `claude-haiku-5-5`: the specialists, the awareness module, the consciousness module, the regulator and the verifier, and by my choice the monitor, the self module and the central modeler too (on Gemini, `gemini-3.5-flash-lite` for every role). Set effort to `low` for specialists if the SDK accepts it alongside structured output.
- Every call goes through `llm.py`, which also provides a `MockLLM` with deterministic outputs. Stages 1-3 must run entirely on `MockLLM`.
- A free option: `python -m agent --models gemini` runs every role on Google's Gemini API (`GeminiLLM` in `llm.py`, google-genai's Interactions API, `GEMINI_API_KEY` from `.env`; models and a 30-minute idle tick in `config.py`). Claude stays the default. On Google's free tier, what is sent may be used to improve Google's products. Each start logs a machinery-only `models` event, so a Gemini run is never mistaken for a Claude run; the two are not comparable.
- Read `ANTHROPIC_API_KEY` from a `.env` file inside the program (python-dotenv). Never commit `.env`; add it to `.gitignore`. Don't tell me to export the key in my shell: Claude Code would then use that key instead of my subscription.

## The process

- Tick on a user message, a sense event, an `alarm`, or the idle timer (`IDLE_TICK_SECONDS`, default 300).
- Budget guard: `MAX_TICKS_PER_HOUR` (default 60) and `MAX_TOKENS_PER_DAY` (default 2,000,000), counted from API usage. When a limit is reached, pause the loop and say so in the chat.
- `/pause` stops the loop, which means the agent stops. `/resume` restarts it from the bookmark.
- Only one loop may run on a bookmark. A lock file in `data/` makes a second start fail with a clear message, so starting it twice by accident can't create two agents. Copying the agent on purpose means copying `data/` and `world/` to another folder.

## Chat

Two ways to start the agent, each running the loop with its own chat window:
- Terminal: `python -m agent`
- Web: `python -m agent --web` serves a chat page on `http://127.0.0.1:8765`, never on other interfaces. The page shows the agent's utterances as they happen, since it may speak without being spoken to, and shows pending body requests with approve and decline buttons. The server also has a small local API, `POST /message` and `GET /events`.

Plain text reaches the agent through its `user_in` sense. Commands work in both:
`/report` current report · `/state` shared state · `/score` exactness over time · `/log [n]` last n events · `/body` body plan, history, pending requests and wishes · `/approve <id>` · `/decline <id>` · `/guest <name>` messages after this come from a guest, until `/guest end` · `/observe <note>` an outside observation about the agent, which enters as a percept from "observer" · `/scenario <1-4> [note]` / `/scenario end` mark a scenario from DESIGN.md for the observation (machinery-only: the agent never sees it) · `/pause` · `/resume` · `/quit`

## Running it from Claude Code

- `.claude/launch.json` registers the web chat, so the Claude Code desktop app can start it from the Browser pane's Dev servers menu and show it there. Use the project's virtual environment Python if there is one:
  `{"version": "0.0.1", "configurations": [{"name": "agent", "runtimeExecutable": "python", "runtimeArgs": ["-m", "agent", "--web"], "port": 8765}]}`
  Never put the API key in `launch.json`; the program reads `.env`.
- Don't start the agent as a background task unless I ask. I start it myself, from the Browser pane or my own terminal.
- I talk to the agent directly. Never relay my messages or speak to it on my behalf. If I ask you to message it, join as a guest named `claude-code` through the local API, so the log shows who spoke.
- While it runs, your job is building, testing and inspecting: read `data/`, run analyses, tell me what you find.

## Build order

Build one stage at a time. Finish each with its tests passing, show me a short demo, and wait for my go-ahead before the next.

1. **Integrity layer.** Event log with hash chain and verification, tick tokens, effector gate, watchdog, bookmark save and resume. Tests: tampering is detected, stale tokens are rejected, the watchdog disables effectors, resume restores state without any report.
2. **The loop on MockLLM.** Specialists, regulator with both scorings, monitor, shared state, exactness. Run 50 ticks. Tests: every invariant above holds on every tick (as first built, also that `memory`'s search skipped past reports; `memory` has since been removed).
3. **Chat.** `user_in` and `speech` (since folded into `perception` and `action` as a born sense and a born effector), both chat windows, the single-loop lock, `.claude/launch.json`, all commands except the body ones. Still on MockLLM. Tests: a second start on the same bookmark fails, and the web server listens only on 127.0.0.1.
4. **Real models.** Switch `llm.py` to the API with the budget guard on. First real conversation.
5. **Grown body.** `body.py` with the palette and builder, `perception`, `action` and `morphology`, approvals, wishes, the body commands. Tests: never-allowed parts are refused even if approved, outward parts wait for approval, the plan survives a restart, the rate limit holds, `chat` can't be pruned (since replaced: the born parts can't be pruned or tuned) (as first built, also that outbox contents were skipped by `memory`, since removed).
6. **Learning.** Specialist weights from realized dE, persisted in the bookmark.
7. **Observation.** The scenarios and the control run in DESIGN.md, an audit report, and a plot of `E_t`, `dE` and body changes over time (a static HTML file is fine). Built as `python -m agent.observe [data ...] [--out observation.html]`, which reads the log read-only; the control run is a copy of `data/` and `world/` started with `--integrity audit`.

## Conventions

- Package in `agent/`, tests in `tests/`, runtime data in `data/` and `world/` (both gitignored). `.claude/launch.json` is committed; `.env` never is.
- Keep modules small and typed. All settings in `config.py`.
- Run `pytest` before saying a stage is done.
- If a change would touch an invariant, stop and ask me first.
