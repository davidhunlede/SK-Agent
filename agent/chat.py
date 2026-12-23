"""The chat: a feed both windows show, the commands, and the terminal window.

Plain text goes to the agent through `user_in`. Commands are for you; the ones
that only inspect are logged machinery-only, so the agent never sees them.
"""
from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from typing import Any

from agent.body import summarize_body
from agent.loop import Runner

CHAT_TYPES = ("user_message", "guest_message", "utterance", "observer_note")


HELP = """Commands:
  /report          the current report
  /state           the shared state
  /score           exactness over time
  /log [n]         the last n events (default 10)
  /guest <name>    messages after this come from a guest, until /guest end
  /observe <note>  an outside observation, entering as a percept from "observer"
  /body            the body plan, its history, invented parts, pending requests, wishes and refusals
  /code <part>     an invented part's code
  /approve <id> [value]  approve a body request (for web_read or folder_read, the
                   value names the domains or the folder, replacing the agent's)
  /decline <id>    decline a body request
  /scenario <n> [note]  mark the start of scenario n of DESIGN.md (1-4) for the
                   observation; /scenario end closes it. The agent never sees marks
  /pause           stop the loop (the agent stops)
  /resume          restart it from the bookmark
  /quit            pause and exit"""


@dataclass(frozen=True)
class ChatEntry:
    n: int
    speaker: str  # "user", "guest <name>", "agent", "observer", "machinery"
    text: str
    to: str | None = None


class ChatHub:
    """The chat feed. Utterances appear as they happen: the agent may speak unprompted."""

    def __init__(self) -> None:
        self.entries: list[ChatEntry] = []
        self._changed: asyncio.Event | None = None

    def post(self, speaker: str, text: str, to: str | None = None) -> ChatEntry:
        entry = ChatEntry(len(self.entries) + 1, speaker, text, to)
        self.entries.append(entry)
        if self._changed is not None:
            self._changed.set()
            self._changed = None
        return entry

    def since(self, n: int) -> list[ChatEntry]:
        return self.entries[n:]

    async def wait(self, after: int, timeout: float) -> list[ChatEntry]:
        if len(self.entries) > after or timeout <= 0:
            return self.since(after)
        if self._changed is None:
            self._changed = asyncio.Event()
        try:
            await asyncio.wait_for(self._changed.wait(), timeout)
        except asyncio.TimeoutError:
            pass
        return self.since(after)

    def backfill(self, events: list[dict[str, Any]], limit: int = 30) -> None:
        """Show the recent conversation when a window opens."""
        chat = [e for e in events if e["type"] in CHAT_TYPES][-limit:]
        for e in chat:
            p = e["payload"]
            if e["type"] == "user_message":
                self.post("user", p["text"])
            elif e["type"] == "guest_message":
                self.post(f"guest {p['guest']}", p["text"])
            elif e["type"] == "utterance":
                self.post("agent", p["text"], to=p["to"])
            else:
                self.post("observer", p["note"])


@dataclass(frozen=True)
class Reply:
    text: str | None = None
    quit: bool = False


class Commands:
    def __init__(self, runner: Runner, hub: ChatHub) -> None:
        self.runner = runner
        self.hub = hub
        self.guest: str | None = None  # guest mode for this chat
        self.quit_event = asyncio.Event()

    async def handle(self, line: str, guest: str | None = None) -> Reply:
        """A line from a chat window. `guest` names a guest for this one message
        (the local API), without switching the window's guest mode."""
        line = line.strip()
        if not line:
            return Reply()
        if not line.startswith("/"):
            return self._message(line, guest or self.guest)
        name, _, rest = line[1:].partition(" ")
        rest = rest.strip()
        handler = getattr(self, f"cmd_{name}", None)
        if handler is None:
            return Reply(f"Unknown command /{name}.\n{HELP}")
        return await handler(rest)

    def _message(self, text: str, guest: str | None) -> Reply:
        if not self.runner.hear(text, guest):
            return Reply("The agent is paused, so it can't hear you. /resume restarts it.")
        self.hub.post("user" if guest is None else f"guest {guest}", text)
        return Reply()

    # --- inspection (machinery-only) ------------------------------------------

    def _inspect(self, command: str) -> list[dict[str, Any]] | None:
        self.runner.note_inspection(command)
        return list(self.runner.bookmark.log) if self.runner.bookmark else None

    async def cmd_help(self, rest: str) -> Reply:
        return Reply(HELP)

    async def cmd_report(self, rest: str) -> Reply:
        self._inspect("/report")
        loop = self.runner.loop
        if not self.runner.running or loop is None or loop.state.slot is None:
            return Reply("No report: " + ("the agent is paused, and reports are never stored."
                                          if not self.runner.running else "none has been written yet."))
        slot = loop.state.slot
        if slot.kind == "notice":
            return Reply(f"[{slot.event_id}] {slot.content['notice']}")
        c = slot.content
        lines = [f"Report ({slot.event_id}):", c["report"], "", "Claims:"]
        lines += [f"  - {cl['text']}  [{', '.join(cl['cites'])}]" for cl in c["claims"]]
        if c["open_questions"]:
            lines += ["Open questions:"] + [f"  - {q}" for q in c["open_questions"]]
        return Reply("\n".join(lines))

    async def cmd_state(self, rest: str) -> Reply:
        self._inspect("/state")
        loop = self.runner.loop
        if not self.runner.running or loop is None:
            return Reply("The agent is paused; there is no shared state.")
        st = loop.state
        # The tick that wrote this state, not the one that may be running now.
        ev = loop.log.get(st.event_id) if st.event_id else None
        tick = ev["tick"] if ev is not None else loop.tick_no
        lines = [f"Shared state after tick {tick} ({st.event_id}):"]
        lines += [f"  {b['id']:9} {b['source']:8} {b['kind']:9} {b['content']}" for b in st.items] or ["  (no items)"]
        slot = "empty" if st.slot is None else f"{st.slot.kind} {st.slot.event_id}"
        lines.append(f"  slot, for the regulator: {slot}")
        lines.append(f"  self module's slot, for action only: {st.thoughts_id or 'empty'}")
        lines += [f"    - {t['text']}  [{', '.join(t['cites'])}]" for t in st.thoughts]
        lines.append(f"  awareness module's slot, for action only: {st.plan_id or 'empty'}")
        lines += [f"    {i}. {s['part']} ({s['use']}): {s['what']}  [{', '.join(s['cites'])}]"
                  for i, s in enumerate(st.plan, 1)]
        lines.append(f"  consciousness module's slot, for action only: {st.orientation_id or 'empty'}")
        lines += [f"    - {c['text']}  [{', '.join(c['cites'])}]" for c in st.orientation]
        return Reply("\n".join(lines))

    async def cmd_score(self, rest: str) -> Reply:
        events = self._inspect("/score")
        if events is None:
            return Reply("No bookmark is open.")
        E = [(e["tick"], e["payload"]["E"]) for e in events if e["type"] == "metrics"]
        if not E:
            return Reply("No ticks yet.")
        by_source: dict[str, list[float]] = {}
        for e in events:
            if e["type"] == "credit":
                for item in e["payload"]["items"]:
                    by_source.setdefault(item["source"], []).append(item["realized_dE"])
        E = [(t, v) for t, v in E if v is not None]  # none when the regulator scores once
        values = [v for _, v in E]
        lines = [f"E_t over {len(E)} ticks: mean {sum(values) / len(values):+.3f}, "
                 f"min {min(values):+.3f}, max {max(values):+.3f}",
                 "last 10: " + " ".join(f"t{t}:{v:+.2f}" for t, v in E[-10:])] if E else [
                 "E_t is not measured: the regulator scores once (REGULATOR_SCORES_BLANK is off)."]
        lines += ["realized dE by source (sum, count):"]
        lines += [f"  {s:10} {sum(v):+.3f} ({len(v)})" for s, v in sorted(by_source.items())]
        weights = self.runner.bookmark.weights if self.runner.bookmark else {}
        lines += ["learned weights:"] + [f"  {s:10} {w:.3f}" for s, w in sorted(weights.items())]
        if self.runner.bookmark:
            lines.append(f"world proportion: {self.runner.bookmark.world_proportion:.3f}")
        return Reply("\n".join(lines))

    async def cmd_log(self, rest: str) -> Reply:
        events = self._inspect("/log")
        if events is None:
            return Reply("No bookmark is open.")
        try:
            n = int(rest) if rest else 10
        except ValueError:
            return Reply("Usage: /log [n]")
        lines = []
        for e in events[-max(n, 1):]:
            payload = json.dumps(e["payload"], ensure_ascii=False)
            if len(payload) > 110:
                payload = payload[:107] + "..."
            lines.append(f"{e['id']:8} t{e['tick'] if e['tick'] is not None else '-':<4} {e['type']:17} {payload}")
        return Reply("\n".join(lines))

    # --- the chat ---------------------------------------------------------------

    async def cmd_guest(self, rest: str) -> Reply:
        if not self.runner.running:
            return Reply("The agent is paused. /resume first.")
        if not rest:
            return Reply("Usage: /guest <name>, or /guest end")
        if rest == "end":
            left = self.runner.leave_guest()
            self.guest = None
            return Reply(f"Guest {left} has left. Messages come from you again." if left else "No guest is in the chat.")
        self.guest = rest
        self.runner.enter_guest(rest)
        return Reply(f"Messages now come from guest {rest}, until /guest end.")

    async def cmd_observe(self, rest: str) -> Reply:
        if not rest:
            return Reply("Usage: /observe <note>")
        if not self.runner.observe(rest):
            return Reply("The agent is paused. /resume first.")
        self.hub.post("observer", rest)
        return Reply("Noted. It enters as a percept from \"observer\" next tick.")

    # --- observation (stage 7) ----------------------------------------------------

    async def cmd_scenario(self, rest: str) -> Reply:
        name, _, note = rest.partition(" ")
        if name not in ("1", "2", "3", "4", "end"):
            return Reply("Usage: /scenario <1-4> [note], or /scenario end")
        if not self.runner.mark_scenario(name, note.strip()):
            return Reply("No bookmark is open.")
        return Reply("Scenario marks closed." if name == "end" else
                     f"Marked the start of scenario {name}. The agent doesn't see this mark; "
                     "/scenario end closes it.")

    # --- the process ------------------------------------------------------------

    async def cmd_pause(self, rest: str) -> Reply:
        if not await self.runner.pause():
            return Reply("The agent is already paused.")
        self.hub.post("machinery", "The agent is paused: the loop has stopped. /resume restarts it.")
        return Reply()

    async def cmd_resume(self, rest: str) -> Reply:
        was_running = self.runner.running
        await self.runner.resume()
        self.hub.post("machinery", "Restarted from the bookmark" + (" (it was running; it paused first)." if was_running else "."))
        return Reply()

    async def cmd_quit(self, rest: str) -> Reply:
        await self.runner.close()
        self.quit_event.set()
        return Reply("Paused and closed. Goodbye.", quit=True)

    # --- the body -------------------------------------------------------------

    async def cmd_body(self, rest: str) -> Reply:
        self._inspect("/body")
        loop = self.runner.loop
        if loop is None or self.runner.bookmark is None:
            return Reply("No bookmark is open.")
        return Reply(summarize_body(loop.body))

    async def cmd_code(self, rest: str) -> Reply:
        """An invented part's code, as the palette has it (the designer's addition)."""
        self._inspect("/code")
        loop = self.runner.loop
        if loop is None:
            return Reply("No bookmark is open.")
        if not rest:
            return Reply("/code <part> shows an invented part's code; /body lists them.")
        return Reply(loop.body.code_of(rest.split()[0]))

    async def cmd_approve(self, rest: str) -> Reply:
        rid, _, value = rest.partition(" ")
        if not rid:
            return Reply("Usage: /approve <id> [value]")
        reply = self.runner.approve(rid, value.strip() or None)
        if reply.startswith("Approved"):
            self.hub.post("machinery", f"You approved {rid}" + (f" with {value.strip()}" if value.strip() else "") + ".")
        return Reply(reply)

    async def cmd_decline(self, rest: str) -> Reply:
        if not rest:
            return Reply("Usage: /decline <id>")
        reply = self.runner.decline(rest.split()[0])
        if reply.startswith("Declined"):
            self.hub.post("machinery", f"You declined {rest.split()[0]}.")
        return Reply(reply)


def render(entry: ChatEntry) -> str:
    if entry.speaker == "agent":
        return f"agent{'' if entry.to in (None, 'user') else ' → ' + entry.to}: {entry.text}"
    if entry.speaker == "machinery":
        return f"[{entry.text}]"
    if entry.speaker == "observer":
        return f"(observer) {entry.text}"
    return f"{entry.speaker}: {entry.text}"


async def run_terminal(runner: Runner, hub: ChatHub, commands: Commands) -> None:
    """The terminal chat window."""
    await runner.start()
    if runner.running:
        print("The agent is running. Type to talk to it; /help for commands.", flush=True)
    else:
        print("The agent could not start and is paused (see below); /resume tries again.", flush=True)
    for entry in hub.entries[-10:]:
        print(render(entry), flush=True)
    shown = len(hub.entries)

    async def printer() -> None:
        nonlocal shown
        while not commands.quit_event.is_set():
            for entry in await hub.wait(shown, timeout=1.0):
                shown = entry.n
                if entry.speaker in ("agent", "machinery"):
                    print(render(entry), flush=True)

    task = asyncio.create_task(printer())
    loop = asyncio.get_running_loop()
    try:
        while not commands.quit_event.is_set():
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if line == "":  # end of input
                await commands.handle("/quit")
                break
            reply = await commands.handle(line)
            shown = max(shown, len(hub.entries)) if not line.startswith("/") else shown
            if reply.text:
                print(reply.text, flush=True)
            if reply.quit:
                break
    finally:
        task.cancel()
        await runner.close()


def entry_json(entry: ChatEntry) -> dict[str, Any]:
    return asdict(entry)
