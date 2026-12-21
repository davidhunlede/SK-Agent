"""Start the agent: `python -m agent` (terminal chat) or `python -m agent --web`.

Only one loop may run on a bookmark: a second start on the same data/ fails.
The agent runs on the Claude API, with the key read from .env; `--mock` runs it on
MockLLM instead, with no key and no cost.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from agent import config
from agent.bookmark import BookmarkLock, BookmarkLocked, LogTampered
from agent.chat import ChatHub, Commands, run_terminal
from agent.llm import LLM, AnthropicLLM, GeminiLLM, MissingAPIKey, MockLLM
from agent.loop import Runner


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m agent", description="Run the agent with a chat window.")
    p.add_argument("--web", action="store_true", help=f"serve the chat on http://{config.WEB_HOST}:{config.WEB_PORT}")
    p.add_argument("--data", type=Path, default=config.DATA_DIR, help="the bookmark folder (default: data/)")
    p.add_argument("--port", type=int, default=config.WEB_PORT)
    p.add_argument("--idle", type=float, default=None, help="idle tick seconds (default from config)")
    p.add_argument("--mock", action="store_true", help="run on MockLLM: no API key, no cost")
    p.add_argument("--models", choices=("claude", "gemini"), default="claude",
                   help="claude (default, ANTHROPIC_API_KEY) or gemini (Google's free tier, GEMINI_API_KEY)")
    p.add_argument("--integrity", choices=("enforce", "audit"), default=None,
                   help=f"report checks: enforce rejects a failing report, audit only logs it "
                        f"(the old control run; default {config.INTEGRITY_MODE})")
    p.add_argument("--blind", action="store_true",
                   help="the control run in DESIGN.md: the self module gets no trace, only the need and want "
                        "and the body's changes; run it on a copy of data/ and world/")
    return p.parse_args(argv)


async def run_web(runner: Runner, hub: ChatHub, commands: Commands, port: int) -> None:
    from agent.web import WebChat

    web = WebChat(commands, hub, port=port)
    await runner.start()  # the start-up tick runs before the page can send anything
    await web.start()
    from agent.web import codespace_host

    forwarded = codespace_host(web.port)
    where = f"https://{forwarded}" if forwarded else f"http://{web.host}:{web.port}"
    if runner.running:
        print(f"The agent is running. Chat at {where}  (Ctrl-C to stop)", flush=True)
    else:
        why = next((e.text for e in reversed(hub.entries) if e.speaker == "machinery"), "")
        print(f"The agent could not start and is paused. {why}", flush=True)
        print(f"Chat at {where}, where /resume tries again.  (Ctrl-C to stop)", flush=True)
    try:
        await commands.quit_event.wait()
    finally:
        await web.close()
        await runner.close()


async def amain(args: argparse.Namespace, llm: LLM) -> None:
    hub = ChatHub()
    runner = Runner(args.data, llm, hub, idle_seconds=args.idle, integrity_mode=args.integrity,
                    blind=args.blind or None,
                    max_tokens_per_day=getattr(args, "max_tokens_per_day", None),
                    watchdog_seconds=getattr(args, "watchdog_seconds", None))
    commands = Commands(runner, hub)
    # Show the recent conversation; reading the log verifies it first.
    from agent.bookmark import Bookmark

    runner.bookmark = Bookmark(args.data)
    hub.backfill(list(runner.bookmark.log))
    if args.web:
        await run_web(runner, hub, commands, args.port)
    else:
        await run_terminal(runner, hub, commands)


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    args.data.mkdir(parents=True, exist_ok=True)
    lock = BookmarkLock(args.data)
    try:
        lock.acquire()
    except BookmarkLocked as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        llm: LLM = MockLLM() if args.mock else GeminiLLM() if args.models == "gemini" else AnthropicLLM()
    except MissingAPIKey as exc:
        lock.release()
        print(exc, file=sys.stderr)
        return 4
    if args.blind:
        print("Control run: the self module is blind (no trace, only the need and want and the body's changes).",
              flush=True)
    if args.integrity == "audit":
        print("Integrity: audit mode (control run): reports are checked and logged, never rejected.", flush=True)
    if args.mock:
        print("Models: MockLLM (no API calls)", flush=True)
    elif args.models == "gemini":
        if args.idle is None:
            args.idle = config.GEMINI_IDLE_TICK_SECONDS
        args.max_tokens_per_day = config.GEMINI_MAX_TOKENS_PER_DAY
        args.watchdog_seconds = config.GEMINI_WATCHDOG_SECONDS
        print("Models: Gemini API (free tier if your key has no billing), key from .env. "
              "On the free tier Google may use what is sent to improve its products.", flush=True)
    else:
        print("Models: Claude API, key from .env", flush=True)
    try:
        asyncio.run(amain(args, llm))
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
    except LogTampered as exc:
        print(f"Integrity: the bookmark was refused: {exc}", file=sys.stderr)
        return 3
    finally:
        lock.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
