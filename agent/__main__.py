"""Start the agent: `python -m agent` (terminal chat) or `python -m agent --web`.

Only one loop may run on a bookmark: a second start on the same data/ fails.
Stages 1-3 run on MockLLM; the real models arrive in stage 4.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from agent import config
from agent.bookmark import BookmarkLock, BookmarkLocked, LogTampered
from agent.chat import ChatHub, Commands, run_terminal
from agent.llm import MockLLM
from agent.loop import Runner


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m agent", description="Run the agent with a chat window.")
    p.add_argument("--web", action="store_true", help=f"serve the chat on http://{config.WEB_HOST}:{config.WEB_PORT}")
    p.add_argument("--data", type=Path, default=config.DATA_DIR, help="the bookmark folder (default: data/)")
    p.add_argument("--port", type=int, default=config.WEB_PORT)
    p.add_argument("--idle", type=float, default=None, help="idle tick seconds (default from config)")
    return p.parse_args(argv)


async def run_web(runner: Runner, hub: ChatHub, commands: Commands, port: int) -> None:
    from agent.web import WebChat

    web = WebChat(commands, hub, port=port)
    await runner.start()  # the start-up tick runs before the page can send anything
    await web.start()
    print(f"The agent is running. Chat at http://{web.host}:{web.port}  (Ctrl-C to stop)", flush=True)
    try:
        await commands.quit_event.wait()
    finally:
        await web.close()
        await runner.close()


async def amain(args: argparse.Namespace) -> None:
    hub = ChatHub()
    runner = Runner(args.data, MockLLM(), hub, idle_seconds=args.idle)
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
        asyncio.run(amain(args))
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
