"""Stage 3 demo: the web chat on MockLLM, its local API, and the single-loop lock.

Runs on a throwaway bookmark, in the foreground, and stops itself.
    python scripts/demo_stage3.py
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.bookmark import BookmarkLock  # noqa: E402
from agent.chat import ChatHub, Commands  # noqa: E402
from agent.llm import MockLLM  # noqa: E402
from agent.loop import Runner  # noqa: E402
from agent.web import WebChat  # noqa: E402


async def http(port: int, method: str, path: str, body: dict | None = None, host: str | None = None) -> tuple[int, dict | str]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    data = json.dumps(body).encode() if body is not None else b""
    head = f"{method} {path} HTTP/1.1\r\nHost: {host or f'127.0.0.1:{port}'}\r\n"
    if body is not None:
        head += f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
    writer.write(head.encode() + b"\r\n" + data)
    raw = await reader.read()
    writer.close()
    status = int(raw.split()[1])
    payload = raw.partition(b"\r\n\r\n")[2]
    try:
        return status, json.loads(payload)
    except ValueError:
        return status, payload.decode()


async def main(data: Path) -> None:
    hub = ChatHub()
    runner = Runner(data, MockLLM(), hub, idle_seconds=30)
    commands = Commands(runner, hub)
    web = WebChat(commands, hub, port=0)
    await runner.start()
    await web.start()
    p = web.port
    log = runner.bookmark.log
    trig = [e for e in log if e["type"] == "trigger"][0]
    refused = [e["payload"]["reason"] for e in log if e["type"] == "effector" and e["tick"] == trig["tick"]]
    print(f"0. Start-up tick {trig['tick']} ran (trigger {trig['payload']['trigger']!r}); "
          f"effector attempts in it: {refused or 'none'}; effectors now on: {runner.loop.integrity.gate.enabled}")
    print(f"1. Web chat listening on {web.sockets} only")

    print("\n2. Talking through POST /message, reading GET /events")
    shown = 0
    for text in ["hello", "is anyone there?", "/observe the designer is watching", "what did you notice?"]:
        status, body = await http(p, "POST", "/message", {"text": text})
        n = runner.ticks_done
        while runner.ticks_done == n:
            await asyncio.sleep(0.02)
        status, body = await http(p, "GET", f"/events?after={shown}")
        for e in body["entries"]:
            to = f" → {e['to']}" if e["to"] not in (None, "user") else ""
            print(f"   {e['speaker']}{to}: {e['text']}")
            shown = e["n"]

    print("\n3. A guest, named per message, as Claude Code would join")
    await http(p, "POST", "/message", {"text": "hi, I'm visiting", "guest": "claude-code"})
    n = runner.ticks_done
    while runner.ticks_done == n:
        await asyncio.sleep(0.02)
    _, body = await http(p, "GET", f"/events?after={shown}")
    for e in body["entries"]:
        print(f"   {e['speaker']}{' → ' + e['to'] if e['to'] not in (None, 'user') else ''}: {e['text']}")

    print("\n4. Commands")
    for c in ["/state", "/score"]:
        _, body = await http(p, "POST", "/message", {"text": c})
        print(f"   {c}\n" + "\n".join("     " + line for line in body["reply"].splitlines()))

    print("\n5. Requests that aren't from a loopback page are refused")
    status, _ = await http(p, "GET", "/", host="evil.example")
    print(f"   GET / with Host: evil.example -> {status}")

    print("\n6. A second start on the same bookmark, while this one runs")
    r = subprocess.run([sys.executable, "-m", "agent", "--data", str(data)], cwd=ROOT,
                       input="", capture_output=True, text=True, timeout=30)
    print(f"   exit {r.returncode}: {r.stderr.strip()}")

    await web.close()
    await runner.close()
    log = [json.loads(line) for line in (data / "events.jsonl").read_text().splitlines()]
    kinds = [e["type"] for e in log]
    print(f"\n7. Closed. {len(log)} events; {kinds.count('tick_end')} ticks; "
          f"{kinds.count('utterance')} utterances, each audited privately ({kinds.count('audit')} audit events).")


if __name__ == "__main__":
    data = Path(tempfile.mkdtemp()) / "data"
    data.mkdir(parents=True)
    lock = BookmarkLock(data).acquire()  # as python -m agent does
    try:
        asyncio.run(main(data))
    finally:
        lock.release()
