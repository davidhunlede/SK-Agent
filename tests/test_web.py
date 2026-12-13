"""The web chat listens only on 127.0.0.1 and only answers loopback pages."""
from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.web import NotLoopback, WebChat
from tests.test_stage3_chat import make, of, ticks_done, until


async def request(port: int, method: str, path: str, body: Any = None, *,
                  host: str | None = None, origin: str | None = None,
                  ctype: str = "application/json") -> tuple[int, Any]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    data = b"" if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    lines = [f"{method} {path} HTTP/1.1", f"Host: {host or f'127.0.0.1:{port}'}"]
    if origin:
        lines.append(f"Origin: {origin}")
    if body is not None:
        lines += [f"Content-Type: {ctype}", f"Content-Length: {len(data)}"]
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode() + data)
    await writer.drain()
    raw = await reader.read()
    writer.close()
    head, _, payload = raw.partition(b"\r\n\r\n")
    status = int(head.split()[1])
    try:
        return status, json.loads(payload)
    except ValueError:
        return status, payload.decode()


def non_loopback_address() -> str | None:
    """This machine's address on its outward interface, if it has one."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent
        addr = s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()
    return None if addr.startswith("127.") else addr


def test_the_configured_host_is_loopback_and_others_are_refused() -> None:
    assert config.WEB_HOST == "127.0.0.1" and config.WEB_PORT == 8765
    for host in ("0.0.0.0", "", "::", "localhost", "192.168.1.10"):
        with pytest.raises(NotLoopback):
            WebChat(None, None, host=host)  # type: ignore[arg-type]


async def test_the_server_listens_only_on_127_0_0_1(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    web = WebChat(cmd, hub, port=0)
    await web.start()
    try:
        assert web.sockets and all(addr == "127.0.0.1" for addr, _ in web.sockets)
        outward = non_loopback_address()
        if outward is not None:  # reaching it through another interface fails
            with pytest.raises(OSError):
                await asyncio.wait_for(asyncio.open_connection(outward, web.port), 2)
        status, _ = await request(web.port, "GET", "/")
        assert status == 200
    finally:
        await web.close()


async def test_foreign_hosts_and_origins_are_refused_and_post_needs_json(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    web = WebChat(cmd, hub, port=0)
    await web.start()
    await runner.start()
    try:
        p = web.port
        assert (await request(p, "GET", "/", host="evil.example"))[0] == 403  # DNS rebinding
        assert (await request(p, "GET", "/events", host=f"evil.example:{p}"))[0] == 403
        assert (await request(p, "POST", "/message", {"text": "hi"}, origin="https://evil.example"))[0] == 403
        assert (await request(p, "POST", "/message", b"text=hi", ctype="text/plain"))[0] == 415
        assert (await request(p, "POST", "/message", b"text=hi",
                              ctype="application/x-www-form-urlencoded"))[0] == 415
        assert (await request(p, "POST", "/message", {"text": 3}))[0] == 400
        assert (await request(p, "GET", "/nothing"))[0] == 404
        assert of(runner, "user_message") == []  # none of these reached the agent
        status, _ = await request(p, "GET", "/", host=f"localhost:{p}", origin=f"http://localhost:{p}")
        assert status == 200
    finally:
        await web.close()
        await runner.close()


async def test_message_round_trip_through_the_local_api(data_dir: Path) -> None:
    runner, hub, cmd = make(data_dir)
    web = WebChat(cmd, hub, port=0)
    await web.start()
    await runner.start()
    try:
        p = web.port
        status, body = await request(p, "POST", "/message", {"text": "and now?"})
        assert status == 200 and body["reply"] is None

        # Read the feed as the page does, long-polling until the reply arrives.
        entries: list[dict[str, Any]] = []
        while not any(e["speaker"] == "agent" for e in entries):
            after = entries[-1]["n"] if entries else 0
            status, body = await request(p, "GET", f"/events?after={after}&wait=5")
            assert status == 200 and body["running"] is True and body["entries"]
            entries += body["entries"]
        # (the machinery may announce a body change first: designs are acted on before speech)
        assert [(e["speaker"], e["text"]) for e in entries if e["speaker"] != "machinery"] == [
            ("user", "and now?"), ("agent", 'I heard: "and now?"')]

        # A guest named per message (how Claude Code joins as `claude-code`).
        await request(p, "POST", "/message", {"text": "hi, I'm a guest", "guest": "claude-code"})
        await until(lambda: of(runner, "utterance")[-1]["payload"]["to"] != "user")
        assert of(runner, "guest_message")[-1]["source"] == "guest:claude-code"
        assert of(runner, "utterance")[-1]["payload"]["to"] == "guest claude-code"

        status, body = await request(p, "POST", "/message", {"text": "/state"})
        assert "Shared state after tick" in body["reply"]
    finally:
        await web.close()
        await runner.close()


async def test_in_a_codespace_only_its_own_forwarded_address_is_allowed(
        data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner, hub, cmd = make(data_dir)
    web = WebChat(cmd, hub, port=0)
    await web.start()
    try:
        p = web.port
        mine = f"curly-train-abc123-{p}.app.github.dev"
        # Outside a Codespace the forwarded address is refused like any other.
        assert (await request(p, "GET", "/", host=mine))[0] == 403

        monkeypatch.setenv("CODESPACES", "true")
        monkeypatch.setenv("CODESPACE_NAME", "curly-train-abc123")
        monkeypatch.setenv("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN", "app.github.dev")
        assert web.sockets and all(addr == "127.0.0.1" for addr, _ in web.sockets)  # still loopback only
        assert (await request(p, "GET", "/", host=mine, origin=f"https://{mine}"))[0] == 200
        # Another Codespace's address, another port, or a lookalike is still refused.
        assert (await request(p, "GET", "/", host=f"someone-else-{p}.app.github.dev"))[0] == 403
        assert (await request(p, "GET", "/", host=f"curly-train-abc123-9999.app.github.dev"))[0] == 403
        assert (await request(p, "GET", "/", host=f"{mine}.evil.example"))[0] == 403
        assert (await request(p, "POST", "/message", {"text": "hi"}, origin="https://evil.example"))[0] == 403

        monkeypatch.setattr(config, "WEB_ALLOW_CODESPACE", False)
        assert (await request(p, "GET", "/", host=mine))[0] == 403
    finally:
        await web.close()
