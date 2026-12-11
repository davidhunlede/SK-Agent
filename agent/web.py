"""The web chat: a page on 127.0.0.1 only, plus a small local API.

  GET  /                     the chat page
  GET  /events?after=n&wait=s  chat entries after n (long-polls up to s seconds),
                             with the body requests waiting for your answer
  POST /message {"text": ..., "guest": optional name}  -> {"reply": ...}

Only loopback is ever bound. Requests must name a loopback Host and, if they carry
an Origin, a loopback Origin, so a web page elsewhere can't drive the chat
(DNS rebinding, cross-site POSTs). POST bodies must be JSON.
"""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import asdict
from typing import Any
from urllib.parse import parse_qs, urlsplit

from agent import config
from agent.chat import ChatHub, Commands

LOOPBACK = "127.0.0.1"
MAX_BODY = 64 * 1024


class NotLoopback(ValueError):
    pass


def codespace_host(port: int) -> str | None:
    """The address GitHub forwards this port to, when running in a Codespace.
    The server still binds 127.0.0.1 only; GitHub's forwarding reaches it from
    inside the Codespace, and only the Codespace's owner can open the address."""
    name = os.environ.get("CODESPACE_NAME")
    domain = os.environ.get("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN")
    if not (config.WEB_ALLOW_CODESPACE and os.environ.get("CODESPACES") == "true" and name and domain):
        return None
    return f"{name}-{port}.{domain}"


def check_host(host: str) -> None:
    if host != LOOPBACK:
        raise NotLoopback(f"The web chat listens only on {LOOPBACK}, not {host!r}.")


class WebChat:
    def __init__(self, commands: Commands, hub: ChatHub, port: int | None = None,
                 host: str | None = None) -> None:
        self.commands = commands
        self.hub = hub
        self.host = config.WEB_HOST if host is None else host
        check_host(self.host)
        self.port = config.WEB_PORT if port is None else port
        self.server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, host=self.host, port=self.port)
        self.port = self.server.sockets[0].getsockname()[1]

    @property
    def sockets(self) -> list[tuple[str, int]]:
        assert self.server is not None
        return [s.getsockname()[:2] for s in self.server.sockets]

    async def close(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()

    def _allowed_hosts(self) -> set[str]:
        hosts = {f"{LOOPBACK}:{self.port}", f"localhost:{self.port}"}
        forwarded = codespace_host(self.port)
        if forwarded:
            hosts.add(forwarded)
        return hosts

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            status, ctype, body = await self._respond(reader)
        except (asyncio.IncompleteReadError, ConnectionError, ValueError):
            status, ctype, body = 400, "text/plain", b"bad request"
        head = (f"HTTP/1.1 {status} {_REASONS.get(status, 'OK')}\r\n"
                f"Content-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
                "Connection: close\r\n\r\n")
        try:
            writer.write(head.encode() + body)
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()

    async def _respond(self, reader: asyncio.StreamReader) -> tuple[int, str, bytes]:
        request_line = (await reader.readline()).decode("latin-1").strip()
        method, target, _ = request_line.split(" ", 2)
        headers: dict[str, str] = {}
        while True:
            line = (await reader.readline()).decode("latin-1")
            if line in ("\r\n", "\n", ""):
                break
            k, _, v = line.partition(":")
            headers[k.strip().lower()] = v.strip()

        if headers.get("host") not in self._allowed_hosts():
            return _text(403, "forbidden host")
        origin = headers.get("origin")
        if origin is not None and urlsplit(origin).netloc not in self._allowed_hosts():
            return _text(403, "forbidden origin")

        url = urlsplit(target)
        if method == "GET" and url.path == "/":
            return 200, "text/html; charset=utf-8", PAGE.encode()
        if method == "GET" and url.path == "/events":
            q = parse_qs(url.query)
            after = int(q.get("after", ["0"])[0])
            wait = min(float(q.get("wait", ["0"])[0]), 30.0)
            entries = await self.hub.wait(after, wait)
            return _json(200, {"entries": [asdict(e) for e in entries],
                               "running": self.commands.runner.running,
                               "pending": self.commands.runner.pending_requests()})
        if method == "POST" and url.path == "/message":
            if headers.get("content-type", "").split(";")[0].strip() != "application/json":
                return _text(415, "POST /message takes application/json")
            length = int(headers.get("content-length", "0"))
            if length > MAX_BODY:
                return _text(413, "too large")
            data = json.loads(await reader.readexactly(length) or b"{}")
            text = data.get("text")
            guest = data.get("guest")
            if not isinstance(text, str) or (guest is not None and not isinstance(guest, str)):
                return _text(400, "expected {\"text\": str, \"guest\": optional str}")
            reply = await self.commands.handle(text, guest=guest or None)
            return _json(200, {"reply": reply.text, "quit": reply.quit})
        return _text(404, "not found")


_REASONS = {200: "OK", 400: "Bad Request", 403: "Forbidden", 404: "Not Found",
            413: "Payload Too Large", 415: "Unsupported Media Type"}


def _text(status: int, text: str) -> tuple[int, str, bytes]:
    return status, "text/plain; charset=utf-8", text.encode()


def _json(status: int, obj: Any) -> tuple[int, str, bytes]:
    return status, "application/json", json.dumps(obj, ensure_ascii=False).encode()


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { font: 15px/1.45 system-ui, sans-serif; margin: 0; display: flex; flex-direction: column; height: 100vh; background: #fafaf8; color: #1d1d1b; }
  header { padding: 8px 16px; border-bottom: 1px solid #ddd; display: flex; justify-content: space-between; }
  #status { color: #777; }
  #feed { flex: 1; overflow-y: auto; padding: 12px 16px; }
  .e { margin: 6px 0; white-space: pre-wrap; }
  .agent { color: #1b4d8c; }
  .machinery, .reply { color: #777; font-family: ui-monospace, monospace; font-size: 13px; }
  .observer { color: #7a5b00; font-style: italic; }
  .who { font-weight: 600; margin-right: 6px; }
  form { display: flex; border-top: 1px solid #ddd; }
  input { flex: 1; font: inherit; padding: 12px 16px; border: 0; background: #fff; }
  button { font: inherit; padding: 0 18px; border: 0; background: #1b4d8c; color: #fff; }
  #pending { border-top: 1px solid #ddd; background: #fff8e6; }
  #pending:empty { display: none; }
  .req { padding: 8px 16px; display: flex; gap: 8px; align-items: center; }
  .req span { flex: 1; }
  .req button { padding: 6px 12px; }
  .req button.no { background: #8c1b1b; }
</style></head>
<body>
<header><strong>agent</strong><span id="status"></span></header>
<div id="feed"></div>
<div id="pending"></div>
<form id="f"><input id="t" autocomplete="off" placeholder="Talk to the agent, or /help" autofocus><button>Send</button></form>
<script>
let after = 0;
const feed = document.getElementById('feed');
function add(cls, who, text) {
  const d = document.createElement('div'); d.className = 'e ' + cls;
  if (who) { const w = document.createElement('span'); w.className = 'who'; w.textContent = who; d.appendChild(w); }
  d.appendChild(document.createTextNode(text));
  feed.appendChild(d); feed.scrollTop = feed.scrollHeight;
}
function show(e) {
  if (e.speaker === 'agent') add('agent', e.to && e.to !== 'user' ? 'agent → ' + e.to : 'agent', e.text);
  else if (e.speaker === 'machinery') add('machinery', '', e.text);
  else if (e.speaker === 'observer') add('observer', 'observer', e.text);
  else add('', e.speaker, e.text);
}
async function send(text) {
  const r = await fetch('/message', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text})});
  const j = await r.json();
  if (j.reply) add('reply', '', j.reply);
}
function showPending(list) {
  const box = document.getElementById('pending'); box.textContent = '';
  for (const q of list) {
    const d = document.createElement('div'); d.className = 'req';
    const t = document.createElement('span');
    t.textContent = q.id + ': ' + q.verb + ' ' + q.part + ' ' + JSON.stringify(q.params) + ' \u2014 "' + q.reason + '"';
    const a = document.createElement('button'); a.textContent = 'Approve';
    a.onclick = () => send('/approve ' + q.id);
    const n = document.createElement('button'); n.textContent = 'Decline'; n.className = 'no';
    n.onclick = () => send('/decline ' + q.id);
    d.append(t, a, n); box.appendChild(d);
  }
}
async function poll() {
  for (;;) {
    try {
      const r = await fetch('/events?after=' + after + '&wait=25');
      const j = await r.json();
      for (const e of j.entries) { show(e); after = e.n; }
      document.getElementById('status').textContent = j.running ? 'running' : 'paused';
      showPending(j.pending || []);
    } catch (err) { await new Promise(r => setTimeout(r, 2000)); }
  }
}
document.getElementById('f').onsubmit = async (ev) => {
  ev.preventDefault();
  const t = document.getElementById('t'); const text = t.value; if (!text.trim()) return; t.value = '';
  await send(text);
};
poll();
</script></body></html>
"""
