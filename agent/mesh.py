"""The MCP mesh (the designer's): the client through which the body's outward parts reach.

The machinery is the only MCP client. Each outward part is its own MCP server
(`mesh_servers.py`), started when first called: over stdio as its own process
(`MCP_TRANSPORT = "stdio"`), or in this process over MCP's in-memory transport
("memory", for tests). On connecting, every tool the server lists must be marked
read-only, or the server is refused and never called. The body calls `call` from
its own (synchronous) code; the mesh runs its sessions on a thread of its own.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable

from mcp import Client, StdioServerParameters

from agent import config
from agent.mesh_servers import Fetch, build


def _fetch(url: str, max_chars: int) -> tuple[int, str]:
    from agent.body import _fetch as fetch
    return fetch(url, max_chars)

_SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


class MeshError(Exception):
    """A server refused, failed or could not be reached; the message says why."""


def server_env() -> dict[str, str]:
    """What a server process inherits: this environment without anything that looks secret."""
    return {k: v for k, v in os.environ.items() if not any(w in k.upper() for w in _SECRET_WORDS)}


class Mesh:
    def __init__(self, transport: str | None = None, fetch: Callable[[], Fetch | None] | None = None) -> None:
        self.transport = transport or config.MCP_TRANSPORT
        self.fetch = fetch or (lambda: None)  # a test's fetch, if any: the web_read server then runs in memory
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._queues: dict[str, asyncio.Queue[Any]] = {}
        self._ready: dict[str, Future[list[str]]] = {}
        self._sessions: list[Future[None]] = []
        self._lock = threading.Lock()

    def _target(self, part: str) -> Any:
        injected = self.fetch()
        if self.transport == "memory" or (part == "web_read" and injected is not None):
            return build(part, fetch=(lambda url, n: (self.fetch() or _fetch)(url, n)) if part == "web_read" else None)
        return StdioServerParameters(command=sys.executable, args=["-m", "agent.mesh_servers", part],
                                     env=server_env(), cwd=str(Path(__file__).resolve().parent.parent))

    def _start_thread(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=loop.run_forever, name="mcp-mesh", daemon=True)
            self._thread.start()
            self._loop = loop
        return self._loop

    async def _serve(self, part: str, queue: asyncio.Queue[Any], ready: Future[list[str]]) -> None:
        """One session per server, held open; calls come through the queue."""
        try:
            async with Client(self._target(part)) as client:
                tools = (await client.list_tools()).tools
                writable = [t.name for t in tools if not (t.annotations and t.annotations.read_only_hint)]
                if writable:
                    raise MeshError(f"{part}'s server offers tools not marked read-only ({', '.join(writable)}): refused")
                ready.set_result(sorted(t.name for t in tools))
                while True:
                    item = await queue.get()
                    if item is None:
                        return
                    tool, args, out = item
                    try:
                        if tool not in {t.name for t in tools}:
                            raise MeshError(f"{part}'s server has no tool {tool!r}")
                        r = await client.call_tool(tool, args)
                        text = "".join(getattr(c, "text", "") for c in r.content)
                        if r.is_error:
                            raise MeshError(text or f"{part}.{tool} failed")
                        out.set_result(r.structured_content if r.structured_content is not None else json.loads(text))
                    except Exception as exc:
                        out.set_exception(exc if isinstance(exc, MeshError) else MeshError(f"{part}.{tool}: {exc!r}"))
        except BaseException as exc:
            err = exc if isinstance(exc, MeshError) else MeshError(f"{part}'s server could not be reached: {exc!r}")
            if not ready.done():
                ready.set_exception(err)
            while not queue.empty():
                item = queue.get_nowait()
                if item is not None and not item[2].done():
                    item[2].set_exception(err)
        finally:
            with self._lock:
                if self._queues.get(part) is queue:  # a later call starts it afresh
                    del self._queues[part]
                    del self._ready[part]

    def call(self, part: str, tool: str, args: dict[str, Any]) -> tuple[Any, list[str] | None]:
        """Call a part's tool; returns (its result, the server's tools if it connected just now)."""
        loop = self._start_thread()
        with self._lock:
            new = part not in self._queues
            if new:
                queue: asyncio.Queue[Any] = asyncio.Queue()
                ready: Future[list[str]] = Future()
                self._queues[part], self._ready[part] = queue, ready
                self._sessions.append(asyncio.run_coroutine_threadsafe(self._serve(part, queue, ready), loop))
            queue, ready = self._queues[part], self._ready[part]
        timeout = config.MCP_CALL_TIMEOUT_SECONDS
        try:
            tools = ready.result(timeout=timeout)
        except TimeoutError:
            raise MeshError(f"{part}'s server did not start within {timeout} s") from None
        out: Future[Any] = Future()
        loop.call_soon_threadsafe(queue.put_nowait, (tool, args, out))
        try:
            return out.result(timeout=timeout), (tools if new else None)
        except TimeoutError:
            raise MeshError(f"{part}.{tool} did not answer within {timeout} s") from None

    def close(self) -> None:
        if self._loop is None:
            return
        loop = self._loop
        with self._lock:
            queues = list(self._queues.values())
        for q in queues:
            loop.call_soon_threadsafe(q.put_nowait, None)
        for session in self._sessions:  # each closes its server (a process ends with its stdin)
            try:
                session.result(timeout=5)
            except Exception:
                pass
        self._sessions.clear()
        loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._loop = self._thread = None
