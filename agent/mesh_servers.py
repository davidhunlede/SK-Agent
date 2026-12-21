"""The MCP servers of the body's outward parts (the designer's mesh).

Each outward part (web_read, folder_read, inbox, chat_rhythm) is its own MCP server with
read-only tools. The body reaches the world only by calling them through the mesh
(`mesh.py`); every call still needs the tick's token or happens while the body senses
in a tick, and what comes back is logged by the body as before.

Run one as a process: `python -m agent.mesh_servers <part>` (stdio).
"""

from __future__ import annotations

import sys
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

Fetch = Callable[[str, int], "tuple[int, str]"]
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)
PARTS = ("web_read", "folder_read", "inbox", "chat_rhythm")
INBOX_SUFFIXES = (".txt", ".md", "")


# --- the tools' work, shared with the scheduler's own inbox check ----------------------

def check_url(url: str, domains: list[str]) -> str:
    """The host of an http(s) URL on an approved domain, checked as a domain name."""
    from agent.body import _check_domain
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower()
    if u.scheme not in ("https", "http") or not any(host == d or host.endswith("." + d) for d in domains if d):
        raise ValueError(f"{host or url!r} is not in the approved domains")
    return _check_domain(host)


def inbox_files(folder: Path) -> dict[str, str]:
    """The inbox's text files, each with a signature (size:mtime)."""
    if not folder.is_dir():
        return {}
    out = {}
    for f in sorted(folder.iterdir()):
        if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in INBOX_SUFFIXES:
            st = f.stat()
            out[f.name] = f"{st.st_size}:{int(st.st_mtime)}"
    return out


def _inside(folder: Path, rel: str) -> Path:
    folder = folder.expanduser().resolve()
    path = (folder / rel.strip().lstrip("/")).resolve()
    if folder not in path.parents or any(x.startswith(".") for x in path.relative_to(folder).parts):
        raise ValueError("outside the folder, or a hidden file")
    return path


def _text(path: Path) -> str:
    raw = path.read_bytes()[:200_000]
    if b"\x00" in raw:
        raise ValueError("not a text file")
    return raw.decode("utf-8", errors="replace")


def _guard(fn: Callable[..., Any]) -> Callable[..., Any]:
    """A refusal or failure goes back to the caller as the tool's error, with its reason."""
    import functools

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except Exception as exc:  # the reason, not a traceback
            raise ToolError(str(exc) or type(exc).__name__) from exc
    return run


# --- the servers ------------------------------------------------------------------------

def build(part: str, fetch: Fetch | None = None) -> MCPServer:
    """The MCP server of one outward part, every tool read-only."""
    if part not in PARTS:
        raise ValueError(f"no MCP server for {part!r}")
    s = MCPServer(part, instructions=f"The read-only reach of the agent's {part} part.")

    if part == "web_read":
        @s.tool(annotations=READ_ONLY)
        @_guard
        def read_page(url: str, domains: list[str], max_chars: int, start: int = 0) -> dict[str, Any]:
            """GET a page on an approved domain, read-only; HTML is reduced to its text. Returns
            max_chars of it from start, its whole length, and its links on the approved domains."""
            from agent import config
            from agent.body import fetch_page
            check_url(url, domains)
            if fetch is not None:  # a test's stand-in for the web: text only
                status, text = fetch(url, config.WEB_PAGE_MAX_CHARS)
                links: list[str] = []
            else:
                status, text, links = fetch_page(url)
            ok = []
            for link in links:
                try:
                    check_url(link, domains)
                except ValueError:
                    continue
                ok.append(link)
            start = max(0, min(int(start), len(text)))
            return {"status": status, "text": text[start:start + max_chars], "chars": len(text),
                    "links": ok[:config.WEB_READ_LINKS]}

    elif part == "folder_read":
        @s.tool(annotations=READ_ONLY)
        @_guard
        def list_files(folder: str) -> dict[str, Any]:
            """The folder's files (not hidden ones), up to 100, by relative path."""
            root = Path(folder).expanduser()
            if not root.is_dir():
                return {"files": [], "note": "the folder does not exist"}
            return {"files": sorted(str(p.relative_to(root)) for p in root.rglob("*")
                                    if p.is_file() and not any(x.startswith(".") for x in p.relative_to(root).parts))[:100]}

        @s.tool(annotations=READ_ONLY)
        @_guard
        def read_file(folder: str, path: str, max_chars: int, start: int = 0) -> dict[str, Any]:
            """One text file inside the folder, read-only: max_chars of it from start, and its whole length."""
            text = _text(_inside(Path(folder), path))
            start = max(0, min(start, len(text)))
            return {"text": text[start:start + max_chars], "chars": len(text)}

    elif part == "inbox":
        @s.tool(annotations=READ_ONLY)
        @_guard
        def list_files(folder: str) -> dict[str, Any]:
            """The inbox's text files, each with a signature that changes when the file does."""
            return {"files": inbox_files(Path(folder))}

        @s.tool(annotations=READ_ONLY)
        @_guard
        def read_file(folder: str, name: str, max_chars: int, start: int = 0) -> dict[str, Any]:
            """One text file in the inbox, read-only; the whole length, and max_chars of it from start."""
            path = _inside(Path(folder), name)
            if path.parent != Path(folder).expanduser().resolve() or path.suffix.lower() not in INBOX_SUFFIXES:
                raise ValueError("not a text file in the inbox")
            text = path.read_text(encoding="utf-8", errors="replace")
            start = max(0, min(start, len(text)))
            return {"chars": len(text), "text": text[start:start + max_chars]}

    else:  # chat_rhythm
        @s.tool(annotations=READ_ONLY)
        @_guard
        def rhythm(messages: list[dict[str, Any]], now: str) -> dict[str, Any]:
            """When messages came and how long they were (timestamps and lengths only, never words)."""
            at = datetime.fromisoformat(now)
            times = [datetime.fromisoformat(m["ts"]) for m in messages]
            gaps = [int((b - a).total_seconds()) for a, b in zip(times, times[1:])]
            return {"messages": [{"seconds_ago": int((at - t).total_seconds()), "chars": int(m["chars"])}
                                 for m, t in zip(messages, times)],
                    "mean_gap_seconds": round(sum(gaps) / len(gaps)) if gaps else None}

    return s


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in PARTS:
        sys.exit(f"usage: python -m agent.mesh_servers {{{','.join(PARTS)}}}")
    build(sys.argv[1]).run("stdio")


if __name__ == "__main__":
    main()

