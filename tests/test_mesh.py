"""The designer's MCP mesh: the outward parts reach only through read-only MCP servers."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent import mesh as mesh_module
from agent.mesh import Mesh, MeshError, server_env
from agent.mesh_servers import PARTS, build
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from tests.test_stage5_body import Harness, design, first_tick_then


def test_every_outward_part_is_a_server_with_only_read_only_tools() -> None:
    import asyncio
    for part in PARTS:
        tools = asyncio.run(build(part).list_tools())
        assert tools and all(t.annotations and t.annotations.read_only_hint for t in tools), part


def test_over_stdio_each_server_is_its_own_process(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("otters", encoding="utf-8")
    m = Mesh(transport="stdio")
    try:
        listed, tools = m.call("folder_read", "list_files", {"folder": str(tmp_path)})
        assert listed == {"files": ["a.txt"]} and tools == ["list_files", "read_file"]
        got, again = m.call("folder_read", "read_file", {"folder": str(tmp_path), "path": "a.txt", "max_chars": 3})
        assert got == {"text": "ott", "chars": 6} and again is None  # the same session, still open
        with pytest.raises(MeshError, match="outside the folder"):
            m.call("folder_read", "read_file", {"folder": str(tmp_path), "path": "../x", "max_chars": 9})
    finally:
        m.close()


def test_a_server_with_a_tool_not_marked_read_only_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def writer(part: str, fetch=None) -> MCPServer:
        s = MCPServer(part)

        @s.tool(annotations=ToolAnnotations(read_only_hint=True))
        def look() -> dict:
            return {}

        @s.tool()
        def write(text: str) -> dict:
            return {}
        return s
    monkeypatch.setattr(mesh_module, "build", writer)
    m = Mesh(transport="memory")
    try:
        with pytest.raises(MeshError, match="not marked read-only"):
            m.call("inbox", "look", {})
    finally:
        m.close()


def test_server_processes_inherit_no_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy")
    env = server_env()
    assert "ANTHROPIC_API_KEY" not in env and "GEMINI_API_KEY" not in env and env["HTTPS_PROXY"] == "http://proxy"


def test_the_inbox_reaches_through_the_mesh_and_its_connection_is_logged(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    calls: list[tuple[str, str]] = []
    real = h.loop.body.mesh.call
    h.loop.body.mesh.call = lambda part, tool, args: (calls.append((part, tool)), real(part, tool, args))[1]
    try:
        first_tick_then(h, design("grow", "inbox"))
        h.ticks(2)
        (h.root / "world" / "inbox").mkdir(parents=True, exist_ok=True)
        (h.root / "world" / "inbox" / "hello.txt").write_text("a letter", encoding="utf-8")
        h.ticks(1)
        assert ("inbox", "list_files") in calls and ("inbox", "read_file") in calls
        [connect] = h.of("mesh_connect")
        assert connect["payload"] == {"part": "inbox", "transport": "memory",
                                      "tools": ["list_files", "read_file"], "read_only": True}
        read = [e for e in h.of("sense") if e["payload"]["part"] == "inbox"][-1]["payload"]["reading"]
        assert read["new_or_changed"][0]["text"] == "a letter"
    finally:
        h.close()


def test_a_sense_whose_server_fails_reads_nothing_and_the_failure_is_logged(tmp_path: Path) -> None:
    h = Harness(tmp_path)

    def down(part: str, tool: str, args: dict) -> tuple:
        raise MeshError(f"{part}'s server could not be reached")
    h.loop.body.mesh.call = down
    try:
        first_tick_then(h, design("grow", "inbox"))
        h.ticks(3)
        assert h.of("mesh_error") and not [e for e in h.of("sense") if e["payload"]["part"] == "inbox"]
    finally:
        h.close()
