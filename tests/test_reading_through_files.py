"""The designer's: the inbox and the folder reader continue through a file across ticks,
the way web_read continues through a page."""

from __future__ import annotations

from tests.test_stage5_body import Harness, design, first_tick_then, h  # noqa: F401 (the fixture)

TEXT = "".join(f"{i:04d}" for i in range(125))  # 500 characters, each place readable


def _inbox_reads(h: Harness) -> list[dict]:
    out = []
    for e in h.of("sense"):
        if e["payload"]["part"] == "inbox":
            r = e["payload"]["reading"]
            out += r["new_or_changed"] + r.get("continued", [])
    return out


def test_the_inbox_reads_a_long_file_through_to_its_end_then_stops(h: Harness) -> None:
    first_tick_then(h, design("grow", "inbox", max_chars=200))
    h.ticks(2)
    inbox = h.root / "world" / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    (inbox / "long.md").write_text(TEXT, encoding="utf-8")
    h.ticks(5)
    reads = [(r["from"], r["to"], r["chars"]) for r in _inbox_reads(h)]
    assert reads == [(0, 200, 500), (200, 400, 500), (400, 500, 500)]  # once through, then no more
    assert "".join(r["text"] for r in _inbox_reads(h)) == TEXT
    assert not h.loop.body.inbox_changed()  # a file still being read doesn't start a tick


def test_a_changed_inbox_file_is_read_again_from_its_start(h: Harness) -> None:
    first_tick_then(h, design("grow", "inbox", max_chars=200))
    h.ticks(2)
    inbox = h.root / "world" / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    (inbox / "long.md").write_text(TEXT, encoding="utf-8")
    h.ticks(1)
    (inbox / "long.md").write_text("new text", encoding="utf-8")
    assert h.loop.body.inbox_changed()
    h.ticks(1)
    last = _inbox_reads(h)[-1]
    assert (last["from"], last["text"]) == (0, "new text")


def test_the_folder_reader_continues_a_file_and_lists_how_far_it_has_read(h: Harness) -> None:
    folder = h.root / "world" / "library"  # standing approval's folder
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "book.txt").write_text(TEXT, encoding="utf-8")
    first_tick_then(h, design("grow", "folder_read"), design("tune", "folder_read", max_chars=200))
    h.ticks(3)
    read = {"kind": "action", "content": "read", "cites": [],
            "action": {"verb": "read_file", "args": {"path": "book.txt"}}}
    spans = []
    for _ in range(4):
        h.actions[:] = [read]
        h.ticks(1)
        r = [e for e in h.of("sense") if e["payload"]["part"] == "folder_read"
             and e["payload"]["via"] == "action"][-1]["payload"]["reading"]
        spans.append((r["from"], r["to"], r["of"], r.get("again_from_start", False)))
    assert spans == [(0, 200, 500, False), (200, 400, 500, False), (400, 500, 500, False), (0, 200, 500, True)]
    entry = next(o for o in h.loop.body.action_input()["effectors"] if o["part"] == "folder_read")
    assert [(f["path"], f["read_to"], f["of"]) for f in entry["files_read"]] == [("book.txt", 200, 500)]
