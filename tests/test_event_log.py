"""The hash chain: a clean log verifies; tampering is detected; a torn tail is a crash."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.bookmark import Bookmark, LogTampered, canonical, event_hash

from .conftest import events_of


def build(data_dir: Path, n: int = 5) -> Path:
    bm = Bookmark(data_dir)
    for i in range(n):
        bm.log.append("note", "test", {"i": i, "text": f"event {i}"}, tick=i + 1)
    bm.save()  # files stamped at the head, as at the end of a tick
    bm.close()
    return data_dir / "events.jsonl"


def lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def write(path: Path, ls: list[str]) -> None:
    path.write_text("\n".join(ls) + "\n", encoding="utf-8")


def test_clean_chain_verifies_and_reopens(data_dir):
    path = build(data_dir)
    bm = Bookmark(data_dir)
    assert bm.log.verify().ok
    assert [e["id"] for e in bm.log] == [f"e-{i}" for i in range(1, 7)]
    first = json.loads(lines(path)[0])
    assert first["prev_hash"] == "0" * 64 and first["type"] == "birth"
    bm.close()


def test_hash_matches_spec(data_dir):
    path = build(data_dir, 1)
    ev = json.loads(lines(path)[1])
    body = {k: v for k, v in ev.items() if k != "hash"}
    import hashlib
    assert ev["hash"] == hashlib.sha256(ev["prev_hash"].encode() + canonical(body)).hexdigest()
    assert ev["hash"] == event_hash(body)


def test_edited_payload_detected(data_dir):
    path = build(data_dir)
    ls = lines(path)
    ls[3] = ls[3].replace("event 2", "event X")
    write(path, ls)
    with pytest.raises(LogTampered) as err:
        Bookmark(data_dir)
    assert err.value.event_id == "e-4"
    assert "hash does not match" in err.value.reason


def test_deleted_event_detected(data_dir):
    path = build(data_dir)
    ls = lines(path)
    del ls[2]
    write(path, ls)
    with pytest.raises(LogTampered) as err:
        Bookmark(data_dir)
    assert err.value.event_id == "e-4"


def test_reordered_events_detected(data_dir):
    path = build(data_dir)
    ls = lines(path)
    ls[2], ls[3] = ls[3], ls[2]
    write(path, ls)
    with pytest.raises(LogTampered):
        Bookmark(data_dir)


def test_inserted_forged_event_detected(data_dir):
    """A forged event with a self-consistent hash still breaks the next link."""
    path = build(data_dir)
    ls = lines(path)
    prev = json.loads(ls[2])
    forged = {"id": "e-4", "tick": 3, "ts": prev["ts"], "type": "note", "source": "test",
              "payload": {"text": "forged"}, "prev_hash": prev["hash"]}
    forged["hash"] = event_hash(forged)
    ls.insert(3, canonical(forged).decode())
    write(path, ls)
    with pytest.raises(LogTampered) as err:
        Bookmark(data_dir)
    # The forged line verifies on its own; the original e-4 after it no longer fits.
    assert err.value.event_id == "e-4" and "line 5" in err.value.reason


def test_tail_cut_back_past_last_save_detected(data_dir):
    """A chain alone can't see a cut tail; the files' stamp can, back to the last save."""
    path = build(data_dir)
    ls = lines(path)
    write(path, ls[:3])
    with pytest.raises(LogTampered) as err:
        Bookmark(data_dir)
    assert "no longer has" in err.value.reason


def test_torn_last_line_is_a_crash_not_tampering(data_dir):
    path = build(data_dir)
    with open(path, "ab") as fh:
        fh.write(b'{"id":"e-7","tick":6,"ts":"2026-')  # crash mid-write
    bm = Bookmark(data_dir)
    assert bm.log.verify().ok
    torn = [e for e in events_of(bm, "integrity") if e["payload"]["kind"] == "torn_tail"]
    assert len(torn) == 1
    assert (data_dir / torn[0]["payload"]["side_file"]).read_bytes().startswith(b'{"id":"e-7"')
    bm.close()


def test_complete_event_missing_only_its_newline_is_kept(data_dir):
    path = build(data_dir)
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    bm = Bookmark(data_dir)
    assert len(bm.log) == 6 and not events_of(bm, "integrity")
    bm.close()
