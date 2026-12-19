"""Stage 1 demo: the integrity layer on its own, in a throwaway data folder.

Run: .venv/bin/python scripts/demo_stage1.py
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from agent.bookmark import Bookmark, LogTampered
from agent.integrity import Integrity


def bid(tick: int, text: str) -> dict:
    return {"id": f"b-{tick}-1", "source": "action", "part": None, "kind": "utterance",
            "content": text, "action": {"verb": "say", "args": {"to": "user", "text": text}}, "cites": []}


def say(args: dict) -> None:
    print(f"      [chat] agent says: {args['text']!r}")


def main() -> None:
    data = Path(tempfile.mkdtemp()) / "data"

    print("1. Birth, and the first tick is mute")
    bm = Bookmark(data)
    integ = Integrity(bm, watchdog_seconds=0.2)
    integ.gate.register("say", say)
    integ.begin_tick(1)
    b1 = bid(1, "hello")
    t1 = integ.issue_token([b1])
    print("   tick 1:", integ.gate.execute(t1, b1).reason)
    integ.complete_tick()
    integ.begin_tick(2)
    b2 = bid(2, "hello again")
    t2 = integ.issue_token([b2])
    print("   tick 2:", "allowed" if integ.gate.execute(t2, b2).allowed else "refused")
    integ.complete_tick()

    print("2. A stale token")
    print("   tick 2's token after tick 2 ended:", integ.gate.execute(t2, b2).reason)

    print("3. The watchdog")
    integ.begin_tick(3)
    b3 = bid(3, "too late")
    t3 = integ.issue_token([b3])
    time.sleep(0.4)  # the tick hangs past WATCHDOG_SECONDS
    print("   effectors enabled:", integ.gate.enabled, "| reason:", integ.gate.disabled_reason)
    print("   tick 3's late action:", integ.gate.execute(t3, b3).reason)
    print("   tick 3 completes:", integ.complete_tick())

    print("4. A report is logged, then the run stops")
    integ.watchdog_seconds = 5
    integ.begin_tick(4)
    rep = bm.log.append("report", "monitor", {"report": "SECRET-REPORT-TEXT", "claims": [], "open_questions": []}, tick=4)
    bm.log.append("shared_state", "machinery", {"items": [], "slot": rep["id"]}, tick=4)
    integ.issue_token([])
    integ.complete_tick()
    integ.close()
    bm.close()

    print("5. Resume from the bookmark")
    bm = Bookmark(data)
    state = bm.resume_state()
    print(f"   last tick {state.last_tick} (complete: {state.last_tick_complete}), head {state.head_id}")
    print("   trace types:", [e["type"] for e in state.last_trace])
    print("   report text in resumed state:", "SECRET-REPORT-TEXT" in json.dumps(state.__dict__))
    print("   report text still in the log:", "SECRET-REPORT-TEXT" in (data / "events.jsonl").read_text())
    print("   effectors enabled after restart:", Integrity(bm).gate.enabled)
    bm.close()

    print("6. Tampering with one line of the log")
    path = data / "events.jsonl"
    lines = path.read_text().splitlines()
    edited = lines[0].replace('"personal":1.0', '"personal":4.0')  # quietly raise a weight at birth
    assert edited != lines[0]
    lines[0] = edited
    path.write_text("\n".join(lines) + "\n")
    try:
        Bookmark(data)
    except LogTampered as err:
        print("  ", err)


if __name__ == "__main__":
    main()
