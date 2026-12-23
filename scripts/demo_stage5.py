"""Stage 5 demo: the body grows, on MockLLM, in a scratch folder.

Morphology and action are scripted here so each rule shows up once; the rest
of the agent runs as usual. Run: .venv/bin/python scripts/demo_stage5.py
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import config  # noqa: E402
from agent.bookmark import Bookmark  # noqa: E402
from agent.llm import MockLLM  # noqa: E402
from agent.loop import Loop  # noqa: E402
from agent.specialists import ACTION, MORPHOLOGY, PERCEPTION  # noqa: E402

# This demo shows the designer answering a request by hand, so the standing approval of the
# outward parts (config.STANDING_APPROVAL) is off here.
config.STANDING_APPROVAL = {}


def design(verb, part, reason, **params):
    return {"kind": "design", "content": f"{verb} {part}", "cites": [],
            "action": {"verb": verb, "args": {"part": part, "reason": reason,
                                              "params": [{"name": k, "value": str(v)} for k, v in params.items()]}}}


def main() -> None:
    config.MORPHOLOGY_INTERVAL = 1  # the demo queues one design a tick
    config.BODY_CHANGE_MIN_TICKS = 3  # shorter than 20, so the demo stays short
    root = Path(tempfile.mkdtemp(prefix="stage5-"))
    designs = [None,
               design("grow", "self_meter", "to know what its body spends"),
               design("grow", "chat_rhythm", "to notice how the designer writes"),   # too soon
               design("prune", "speech", "to be quiet"),
               design("grow", "shell", "to run things"),
               design("grow", "telescope", "to see further"),
               design("grow", "outbox", "to leave notes"),
               None, None,
               design("grow", "folder_read", "to read the designer's notes", folder=str(root / "notes"))]
    actions = [{"kind": "action", "content": "a note", "cites": [],
                             "action": {"verb": "write_outbox", "args": {"name": "note", "text": "ZEBRA-42"}}}]
    nxt = lambda q: q.pop(0) if q else None
    llm = MockLLM(overrides={
        "specialist:morphology": lambda p: {"bids": [d] if (d := nxt(designs)) else []},
        "specialist:action": lambda p: {"bids": [a] if "write_outbox" in json.dumps(p["own"]) and (a := nxt(actions)) else []},
        "regulator": lambda p: {"scores": [{"bid_id": b["id"], "priority": 1.0 if b["kind"] in ("design", "action") else 0.1,
                                            "predicted_dE": 0.0, "why": "demo"} for b in p["bids"]]},
    })
    bm = Bookmark(root / "data")
    posts: list[str] = []
    loop = Loop(bm, llm, specialists=(PERCEPTION, ACTION, dataclasses.replace(MORPHOLOGY, every=1)),
                world_dir=root / "world", notify=posts.append, watchdog_seconds=30)

    def show(since: int) -> int:
        events = list(bm.log)
        for e in events[since:]:
            p = e["payload"]
            if e["type"] == "body":
                print(f"   t{e['tick']} built: {p['change']['verb']} {p['change']['part']}")
            elif e["type"] == "refusal":
                print(f"   t{e['tick']} refused ({p['rule']}): {p['verb']} {p['part']}: {p['reason']}")
            elif e["type"] == "wish":
                print(f"   t{e['tick']} wish: {p['part']} ({p['reason']})")
            elif e["type"] == "body_request" and p["needs_approval"]:
                print(f"   t{e['tick']} waiting for approval: {p['request']} {p['verb']} {p['part']}")
            elif e["type"] == "sense" and e["tick"] is not None and p["part"] == "self_meter" and not getattr(show, "self_meter", False):
                show.meter = True
                print(f"   t{e['tick']} first self_meter reading: {json.dumps(p['reading'])}")
        return len(events)

    print("1. Ten ticks; morphology proposes one design a tick (body changes at most every 3 here)")
    seen = 0
    asyncio.run(loop.run_ticks(10))
    seen = show(seen)
    print("2. The chat shows the request in the palette's own words:")
    print("   " + next(p for p in posts if p.startswith("Request")))
    print("3. The designer approves, naming the agent's own data folder instead:")
    rid = loop.body.pending()[0]["request"]
    print("   " + loop.body.approve(rid, str(bm.dir)))
    asyncio.run(loop.run_ticks(1))
    seen = show(seen)
    print("4. What the outbox holds:")
    print(f"   {[p.name for p in (root / 'world' / 'outbox').iterdir()]}")
    print(f"5. Body plan: {[p['part'] for p in bm.body_plan['parts']]}; log verifies: {bm.log.verify().ok}")
    loop.close()
    bm.close()
    bm2 = Bookmark(root / "data")
    print(f"6. After a restart the plan is: {[p['part'] for p in bm2.body_plan['parts']]}")
    bm2.close()


if __name__ == "__main__":
    main()
