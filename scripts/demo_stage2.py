"""Stage 2 demo: 50 ticks of the loop on MockLLM, then a pause and resume.

Run: .venv/bin/python scripts/demo_stage2.py
"""
from __future__ import annotations

import asyncio
import tempfile
from collections import Counter
from pathlib import Path

from agent import config
from agent.bookmark import Bookmark
from agent.llm import MockLLM
from agent.loop import Loop


async def main() -> None:
    config.REGULATOR_SCORES_BLANK = True  # the demo shows exactness, which needs both scorings
    data = Path(tempfile.mkdtemp()) / "data"
    bm = Bookmark(data)
    loop = Loop(bm, MockLLM())
    await loop.run_ticks(50)
    events = list(bm.log)

    print(f"50 ticks, {len(events)} events, chain ok: {bm.log.verify().ok}")
    tick = [e for e in events if e["tick"] == 50]
    print("tick 50, in order:", " ".join(e["type"] for e in tick))
    adm = next(e for e in tick if e["type"] == "admission")["payload"]
    print("tick 50 ranking (priority x weight):")
    for r in adm["ranking"]:
        mark = "admitted" if r["bid_id"] in adm["admitted"] else ""
        bid = next(e["payload"] for e in tick if e["type"] == "bid" and e["payload"]["id"] == r["bid_id"])
        print(f"   {r['bid_id']:8} {r['weighted']:.3f}  {bid['source']:7} {bid['content'][:60]!r} {mark}")
    print("report now in the slot:\n  ", loop.state.slot.content["report"])
    E = [e["payload"]["E"] for e in events if e["type"] == "metrics"]
    print("E_t, ticks 1-10:", " ".join(f"{x:+.2f}" for x in E[:10]))
    print(f"E_t over 50 ticks: mean {sum(E)/len(E):+.3f}, {sum(x > 0 for x in E)} positive")
    credits = Counter()
    for e in events:
        if e["type"] == "credit":
            for item in e["payload"]["items"]:
                credits[item["source"]] += item["realized_dE"]
    print("realized dE by specialist:", {k: round(v, 3) for k, v in credits.items()})
    loop.close()
    bm.close()

    print("\n-- pause, then resume from the bookmark --")
    bm = Bookmark(data)
    llm = MockLLM()
    loop = Loop(bm, llm)
    await loop.start()
    trace = llm.calls[0].payload["trace"]
    print(f"rebuild trace: {len(trace)} events from tick 50, report events in it: "
          f"{sum(e['type'] == 'report' for e in trace)}")
    print("first report after resume:\n  ", loop.state.slot.content["report"])
    await loop.tick()
    print(f"tick {loop.tick_no} ran; chain ok: {bm.log.verify().ok}")
    loop.close()
    bm.close()


if __name__ == "__main__":
    asyncio.run(main())
