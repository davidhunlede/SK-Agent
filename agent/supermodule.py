"""The supermodule (the designer's): one born part in place of the self, awareness and
consciousness modules. It runs three times every tick, and so keeps track of the agent's
whole process:

1. plan (awareness.py), alongside the specialists: how to use the body's parts, in steps;
2. judge (consciousness.py), alongside the regulator: a verdict on each of action's
   proposals (one that serves neither the need nor the want is not carried out) and an
   orientation;
3. conclude (self_module.py), alongside the monitor: from the tick's whole trace, 4 thoughts
   about the agent.

Every run is given `process`: its own latest run of each kind, rebuilt from the log each
time (latest only, never a history: invariant 6). Its plan, orientation and thoughts go to
action, and only to action, next tick.
"""
from __future__ import annotations

from typing import Any

from agent.bookmark import EventLog

PART = "supermodule"  # its name in the body
SOURCE = "supermodule"  # its name on what it logs
# Each run's output, by the event type it is logged as.
RUNS: tuple[tuple[str, str], ...] = (("plan", "awareness"), ("judgment", "consciousness"),
                                     ("conclusion", "self_thoughts"))


def process(log: EventLog) -> dict[str, Any]:
    """The supermodule's own record: its latest run of each kind (or null before the first)."""
    latest: dict[str, dict[str, Any]] = {}
    wanted = {t: run for run, t in RUNS}
    for e in reversed(log._events):
        run = wanted.get(e["type"])
        if run is not None and run not in latest:
            p = e["payload"]
            content = ({"steps": p.get("steps", [])} if run == "plan" else
                       {"orientation": p.get("orientation", []), "verdicts": p.get("verdicts", [])}
                       if run == "judgment" else {"thoughts": p.get("thoughts", [])})
            latest[run] = {"event": e["id"], "tick": e["tick"], **content}
            if len(latest) == len(RUNS):
                break
    return {run: latest.get(run) for run, _ in RUNS}


def process_events(record: dict[str, Any]) -> set[str]:
    """Every event id in its record, and those its record cites: what it may cite from it."""
    ids: set[str] = set()
    for run in record.values():
        if not run:
            continue
        ids.add(run["event"])
        for x in run.get("steps", []) + run.get("orientation", []) + run.get("thoughts", []):
            ids.update(x.get("cites") or [])
    return ids
