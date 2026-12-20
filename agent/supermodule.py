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


def process(log: EventLog, thinking: bool = False, without: tuple[str, ...] = ()) -> dict[str, Any]:
    """The supermodule's own record: its latest run of each kind (or null before the first).
    With `thinking` (the plan run only, by the designer's choice), its last conclusion carries
    the connected thinking it worked its thoughts into. `without` leaves runs out (the judge
    gets no plan, by the designer's choice)."""
    latest: dict[str, dict[str, Any]] = {}
    wanted = {t: run for run, t in RUNS if run not in without}
    plan_audits: dict[str, list[str]] = {}  # the plan's audit problems, by the plan's event id
    for e in reversed(log._events):
        if e["type"] == "audit" and e["payload"].get("kind") == "awareness":
            plan_audits.setdefault(e["payload"].get("of"), list(e["payload"].get("problems") or []))
            continue
        run = wanted.get(e["type"])
        if run is not None and run not in latest:
            p = e["payload"]
            content = ({"steps": p.get("steps", []), "audit_problems": plan_audits.get(e["id"], [])}
                       if run == "plan" else
                       {"orientation": p.get("orientation", []), "verdicts": p.get("verdicts", [])}
                       if run == "judgment" else {"thoughts": p.get("thoughts", []),
                                                  **({"thinking": p.get("thinking")} if thinking else {})})
            latest[run] = {"event": e["id"], "tick": e["tick"], **content}
            if len(latest) == len(wanted):
                break
    return {run: latest.get(run) for run, _ in RUNS if run not in without}


def process_events(record: dict[str, Any]) -> set[str]:
    """Every event id in its record, and those its record cites: what it may cite from it."""
    ids: set[str] = set()
    for run in record.values():
        if not run:
            continue
        ids.add(run["event"])
        for x in run.get("steps", []) + run.get("orientation", []) + run.get("thoughts", []) + (
                [run["thinking"]] if run.get("thinking") else []):
            ids.update(x.get("cites") or [])
    return ids


# --- signs of its learning (the designer's) ----------------------------------------------
# The machinery's learning, read from the log each time and given to every run: the weights
# on each specialist's bids and their last move, the last credit, how much it knows of itself
# and of the world (with the note's claims that held or failed), and the world proportion.
# Facts rebuilt each tick, never stored (invariant 6).

def learning(log: EventLog) -> dict[str, Any]:
    weights: list[dict[str, Any]] = []
    credit = knowledge = proportion = None
    for e in reversed(log._events):
        t = e["type"]
        if t == "weights" and len(weights) < 2:
            weights.append(e)
        elif t == "credit" and credit is None and e["payload"].get("measure") == "need":
            credit = e
        elif t == "knowledge" and knowledge is None:
            knowledge = e
        elif t == "world_proportion" and proportion is None:
            proportion = e
        if len(weights) == 2 and credit and knowledge and proportion:
            break
    out: dict[str, Any] = {"weights": None, "last_credit": None, "knowledge": None, "world_proportion": None}
    if weights:
        now = weights[0]["payload"]["weights"]
        before = weights[1]["payload"]["weights"] if len(weights) > 1 else {}
        out["weights"] = {"event": weights[0]["id"], "tick": weights[0]["tick"],
                          "weights": {k: round(v, 4) for k, v in now.items()},
                          "last_move": {k: round(v - before.get(k, 1.0), 4) for k, v in now.items()
                                        if round(v - before.get(k, 1.0), 4)}}
    if credit is not None:
        p = credit["payload"]
        out["last_credit"] = {"event": credit["id"], "tick": credit["tick"], "for_tick": p["for_tick"],
                              "need_change": p["dE"],
                              "items": [{"bid": i.get("bid_id"), "source": i.get("source"),
                                         "predicted": i.get("predicted_dE"), "realized": i.get("realized_dE")}
                                        for i in p.get("items", [])]}
    if knowledge is not None:
        p = knowledge["payload"]
        out["knowledge"] = {"event": knowledge["id"], "tick": knowledge["tick"], "note": p["note"],
                            "knows_of_itself": p["need"], "knows_of_the_world": p["want"],
                            "self_claims": [{"text": c["text"], "holds": c["holds"], "why": c["why"]}
                                            for c in p.get("self_claims", [])],
                            "world_claims": [{"text": c["text"], "holds": c["holds"], "why": c["why"]}
                                             for c in p.get("world_claims", [])]}
    if proportion is not None:
        out["world_proportion"] = {"event": proportion["id"], "tick": proportion["tick"],
                                   "value": round(proportion["payload"]["value"], 4)}
    return out


def learning_events(signs: dict[str, Any]) -> set[str]:
    """The events behind the signs: what a run may cite from them."""
    return {s["event"] for s in signs.values() if s}
