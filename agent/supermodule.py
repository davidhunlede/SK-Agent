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

from agent import config
from agent.bookmark import EventLog

PART = "supermodule"  # its name in the body
SOURCE = "supermodule"  # its name on what it logs
# Each run's output, by the event type it is logged as.
RUNS: tuple[tuple[str, str], ...] = (("plan", "awareness"), ("judgment", "consciousness"),
                                     ("conclusion", "self_thoughts"))


def process(log: EventLog, thinking: bool = False) -> dict[str, Any]:
    """The supermodule's own record: its latest run of each kind (or null before the first).
    With `thinking` (the plan run only, by the designer's choice), its last conclusion carries
    the connected thinking it worked its thoughts into."""
    latest: dict[str, dict[str, Any]] = {}
    wanted = {t: run for run, t in RUNS}
    for e in reversed(log._events):
        run = wanted.get(e["type"])
        if run is not None and run not in latest:
            p = e["payload"]
            content = ({"steps": p.get("steps", [])} if run == "plan" else
                       {"orientation": p.get("orientation", []), "verdicts": p.get("verdicts", [])}
                       if run == "judgment" else {"thoughts": p.get("thoughts", []),
                                                  **({"thinking": p.get("thinking")} if thinking else {})})
            latest[run] = {"event": e["id"], "tick": e["tick"], **content, **_flags(log, e["id"])}
            if len(latest) == len(RUNS):
                break
    return {run: latest.get(run) for run, _ in RUNS}


def _flags(log: EventLog, event_id: str) -> dict[str, Any]:
    """The designer's: what the machinery's audit of a run found, shown to the next run so it
    learns from its own audit (problems, unsupported thoughts, thoughts that only record an act)."""
    start = log.index_of(event_id) or 0
    for e in log._events[start:start + 400]:
        if e["type"] == "audit" and e["payload"].get("of") == event_id:
            p = e["payload"]
            found = {k: p[k] for k in ("problems", "unsupported_thoughts", "act_records") if p.get(k)}
            return {"audit": {"event": e["id"], **found}} if found else {}
    return {}


def changes(log: EventLog, tick: int | None) -> list[dict[str, Any]]:
    """The designer's digest: what is new since the last tick (that tick's acts and this tick so
    far), read from the log each time, never stored (invariant 6). Each item has its event id,
    which a run may cite. No chat text and no resource data."""
    if tick is None:
        return []
    out: list[dict[str, Any]] = []
    for e in log._events:
        if e["tick"] is None or e["tick"] < tick - 1:
            continue
        p, t = e["payload"], e["type"]
        item: dict[str, Any] | None = None
        if t == "sense" and p.get("part") not in ("user_in", "self_meter"):
            r = p.get("reading") or {}
            if p.get("part") == "web_read":
                item = {"read": "web_read", "url": r.get("url"), "from": r.get("from"), "to": r.get("to"),
                        "of": r.get("of"), **({"again_from_start": True} if r.get("again_from_start") else {})}
            elif isinstance(r, dict):
                item = {"read": p.get("part"), **{k: r[k] for k in ("path", "name", "file", "written") if k in r}}
            else:
                item = {"read": p.get("part")}
        elif t == "effector_result" and not p.get("ok"):
            item = {"failed": p.get("bid_id"), "why": p.get("detail") or p.get("error")}
        elif t == "effector" and not p.get("allowed"):
            item = {"not_allowed": p.get("verb"), "bid": p.get("bid_id"), "why": p.get("reason")}
        elif t == "held" and p.get("held"):
            item = {"held": p.get("bid_id"), "why": p.get("why")}
        elif t == "refusal":
            item = {"refused": f"{p.get('verb')} {p.get('part')}", "why": p.get("reason")}
        elif t == "body":
            ch = p.get("change") or {}
            item = {"body_changed": f"{ch.get('verb')} {ch.get('part')}"}
        elif t == "note":
            item = {"note_written": p.get("changed"), "how": p.get("how")}
        elif t == "knowledge":
            failed = [c["text"] for c in p.get("self_claims", []) + p.get("world_claims", []) if not c.get("holds")]
            item = {"note_checked": {"knows_of_itself": p.get("need"), "knows_of_the_world": p.get("want")},
                    **({"claims_failed": failed} if failed else {})}
        elif t == "knowledge_doc":
            item = {"knowledge_recorded": len(p.get("added", [])), "how": p.get("how")}
        elif t == "credit" and p.get("measure") == "need":
            item = {"credit": {"for_tick": p.get("for_tick"), "need_change": p.get("dE")}}
        elif t in ("missed_web_read", "missed_knowledge_record", "passive"):
            item = {"missed": t}
        if item is not None:
            out.append({"event": e["id"], "tick": e["tick"], **item})
    return out[-config.CHANGES_MAX_ITEMS:]


def changes_events(items: list[dict[str, Any]]) -> set[str]:
    return {i["event"] for i in items}


def recent(log: EventLog, cites: list[str], tick: int | None) -> bool:
    """The designer's: whether a citation list includes an event of this tick or the last."""
    if tick is None:
        return True
    for c in cites:
        e = log.get(c)
        if e is not None and e["tick"] is not None and e["tick"] >= tick - 1:
            return True
    return False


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
