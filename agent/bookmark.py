"""Persistence: the hash-chained event log and the bookmark built on it.

The bookmark is the event log, the learned weights and the body plan. Never a report.

The log is the authority. Every weight change and body change is an event, and
`weights.json` / `body.json` are saved projections of it, stamped with the log
position they were saved at. Reports are logged (for the designer and the audit)
but nothing here ever hands one back to the agent: `resume_state()` strips them.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from agent import config

GENESIS_HASH = "0" * 64
EVENT_KEYS = frozenset({"id", "tick", "ts", "type", "source", "payload", "prev_hash", "hash"})

# --- Event categories, defined once -------------------------------------------
# Reports: logged, never read back by the agent (no stored self-model).
REPORT_TYPES = frozenset({"report"})
# Machinery-only: resource data, budget notices, the designer's inspection
# commands. Outside the trace; `self_meter` reads usage once grown.
# Exactness metrics and audit verdicts are kept here too: the agent pursues its
# need through the regulator, it is not shown the measure or graded by audits.
# Which models a run used ("models") is recorded for the designer, not the agent.
# The learned weights ("weights") are machinery's too: they act through ranking,
# and the agent is not shown what it has learned about its specialists.
# Scenario markers ("scenario") are the designer's notes for the observation (stage 7).
PRIVATE_TYPES = frozenset({"usage", "budget", "inspection", "metrics", "credit", "audit", "models", "weights",
                           "world_proportion", "scenario", "knowledge", "designer_mark"})
# Outbox contents and the verb that writes them.
OUTBOX_TYPES = frozenset({"outbox_write"})
OUTBOX_VERBS = frozenset({"write_outbox"})
# The world is the agent's environment; its knowledge of the world is its input:
# the events by which something from outside the loop reached it.
WORLD_INPUT_TYPES = frozenset({"user_message", "guest_message", "guest_enter", "guest_leave", "observer_note",
                               "sense", "approval", "decline"})
# The designer's definitions (palette 4): the body is the agent's environment; the world is
# what its parts reach outward. So of its senses' readings, only those of the senses that reach
# the world are world input; self_meter's, the writer's and an invented part's are its
# environment. body.py checks this matches the palette.
WORLD_SENSES = frozenset({"user_in", "chat_rhythm", "inbox", "web_read", "folder_read"})


def is_world_input(event: dict[str, Any]) -> bool:
    """Whether this event is the agent's knowledge of the world: its input from outside."""
    if event["type"] == "sense":
        return event["payload"].get("part") in WORLD_SENSES
    return event["type"] in WORLD_INPUT_TYPES

# Fields components never see: timestamps would leak latency and time of day.
MACHINERY_FIELDS = ("ts", "hash", "prev_hash")


class BookmarkLocked(Exception):
    """Another loop is already running on this bookmark."""


class BookmarkLock:
    """One loop per bookmark. An OS file lock on data/agent.lock: it ends with the
    process, and a copy of data/ is a different file, so copying the agent on
    purpose works while starting it twice by accident does not. The lock records
    nothing about where the bookmark lives, so nothing marks a copy as the copy."""

    NAME = "agent.lock"

    def __init__(self, data_dir: Path | str) -> None:
        self.path = Path(data_dir) / self.NAME
        self._fh = None

    def acquire(self) -> "BookmarkLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise BookmarkLocked(
                f"Another agent is already running on {self.path.parent}. "
                "Only one loop may run on a bookmark. To run a second agent on purpose, "
                "copy data/ and world/ to another folder and start it there."
            ) from None
        self._fh = fh
        return self

    def release(self) -> None:
        if self._fh is not None:
            if os.name == "nt":
                import msvcrt
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "BookmarkLock":
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


class LogTampered(Exception):
    """The log, or its agreement with the bookmark files, is broken. Refuse to start."""

    def __init__(self, event_id: str | None, reason: str) -> None:
        self.event_id = event_id
        self.reason = reason
        where = f"at {event_id}" if event_id else "in the log"
        super().__init__(f"Integrity: bookmark refused, {where}: {reason}")


def canonical(obj: Any) -> bytes:
    """Canonical JSON: sorted keys, no whitespace, UTF-8, no NaN or Infinity."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def event_hash(event_without_hash: dict[str, Any]) -> str:
    """hash = sha256(prev_hash + canonical JSON of the event without hash)."""
    prev = event_without_hash["prev_hash"].encode("ascii")
    return hashlib.sha256(prev + canonical(event_without_hash)).hexdigest()


def component_view(event: dict[str, Any]) -> dict[str, Any]:
    """An event as components may see it: no timestamp, no hashes."""
    return {k: copy.deepcopy(v) for k, v in event.items() if k not in MACHINERY_FIELDS}


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    event_id: str | None = None
    line: int | None = None  # 1-based line number in events.jsonl
    reason: str | None = None


def verify_events(events: list[Any]) -> VerifyResult:
    """Check the chain: ids in sequence, each prev_hash links, each hash recomputes."""
    prev = GENESIS_HASH
    for i, ev in enumerate(events):
        expected_id = f"e-{i + 1}"
        if not isinstance(ev, dict) or set(ev) != EVENT_KEYS:
            return VerifyResult(False, expected_id, i + 1, "malformed event")
        if ev["id"] != expected_id:
            return VerifyResult(False, ev["id"], i + 1, f"expected {expected_id} here (event missing, inserted or moved)")
        if ev["prev_hash"] != prev:
            return VerifyResult(False, ev["id"], i + 1, "prev_hash does not link to the event before it")
        body = {k: v for k, v in ev.items() if k != "hash"}
        try:
            recomputed = event_hash(body)
        except (ValueError, TypeError):
            return VerifyResult(False, ev["id"], i + 1, "event cannot be canonicalised")
        if ev["hash"] != recomputed:
            return VerifyResult(False, ev["id"], i + 1, "hash does not match the event's contents")
        prev = ev["hash"]
    return VerifyResult(True)


class EventLog:
    """Append-only, hash-chained log in data/events.jsonl. One writer, thread-safe."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._events: list[dict[str, Any]] = []
        self._torn: tuple[int, str] | None = None
        self._load()
        self._fh = open(self.path, "ab")
        if self._torn is not None:
            size, side = self._torn
            self.append("integrity", "machinery", {
                "kind": "torn_tail",
                "detail": "an unfinished last line (a crash mid-write) was set aside",
                "bytes": size,
                "side_file": side,
            })

    # --- loading and verification ---

    def _load(self) -> None:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch()
            return
        data = self.path.read_bytes()
        if not data:
            return
        lines = data.split(b"\n")
        tail = lines.pop()  # b"" when the file ends with a newline
        parsed: list[Any] = []
        for n, raw in enumerate(lines, start=1):
            try:
                parsed.append(json.loads(raw))
            except ValueError:
                raise LogTampered(f"line {n}", "line is not valid JSON") from None
        result = verify_events(parsed)
        if not result.ok:
            raise LogTampered(result.event_id, f"{result.reason} (line {result.line})")
        if tail:
            # No trailing newline: either a complete event whose newline was lost,
            # or a torn write. Only an event that verifies is kept.
            try:
                candidate = json.loads(tail)
                complete = verify_events(parsed + [candidate]).ok
            except ValueError:
                complete = False
            if complete:
                with open(self.path, "ab") as fh:
                    fh.write(b"\n")
                parsed.append(candidate)
            else:
                side = self.path.with_name(f"{self.path.name}.torn-{len(parsed) + 1}")
                side.write_bytes(tail)
                with open(self.path, "r+b") as fh:
                    fh.truncate(len(data) - len(tail))
                self._torn = (len(tail), side.name)
        self._events = parsed

    def verify(self) -> VerifyResult:
        """Re-read the file from disk and verify it."""
        with self._lock:
            self._fh.flush()
            raw = self.path.read_bytes().split(b"\n")
        if raw and raw[-1] == b"":
            raw.pop()
        events: list[Any] = []
        for n, line in enumerate(raw, start=1):
            try:
                events.append(json.loads(line))
            except ValueError:
                return VerifyResult(False, None, n, "line is not valid JSON")
        return verify_events(events)

    # --- writing ---

    def append(self, type: str, source: str, payload: dict[str, Any], tick: int | None = None) -> dict[str, Any]:
        with self._lock:
            event: dict[str, Any] = {
                "id": f"e-{len(self._events) + 1}",
                "tick": tick,
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "type": type,
                "source": source,
                "payload": copy.deepcopy(payload),
                "prev_hash": self.head_hash,
            }
            event["hash"] = event_hash(event)
            self._fh.write(canonical(event) + b"\n")
            self._fh.flush()
            self._events.append(event)
            return copy.deepcopy(event)

    def sync(self) -> None:
        with self._lock:
            self._fh.flush()
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self.sync()
                self._fh.close()

    # --- reading ---

    @property
    def head_hash(self) -> str:
        return self._events[-1]["hash"] if self._events else GENESIS_HASH

    @property
    def head_id(self) -> str | None:
        return self._events[-1]["id"] if self._events else None

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        with self._lock:
            snapshot = list(self._events)
        return (copy.deepcopy(e) for e in snapshot)

    def index_of(self, event_id: str) -> int | None:
        if not event_id.startswith("e-"):
            return None
        try:
            i = int(event_id[2:]) - 1
        except ValueError:
            return None
        return i if 0 <= i < len(self._events) else None

    def get(self, event_id: str) -> dict[str, Any] | None:
        i = self.index_of(event_id)
        return copy.deepcopy(self._events[i]) if i is not None else None


@dataclass(frozen=True)
class ResumeState:
    """What a new run starts from. Deliberately has no report."""

    last_tick: int
    last_tick_complete: bool
    head_id: str | None
    head_hash: str
    weights: dict[str, float]
    body_plan: dict[str, Any]
    last_trace: tuple[dict[str, Any], ...]  # component views, reports removed, slot blank


class Bookmark:
    """Event log + learned weights + body plan, in data/."""

    WEIGHTS_FILE = "weights.json"
    BODY_FILE = "body.json"

    def __init__(self, data_dir: Path | str = config.DATA_DIR) -> None:
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = EventLog(self.dir / "events.jsonl")
        born_now = False
        if not any(e["type"] == "birth" for e in self.log._events):
            if any(e["type"] != "integrity" for e in self.log._events):
                raise LogTampered("e-1", "the log has no birth event")
            self._birth()
            born_now = True
        self._check_files(born_now)
        self._align_weights()
        self._align_body()
        self.save()

    def _align_weights(self) -> None:
        """One weight per current specialist. A bookmark from before a specialist was
        removed (memory) or added gets its weights brought in line, as a logged change."""
        weights = self._replay()[0]
        if set(weights) == set(config.SPECIALISTS):
            return
        renamed = {old: new for old, new in config.RENAMED_SPECIALISTS.items()
                   if old in weights and new in config.SPECIALISTS and new not in weights}
        carried = {**weights, **{new: weights[old] for old, new in renamed.items()}}
        aligned = {s: float(carried.get(s, config.WEIGHT_INITIAL)) for s in config.SPECIALISTS}
        self.log.append("weights", "machinery", {"weights": aligned, "aligned": {
            "removed": sorted(set(weights) - set(config.SPECIALISTS)),
            "added": sorted(set(config.SPECIALISTS) - set(weights)),
            **({"renamed": renamed} if renamed else {})}}, None)

    def _align_body(self) -> None:
        """The body is the architecture (the designer's choice). A bookmark born with
        `chat` gets the architecture as its born parts in its place, keeping what it
        grew, as a logged change."""
        plan = self._replay()[1]
        have = [p["part"] for p in plan.get("parts", [])]
        removed = [p for p in have if p in config.REMOVED_PARTS]
        added = [b for b in config.BORN_PARTS if b not in have]
        if not added and not removed and "chat" not in have:
            return
        grown = [p for p in plan.get("parts", []) if p["part"] not in config.BORN_PARTS
                 and p["part"] != "chat" and p["part"] not in config.REMOVED_PARTS]
        new = {"parts": copy.deepcopy(config.BIRTH_BODY_PLAN["parts"]) + grown}
        reasons = []
        if "chat" in have:
            reasons.append("the designer made the architecture the body; the chat is part of the world")
        elif added:
            reasons.append(f"the designer added {', '.join(added)} to the architecture it is born with")
        if removed:
            reasons.append(f"the designer took {', '.join(removed)} off the palette, so it is pruned")
        self.log.append("body", "machinery", {"plan": new, "change": {
            "verb": "align", "part": "architecture", "by": "designer", "added": added, "removed": removed,
            "reason": "; ".join(reasons)}}, None)

    # --- state, derived from the log ---

    def _replay(self, upto: int | None = None) -> tuple[dict[str, float], dict[str, Any], float]:
        """Weights, body plan and world proportion, as of an event index."""
        events = self.log._events if upto is None else self.log._events[: upto + 1]
        weights: dict[str, float] = {}
        plan: dict[str, Any] = {}
        proportion = config.WORLD_PROPORTION  # bookmarks born before stage 6 start here
        for e in events:
            if e["type"] == "birth":
                weights, plan = e["payload"]["weights"], e["payload"]["body_plan"]
                proportion = e["payload"].get("world_proportion", proportion)
            elif e["type"] == "weights":
                weights = e["payload"]["weights"]
            elif e["type"] == "body":
                plan = e["payload"]["plan"]
            elif e["type"] == "world_proportion":
                proportion = e["payload"]["value"]
        return copy.deepcopy(weights), copy.deepcopy(plan), proportion

    @property
    def weights(self) -> dict[str, float]:
        return self._replay()[0]

    @property
    def body_plan(self) -> dict[str, Any]:
        return self._replay()[1]

    @property
    def world_proportion(self) -> float:
        return self._replay()[2]

    def _birth(self) -> None:
        self.log.append("birth", "machinery", {
            "weights": {s: config.WEIGHT_INITIAL for s in config.SPECIALISTS},
            "body_plan": copy.deepcopy(config.BIRTH_BODY_PLAN),
            "world_proportion": config.WORLD_PROPORTION,
        }, tick=None)

    # --- machinery-only changes (components never call these) ---

    def record_weights(self, weights: dict[str, float], tick: int | None = None) -> None:
        if set(weights) != set(config.SPECIALISTS):
            raise ValueError("weights must cover exactly the specialists")
        for name, w in weights.items():
            if not (config.WEIGHT_MIN <= float(w) <= config.WEIGHT_MAX):
                raise ValueError(f"weight for {name} out of bounds: {w}")
        self.log.append("weights", "machinery", {"weights": {k: float(v) for k, v in weights.items()}}, tick)

    def record_world_proportion(self, value: float, dE: float, tick: int | None = None) -> None:
        if not config.WORLD_PROPORTION_MIN <= value <= config.WORLD_PROPORTION_MAX:
            raise ValueError(f"world proportion out of bounds: {value}")
        self.log.append("world_proportion", "machinery", {"value": float(value), "dE": dE}, tick)

    def record_body_plan(self, plan: dict[str, Any], change: dict[str, Any], tick: int | None = None) -> None:
        self.log.append("body", "machinery", {"plan": plan, "change": change}, tick)

    # --- saving and checking the files ---

    def _write_json(self, name: str, obj: dict[str, Any]) -> None:
        tmp = self.dir / f".{name}.tmp"
        tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with open(tmp, "r+b") as fh:  # Windows can only flush a handle open for writing
            os.fsync(fh.fileno())
        os.replace(tmp, self.dir / name)

    def save(self) -> None:
        """Sync the log, then write the files stamped with the log head."""
        self.log.sync()
        weights, plan, proportion = self._replay()
        as_of = {"id": self.log.head_id, "hash": self.log.head_hash}
        self._write_json(self.WEIGHTS_FILE, {"as_of": as_of, "weights": weights, "world_proportion": proportion})
        self._write_json(self.BODY_FILE, {"as_of": as_of, "body_plan": plan})

    def _check_files(self, born_now: bool) -> None:
        for name, key, pick in (
            (self.WEIGHTS_FILE, "weights", 0),
            (self.BODY_FILE, "body_plan", 1),
        ):
            path = self.dir / name
            if not path.exists():
                if not born_now:
                    self._note_restore(name, "missing")
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                as_of = data["as_of"]
                value = data[key]
            except (ValueError, KeyError, TypeError):
                self._note_restore(name, "unreadable")
                continue
            idx = self.log.index_of(str(as_of.get("id")))
            if idx is None or self.log._events[idx]["hash"] != as_of.get("hash"):
                raise LogTampered(
                    as_of.get("id"),
                    f"{name} was saved at this event, which the log no longer has as saved "
                    "(log cut back or rewritten, or the file's stamp edited)",
                )
            replayed = self._replay(idx)
            if value != replayed[pick] or (
                    pick == 0 and data.get("world_proportion", replayed[2]) != replayed[2]):
                self._note_restore(name, "disagreed with the log")
            # A file that matches the log at its stamp but is behind the head
            # (a crash between append and save) is simply caught up by save().

    def _note_restore(self, name: str, reason: str) -> None:
        self.log.append("integrity", "machinery", {
            "kind": "bookmark_file_restored",
            "file": name,
            "reason": reason,
            "detail": f"{name} {reason}; rewritten from the log",
        })

    # --- resume ---

    def resume_state(self) -> ResumeState:
        events = self.log._events
        ticks = [e["tick"] for e in events if e["tick"] is not None]
        last = max(ticks) if ticks else 0
        trace: list[dict[str, Any]] = []
        for e in events:
            if e["tick"] != last or not ticks:
                continue
            if e["type"] in REPORT_TYPES or e["type"] in PRIVATE_TYPES:
                continue
            view = component_view(e)
            if view["type"] == "shared_state":
                view["payload"]["slot"] = None  # the report slot is blank on resume
            trace.append(view)
        weights, plan, _ = self._replay()
        return ResumeState(
            last_tick=last,
            last_tick_complete=any(e["type"] == "tick_end" and e["tick"] == last for e in events),
            head_id=self.log.head_id,
            head_hash=self.log.head_hash,
            weights=weights,
            body_plan=plan,
            last_trace=tuple(trace),
        )

    def close(self) -> None:
        self.log.close()
