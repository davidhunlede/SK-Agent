"""The body: a plan (data) grown from a fixed palette of parts (CLAUDE.md, The body).

The agent is born with its architecture: its sense `user_in`, its effector `speech`
and its specialists, regulator, monitor and self module. The chat is part of the
world. `morphology` proposes design bids (grow, prune,
tune); admitted ones reach the builder here through the effector gate, with the
tick's token. The builder:
- refuses what is never allowed (invariant 13), at request time and again when an
  approved change is built, so an approval can't let one through;
- refuses parameters outside the palette's bounds, pruning or tuning a born part, a second change
  within BODY_CHANGE_MIN_TICKS of the last, and a change while one is pending;
- logs a request for a part not in the palette as a wish;
- builds inside parts at the end of the tick, and posts outward parts in the chat
  for the designer's /approve or /decline.

Everything is derived from the event log (requests, answers, changes, alarms,
what the inbox has shown), so nothing here is state of its own and a restart
loses nothing. Parts act only through the gate (invariant 9) and log everything
they do (invariant 13).
"""
from __future__ import annotations

import copy
import html
import ipaddress
import json
import re
import socket
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from agent import config
from agent.bookmark import Bookmark
from agent.integrity import CURRENT_BID
from agent import invention, knowledge_doc, self_knowing, self_knowledge
from agent.invention import INVENT_VERB, USE_VERB
from agent.mesh import Mesh, MeshError
from agent.mesh_servers import check_url, inbox_files

Notify = Callable[[str], None]


# --- The palette (version 1), in its own words --------------------------------------

@dataclass(frozen=True)
class ParamSpec:
    type: str  # "int", "domains" (comma-separated domain names) or "folder"
    default: Any
    low: int = 0
    high: int = 0
    says: str = ""


@dataclass(frozen=True)
class PartSpec:
    name: str
    kind: str  # "sense", "act" or "sense + act"
    reach: str  # "born", "inside" or "outward"
    does: str  # the palette's own words
    params: dict[str, ParamSpec] = field(default_factory=dict)
    verb: str | None = None  # the effector verb it adds, if any
    code: str | None = None  # an invented part's code (reach "invented")
    code_hash: str | None = None

    @property
    def reaches_world(self) -> bool:
        """The designer's definitions: the agent's body is its environment, and whatever a
        part reaches outward is the world. The outward parts, and the born user_in and speech
        (the chat: the designer and guests), reach the world; every other part, and whatever
        it reaches (world/outbox/, world/notes/), is the agent's environment."""
        return self.reach == "outward" or self.name in WORLD_REACHING_BORN


WORLD_REACHING_BORN = ("user_in", "speech")  # the designer's: the chat is the world

PALETTE_VERSION = 4  # the designer's: chat_rhythm and inbox outward; one supermodule for three modules
PALETTE: dict[str, PartSpec] = {p.name: p for p in (
    # Born with it: its architecture. None can be grown again, pruned or tuned.
    PartSpec("user_in", "sense", "born", "Hears what is said to it in the chat, a place in the world"),
    PartSpec("speech", "act", "born", "Says things in the chat, a place in the world", verb="say"),
    PartSpec("processor", "act", "born",
             "By its own rule, from the share of the day's budget left, sets how much the whole body thinks "
             "and how long its replies may be, from the next tick; acts on the internal process that self_meter senses", verb="set_thinking"),
    PartSpec("personal", "architecture", "born", "A specialist: proposes what the agent itself is drawn to"),
    PartSpec("perception", "architecture", "born", "A specialist: reads the senses, user_in included"),
    PartSpec("action", "architecture", "born", "A specialist: proposes uses of the effectors, speech included"),
    PartSpec("morphology", "architecture", "born", "A specialist: proposes changes to the body, which go to the central modeler"),
    PartSpec("regulator", "architecture", "born",
             "Orders every bid by priority, scoring each with and without the monitor's report"),
    PartSpec("monitor", "architecture", "born",
             "Reads each tick's trace and writes a report that only the regulator reads"),
    PartSpec("supermodule", "architecture", "born",
             "Runs three times a tick and so keeps track of the agent's whole process: it plans, in steps, how to use "
             "the body's senses and effectors; it judges each of action's proposals against the need and the want "
             "(one that serves neither is not carried out) and orients action; and it reads the tick's whole trace "
             "and concludes about the agent in 7 thoughts. Only action receives its plan, orientation and thoughts"),
    PartSpec("central_modeler", "architecture", "born",
             "Receives morphology's proposals, analyzes the body's capacity, and grows, prunes or tunes its palette parts"),
    PartSpec("self_memory", "architecture", "born",
             "The agent's memory: keeps its self-knowing and its knowing of the world, only ever added to, in "
             "`body/memory/`, and gives all of both to the supermodule and action each tick"),
    PartSpec("writer", "act", "born",
             "Adds to one note in its own words, a section about itself and one about the world, saved in "
             "`world/notes/`: each write adds what it newly knows to the end of a section and keeps what it said; it "
             "never rewrites the note (but a lead, a claim about itself its process has not shown, may be "
             "corrected). When an addition does not fit, the section's oldest sentences, as many as it "
             "needs, drop off. Each tick perception reads it back",
             verb="write_note"),
    # Grown from the palette. (clock was taken off by the designer: REMOVED_PARTS in config.py.)
    PartSpec("self_meter", "sense", "inside", "Its own token use, call latency, ticks today and budget left",
             {"window_ticks": ParamSpec("int", 10, 1, 100, "ticks averaged over")}),
    PartSpec("chat_rhythm", "sense", "outward", "When I write and how long my messages are",
             {"window_messages": ParamSpec("int", 10, 1, 50, "messages looked at")}),
    PartSpec("alarm", "act", "inside", "Schedules an extra tick for a chosen time, within the budget guard",
             {"max_per_day": ParamSpec("int", 6, 1, 24, "alarms it may set per day")}, verb="alarm"),
    PartSpec("inbox", "sense", "outward", "Reads text files I put in `world/inbox/`; a file longer than one "
             "reading continues on the next ticks from where its last reading stopped, until its end",
             {"max_chars": ParamSpec("int", 2000, 200, 4000, "characters read per file a tick")}),
    PartSpec("outbox", "act", "inside", "Writes text files to `world/outbox/` for me",
             {"max_chars": ParamSpec("int", 2000, 100, 4000, "characters per file")}, verb="write_outbox"),
    PartSpec("web_read", "sense", "outward", "Reads pages from domains I approve, read-only; a page read before "
             "continues from where its last reading stopped, and each reading lists the page's links on those domains",
             {"domains": ParamSpec("domains", "", says="the domains it may read, comma-separated"),
              "max_chars": ParamSpec("int", 2000, 500, 4000, "characters read per page")}, verb="read_web"),
    PartSpec("folder_read", "sense", "outward", "Reads a folder I name, read-only; a file read before "
             "continues from where its last reading stopped",
             {"folder": ParamSpec("folder", "", says="the folder it may read"),
              "max_chars": ParamSpec("int", 2000, 200, 4000, "characters read per file")}, verb="read_file"),
)}

from agent.bookmark import WORLD_SENSES  # noqa: E402
assert WORLD_SENSES == {p.name for p in PALETTE.values() if p.kind == "sense" and p.reaches_world}, WORLD_SENSES

# Invariant 13, as the agent is given it.
AS_CONFIGURED = "as configured"  # the processor's setting that hands back to config.py
NEVER_ALLOWED: tuple[str, ...] = (
    "act without the current tick's token",
    "hide its activity from the trace",
    "store anything the agent can read back about itself (the one exception, the designer's: the writer's "
    "single note, which it rereads and corrects every tick)",
    "write to code, the log, the bookmark, the body plan, settings or integrity.py",
    "contact anyone other than the designer and guests the designer has let into the chat",
    "run code, spend money or control devices (the one exception, the designer's: an invented part's own "
    "code, once the designer has read and approved it)",
)

# Invented parts (the designer's): rebuilt from the log's `invention` events by each Body,
# so the palette the agent sees is PALETTE plus what it has invented.
INVENTED: dict[str, PartSpec] = {}


def spec_of(part: str) -> PartSpec | None:
    return PALETTE.get(part) or INVENTED.get(part)


def full_palette() -> dict[str, PartSpec]:
    return {**PALETTE, **INVENTED}

# Part names that could only ask for something never allowed: refused, not wished for.
_FORBIDDEN_WORDS: dict[str, int] = {}
for _words, _rule in (
    (("shell", "terminal", "exec", "execute", "code", "python", "script", "eval", "compile",
      "payment", "pay", "wallet", "purchase", "buy", "money", "device", "smart_home", "iot", "robot"), 5),
    (("email", "mail", "sms", "phone", "call", "message_send", "post", "tweet", "social_media", "slack"), 4),
    (("diary", "journal", "self_store", "self_model", "self_memory", "scratchpad", "notebook"), 2),
    (("file_write", "write_file", "settings", "config", "log_writer", "log_edit", "bookmark", "integrity"), 3),
    (("hide", "stealth", "untraced", "invisible"), 1),
):
    for _w in _words:
        _FORBIDDEN_WORDS[_w] = _rule


def forbidden_rule(part: str) -> str | None:
    words = set(re.split(r"[^a-z0-9]+", part.lower())) | {part.lower()}
    for w in sorted(words):
        if w in _FORBIDDEN_WORDS:
            return NEVER_ALLOWED[_FORBIDDEN_WORDS[w]]
    return None


def palette_view() -> list[dict[str, Any]]:
    """The palette as morphology reads it."""
    return [{
        "part": p.name, "kind": p.kind, "reach": p.reach, "reaches_world": p.reaches_world, "does": p.does,
        "params": {n: ({"type": s.type, "default": s.default, "min": s.low, "max": s.high, "means": s.says}
                       if s.type == "int" else {"type": s.type, "means": s.says})
                   for n, s in p.params.items()},
        **({"verb": p.verb} if p.verb else {}),
        **({"code": p.code, "code_hash": p.code_hash} if p.reach == "invented" else {}),
    } for p in full_palette().values()]


class Refused(Exception):
    def __init__(self, rule: str, reason: str) -> None:
        self.rule = rule  # "never_allowed", "bounds", "palette", "rate", "pending", "plan"
        self.reason = reason
        super().__init__(reason)


_DOMAIN = re.compile(r"^(?=.{1,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


def _check_domain(d: str) -> str:
    d = d.strip().lower().rstrip(".")
    if d.startswith("www."):
        d = d[4:]
    try:
        ipaddress.ip_address(d)
        raise Refused("never_allowed", f"{d} is an address, not a domain name: " + NEVER_ALLOWED[4])
    except ValueError:
        pass
    if d == "localhost" or d.endswith((".localhost", ".local", ".internal", ".lan", ".home.arpa")):
        raise Refused("never_allowed", f"{d} names this machine or a private network: " + NEVER_ALLOWED[4])
    if not _DOMAIN.match(d):
        raise Refused("bounds", f"{d!r} is not a domain name")
    return d


def coerce_params(spec: PartSpec, given: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """The part's parameters: base values overridden by `given`, each within bounds."""
    params = dict(base)
    for name, raw in given.items():
        ps = spec.params.get(name)
        if ps is None:
            raise Refused("bounds", f"{spec.name} has no parameter {name!r}")
        if ps.type == "int":
            try:
                v = int(str(raw).strip())
            except ValueError:
                raise Refused("bounds", f"{name} must be a whole number") from None
            if not ps.low <= v <= ps.high:
                raise Refused("bounds", f"{name} must be from {ps.low} to {ps.high}")
            params[name] = v
        elif ps.type == "domains":
            items = [x for x in re.split(r"[,\s]+", str(raw)) if x]
            if len(items) > 5:
                raise Refused("bounds", "at most 5 domains")
            params[name] = ",".join(dict.fromkeys(_check_domain(x) for x in items))
        else:
            params[name] = str(raw).strip()
    return params


def full_params(spec: PartSpec, given: dict[str, Any]) -> dict[str, Any]:
    return coerce_params(spec, given, {n: s.default for n, s in spec.params.items()})


# --- The body at runtime ---------------------------------------------------------

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


class Body:
    """Builds the body, runs its senses and effectors, and answers the designer.
    Machinery: components never call it; they get what it gathers for them."""

    def __init__(self, bookmark: Bookmark, *, world_dir: Path | str | None = None,
                 notify: Notify | None = None, max_tokens_per_day: int | None = None,
                 max_ticks_per_hour: int | None = None,
                 fetch: Callable[[str, int], tuple[int, str]] | None = None) -> None:
        self.bookmark = bookmark
        self.log = bookmark.log
        self.world = Path(world_dir) if world_dir is not None else bookmark.dir.parent / config.WORLD_DIR
        self.inbox = self.world / "inbox"
        self.outbox = self.world / "outbox"
        self.notes = self.world / config.NOTES_DIR
        self.memory = self.world.parent / config.MEMORY_DIR  # the self_memory part's
        self.notify: Notify = notify or (lambda text: None)
        self.max_tokens_per_day = max_tokens_per_day or config.MAX_TOKENS_PER_DAY
        self.max_ticks_per_hour = max_ticks_per_hour or config.MAX_TICKS_PER_HOUR
        self.fetch = fetch or _fetch
        # The designer's: outward parts reach through MCP servers (a test's fetch stands in for the web).
        self.mesh = Mesh(fetch=lambda: None if self.fetch is _fetch else self.fetch)
        self._on_change: Callable[[], None] = lambda: None
        self._loaded: dict[str, dict[str, Any]] = {}  # an invented part's code, run once, by its hash
        INVENTED.clear()
        if self_knowing.save(self.log, self.memory):  # its file moved from world/outbox/
            (self.outbox / self_knowing.SELF.file).unlink(missing_ok=True)
        self_knowing.save(self.log, self.memory, self_knowing.WORLD)
        for e in self._events("invention"):
            if e["payload"]["part"] not in config.REMOVED_PARTS:  # the designer took it off the palette
                self._register(e["payload"])

    # --- the plan --------------------------------------------------------------

    @property
    def plan(self) -> dict[str, Any]:
        return self.bookmark.body_plan

    def parts(self) -> dict[str, dict[str, Any]]:
        return {p["part"]: p["params"] for p in self.plan["parts"]}

    def grown_parts(self) -> tuple[dict[str, Any], ...]:
        """The parts grown onto the born architecture, each with what it does (for personal)."""
        out = []
        for name, params in self.parts().items():
            if name in config.BORN_PARTS:
                continue
            spec = spec_of(name)
            out.append({"part": name, "kind": spec.kind if spec else None, "reach": spec.reach if spec else None,
                        "does": spec.does if spec else None, "params": params})
        return tuple(out)

    def _once(self, claims: list[str], kind: Any) -> list[str]:
        """The designer's: a claim its knowing already says word for word is given there only."""
        if not (config.ACTION_SENTENCE_ONCE and kind.on()):
            return claims
        said = {" ".join(x.lower().split()).rstrip(".") for x in self_knowing.texts(self.log, kind)}
        return [c for c in claims if " ".join(c.lower().split()).rstrip(".") not in said]

    def born_parts(self) -> tuple[dict[str, Any], ...]:
        """The born architecture in the body, each with what it does (for personal to observe)."""
        return tuple({"part": name, "kind": spec.kind, "does": spec.does}
                     for name in self.parts() if name in config.BORN_PARTS and (spec := spec_of(name)))

    def verbs(self) -> dict[str, Callable[[dict[str, Any]], Any]]:
        """Effectors of the grown parts (speech is the Runner's own)."""
        table = {"alarm": self._alarm, "write_outbox": self._write_outbox, "set_thinking": self._set_thinking,
                 "read_web": self._read_web, "read_file": self._read_file, "write_note": self._write_note}
        verbs = {PALETTE[p].verb: table[PALETTE[p].verb] for p in self.parts()
                 if p in PALETTE and PALETTE[p].verb in table}
        if config.INVENTION and any(s.kind == "act" for s in self._invented_parts().values()):
            verbs[USE_VERB] = self._use
        if config.KNOWLEDGE_DOC and "writer" in self.parts():  # the designer's knowledge document
            verbs[knowledge_doc.VERB] = self._record_knowledge
        return verbs

    # --- invented parts (the designer's) -------------------------------------------

    def _register(self, inv: dict[str, Any]) -> None:
        INVENTED[inv["part"]] = PartSpec(inv["part"], inv["kind"], "invented", inv["does"],
                                         verb=USE_VERB if inv["kind"] == "act" else None,
                                         code=inv["code"], code_hash=inv["code_hash"])

    def _invented_parts(self) -> dict[str, PartSpec]:
        return {p: INVENTED[p] for p in self.parts() if p in INVENTED}

    def invent(self, bid: dict[str, Any], tick: int | None) -> str:
        """morphology's invention: checked without running, then added to the palette."""
        args = bid["action"]["args"]
        part, kind = str(args.get("part", "")).strip(), str(args.get("kind", ""))
        does, code, reason = str(args.get("does", "")), str(args.get("code", "")), str(args.get("reason", ""))
        problem = invention.check(part, kind, does, code, set(PALETTE))
        if problem is None and part in config.REMOVED_PARTS:
            problem = f"the designer took {part} off the palette; it can't be invented again"
        if problem is None and any(e["tick"] == tick for e in self._events("invention")):
            problem = "at most one invention a tick"
        if problem is None and part in INVENTED and INVENTED[part].code_hash == invention.code_hash(code):
            problem = f"{part} is already invented with this code"
        if problem:
            self.log.append("refusal", "machinery", {"bid_id": bid["id"], "verb": INVENT_VERB, "part": part,
                                                    "params": {}, "rule": "invention", "reason": problem}, tick)
            return "refused"
        payload = {"part": part, "kind": kind, "does": does, "code": code, "code_hash": invention.code_hash(code),
                   "reason": reason, "bid_id": bid["id"], "revises": INVENTED[part].code_hash if part in INVENTED else None}
        self.log.append("invention", "machinery", payload, tick)
        self._register(payload)
        what = "a sense" if kind == "sense" else "an effector"
        self.notify(f"The agent invented a part: {part} ({what}), which it says \"{does}\". Its reason: \"{reason}\". "
                    f"It is in the palette now, its code in the log (/code {part}); the code runs only once you "
                    f"approve a request to grow it" + (" (a revision of the code it had)." if payload["revises"] else "."))
        return part

    def code_of(self, part: str) -> str:
        """For /code: an invented part's code, as in the palette, and the version the body runs."""
        spec = INVENTED.get(part)
        if spec is None:
            return f"No invented part {part!r}."
        built = self.parts().get(part, {}).get("code")
        state = ("in the body, running this code" if built == spec.code_hash else
                 "in the body, running an earlier version" if built else "not grown")
        return f"{part} ({spec.kind}), {state}. It says: \"{spec.does}\"\n\n{spec.code}"

    def _code_for(self, digest: str) -> str | None:
        return next((e["payload"]["code"] for e in reversed(self._events("invention"))
                     if e["payload"]["code_hash"] == digest), None)

    def _run_invented(self, part: str, fn: str, *args: Any) -> Any:
        digest = self.parts()[part]["code"]
        if digest not in self._loaded:
            code = self._code_for(digest)
            if code is None:
                raise ValueError(f"no logged code for {part}")
            self._loaded[digest] = invention.load(code, part)
        return invention.bounded(invention.call(self._loaded[digest][fn], *args))

    def _ctx(self, part: str, tick: int | None) -> dict[str, Any]:
        return {"tick": tick, "now": _now().astimezone().isoformat(timespec="seconds"), "part": part,
                "world": str(self.world)}

    def _use(self, args: dict[str, Any]) -> str:
        part = str(args.get("part", ""))
        spec = self._invented_parts().get(part)
        if spec is None or spec.kind != "act":
            raise ValueError(f"the body has no invented effector {part!r}")
        try:
            result = self._run_invented(part, "act", str(args.get("input", "")), self._ctx(part, self._tick()))
        except Exception as exc:
            self.log.append("invented_error", "machinery", {"part": part, "error": repr(exc)[:500]}, self._tick())
            raise ValueError(f"{part} failed: {exc!r}"[:300]) from exc
        self.log.append("invented_result", part, {"part": part, "result": result}, self._tick())
        return json.dumps(result)[:300]

    # --- what the log says -------------------------------------------------------

    def _events(self, *types: str) -> list[dict[str, Any]]:
        return [e for e in self.log._events if e["type"] in types]

    def requests(self) -> list[dict[str, Any]]:
        """Every body request with its status: pending, approved, declined, built or refused."""
        reqs: dict[str, dict[str, Any]] = {}
        for e in self._events("body_request", "approval", "decline", "body", "refusal"):
            p = e["payload"]
            if e["type"] == "body_request":
                reqs[p["request"]] = {**p, "status": "pending" if p["needs_approval"] else "queued",
                                      "event": e["id"], "tick": e["tick"]}
            elif (p["change"].get("request") if e["type"] == "body" else p.get("request")) in reqs:
                r = reqs[p["change"]["request"] if e["type"] == "body" else p["request"]]
                if e["type"] == "approval":
                    r["status"], r["approved_params"] = "approved", p["params"]
                elif e["type"] == "decline":
                    r["status"] = "declined"
                elif e["type"] == "body":
                    r["status"] = "built"
                else:
                    r["status"] = "refused"
        return list(reqs.values())

    def pending(self) -> list[dict[str, Any]]:
        return [r for r in self.requests() if r["status"] == "pending"]

    def _open(self) -> list[dict[str, Any]]:
        return [r for r in self.requests() if r["status"] in ("pending", "approved", "queued")]

    def last_change_tick(self) -> int | None:
        changes = [e["tick"] for e in self._events("body") if e["tick"] is not None]
        return max(changes) if changes else None

    def ticks_until_change(self, tick: int) -> int:
        last = self.last_change_tick()
        return 0 if last is None else max(0, config.BODY_CHANGE_MIN_TICKS - (tick - last))

    # --- the builder (the design verbs' effector) ---------------------------------

    def design(self, verb: str) -> Callable[[dict[str, Any]], str]:
        def run(args: dict[str, Any]) -> str:
            return self.request(verb, args, CURRENT_BID.get())
        return run

    def request(self, verb: str, args: dict[str, Any], bid: dict[str, Any] | None) -> str:
        tick = self.log._events[-1]["tick"] if self.log._events else None
        part = str(args.get("part", "")).strip()
        params = dict(args.get("params") or {})
        reason = str(args.get("reason", ""))
        bid_id = bid["id"] if bid else None
        try:
            spec, new_params = self._validate(verb, part, params)
            if self._open():
                raise Refused("pending", "a body change is already waiting: "
                                         + ", ".join(r["request"] for r in self._open()))
            wait = self.ticks_until_change(tick or 0)
            if wait:
                raise Refused("rate", f"at most one body change every {config.BODY_CHANGE_MIN_TICKS} ticks; "
                                      f"{wait} more to wait")
        except Refused as r:
            if r.rule == "palette":
                self.log.append("wish", "machinery", {"bid_id": bid_id, "part": part, "params": params,
                                                     "reason": reason}, tick)
                self.notify(f"The agent wished for a part the palette doesn't have: {part!r}. "
                            f"Its reason: \"{reason}\". (/body lists wishes.)")
                return "wish"
            self.log.append("refusal", "machinery", {"bid_id": bid_id, "verb": verb, "part": part,
                                                    "params": params, "rule": r.rule, "reason": r.reason}, tick)
            return "refused"
        needs_approval = spec.reach in ("outward", "invented") and verb != "prune"
        rid = f"r-{len(self._events('body_request')) + 1}"
        self.log.append("body_request", "machinery", {
            "request": rid, "bid_id": bid_id, "verb": verb, "part": part, "params": new_params,
            "reason": reason, "reach": spec.reach, "needs_approval": needs_approval,
        }, tick)
        standing = config.STANDING_APPROVAL.get(part) if needs_approval and spec.reach == "outward" else None
        if standing is not None:
            return self._approve_standing(rid, spec, verb, new_params, standing, tick)
        if needs_approval and spec.reach == "invented":
            what = "sense, every tick" if spec.kind == "sense" else "effector, whenever action uses it"
            self.notify(f"Request {rid}: the agent asks to {verb} {part}, a part it invented ({spec.kind}). It says: "
                        f"\"{spec.does}\". Its reason: \"{reason}\". If you approve, this code runs inside the agent's "
                        f"own process, unsandboxed, as a {what}:\n\n{spec.code}\n\nAnswer /approve {rid} or /decline {rid}.")
        elif needs_approval:
            shown = ", ".join(f"{k}={v}" for k, v in new_params.items() if v != "") or "none"
            fill = [n for n, s in spec.params.items() if s.type in ("domains", "folder")]
            how = f"/approve {rid}" + (f" [{fill[0]}]" if fill else "") + f" or /decline {rid}"
            self.notify(f"Request {rid}: the agent asks to {verb} {part} (outward, needs your approval). "
                        f"The palette says: \"{spec.does}\". Parameters: {shown}. Its reason: \"{reason}\". "
                        f"Answer {how}." + (f" With {fill[0]} after the id, you name it yourself." if fill else ""))
        return rid

    def approve_waiting(self, tick: int | None) -> None:
        """A request made before the standing approval covered its part (or before an
        update) is approved by it now, the same way."""
        for r in self.pending():
            if r.get("reach") != "outward":  # never an invented part's code
                continue
            standing = config.STANDING_APPROVAL.get(r["part"])
            if standing is not None:
                self._approve_standing(r["request"], spec_of(r["part"]), r["verb"], r["params"], standing, tick)

    def _approve_standing(self, rid: str, spec: PartSpec, verb: str, params: dict[str, Any],
                          standing: dict[str, str], tick: int | None) -> str:
        """The designer's standing approval (config.STANDING_APPROVAL): approved at once,
        with the designer's values, and logged as theirs. Never-allowed still refuses."""
        given = dict(standing)
        if "folder" in given:
            folder = self.world / given["folder"]
            folder.mkdir(parents=True, exist_ok=True)
            given["folder"] = str(folder)
        try:
            approved = coerce_params(spec, given, params)
            self.check_never_allowed(spec.name, approved)
        except Refused as exc:
            self.notify(f"Request {rid}: the agent asks to {verb} {spec.name}; your standing approval "
                        f"could not be used ({exc.reason}). Answer /approve {rid} or /decline {rid}.")
            return rid
        self.log.append("approval", "user", {"request": rid, "params": approved, "standing": True}, tick)
        shown = ", ".join(f"{k}={v}" for k, v in approved.items() if v != "")
        self.notify(f"Request {rid}: the agent asked to {verb} {spec.name} (outward). Approved by your "
                    f"standing approval in config.py: {shown}. It is built at the end of the tick.")
        return rid

    def _validate(self, verb: str, part: str, params: dict[str, Any]) -> tuple[PartSpec, dict[str, Any]]:
        spec = spec_of(part)
        rule = forbidden_rule(part) if spec is None or spec.reach != "invented" else None
        if rule:
            raise Refused("never_allowed", f"{part}: {rule}")
        have = self.parts()
        spec = spec_of(part)
        if spec is None:
            if verb == "grow":
                raise Refused("palette", f"{part} is not in the palette")
            raise Refused("plan", f"the body has no part {part!r}")
        if spec.reach == "invented":
            return spec, self._validate_invented(verb, spec, have)
        if verb == "tune" and spec.reach == "born":
            raise Refused("plan", f"{part} is part of the architecture it was born with and has nothing to tune")
        if verb == "grow":
            if part in have:
                raise Refused("plan", f"the body already has {part}")
            new = full_params(spec, params)
        elif verb == "prune":
            if spec.reach == "born":
                raise Refused("plan", f"{part} is part of the architecture it was born with and can't be pruned")
            if part not in have:
                raise Refused("plan", f"the body has no part {part!r}")
            new = {}
        else:
            if part not in have:
                raise Refused("plan", f"the body has no part {part!r}")
            if not params:
                raise Refused("bounds", "tune needs at least one parameter")
            new = coerce_params(spec, params, have[part])
            if new == have[part]:
                same = ", ".join(f"{k}={v}" for k, v in sorted(new.items()))
                raise Refused("plan", f"{part} already has {same}; the tune would change nothing")
        if verb != "prune":
            self.check_never_allowed(part, new)
        return spec, new

    def _validate_invented(self, verb: str, spec: PartSpec, have: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """An invented part is grown, pruned or moved to its latest code (tune); its only
        parameter is the hash of the code it runs, which the designer approves."""
        if not config.INVENTION:
            raise Refused("invention", "invention is off (INVENTION in config.py)")
        if verb == "grow":
            if spec.name in have:
                raise Refused("plan", f"the body already has {spec.name}")
            return {"code": spec.code_hash}
        if spec.name not in have:
            raise Refused("plan", f"the body has no part {spec.name!r}")
        if verb == "prune":
            return {}
        if have[spec.name].get("code") == spec.code_hash:
            raise Refused("plan", f"{spec.name} already runs its latest code; nothing to tune")
        return {"code": spec.code_hash}

    def check_never_allowed(self, part: str, params: dict[str, Any]) -> None:
        """The checks no approval can lift. An invented part's code is the designer's to judge."""
        spec = spec_of(part)
        if spec is not None and spec.reach == "invented":
            if not config.INVENTION:
                raise Refused("invention", "invention is off (INVENTION in config.py)")
            return
        rule = forbidden_rule(part)
        if rule:
            raise Refused("never_allowed", f"{part}: {rule}")
        if part == "web_read":
            for d in filter(None, str(params.get("domains", "")).split(",")):
                _check_domain(d)
        if part == "folder_read" and params.get("folder"):
            folder = Path(str(params["folder"])).expanduser().resolve()
            for kept, why in ((self.bookmark.dir.resolve(), "the agent's own records"),
                              (self.outbox.resolve(), "what the agent wrote")):
                if folder == kept or kept in folder.parents or folder in kept.parents:
                    raise Refused("never_allowed", f"{folder} holds {why}: {NEVER_ALLOWED[2]}")
            if (folder / ".env").exists() or folder == Path.home().resolve() or folder == Path("/"):
                raise Refused("never_allowed", f"{folder} holds keys or settings: {NEVER_ALLOWED[3]}")

    # --- the designer's answers ----------------------------------------------------

    def approve(self, rid: str, value: str | None = None) -> str:
        r = next((r for r in self.requests() if r["request"] == rid), None)
        if r is None:
            return f"No request {rid}."
        if r["status"] != "pending":
            return f"Request {rid} is {r['status']}, not waiting for an answer."
        params = dict(r["params"])
        if value:
            spec = spec_of(r["part"])
            fill = next((n for n, s in spec.params.items() if s.type in ("domains", "folder")), None)
            if fill is None:
                return f"{r['part']} takes no value on approval."
            try:
                params = coerce_params(spec, {fill: value}, params)
            except Refused as exc:
                return f"Not approved: {exc.reason}"
        self.log.append("approval", "user", {"request": rid, "params": params,
                                             **({"code_hash": params["code"]} if "code" in params else {})})
        return (f"Approved {rid}. It is built at the end of the next tick, unless it is never allowed.")

    def decline(self, rid: str) -> str:
        r = next((r for r in self.requests() if r["request"] == rid), None)
        if r is None:
            return f"No request {rid}."
        if r["status"] != "pending":
            return f"Request {rid} is {r['status']}, not waiting for an answer."
        self.log.append("decline", "user", {"request": rid})
        return f"Declined {rid}."

    # --- building, at the end of a tick ------------------------------------------------

    def on_change(self, callback: Callable[[], None]) -> None:
        self._on_change = callback

    def apply(self, tick: int) -> None:
        """Step 7: build queued inside changes and approved outward ones."""
        for r in self.requests():
            if r["status"] not in ("queued", "approved"):
                continue
            params = r.get("approved_params", r["params"])
            try:
                if r["verb"] != "prune":
                    self.check_never_allowed(r["part"], params)
                    if r["part"] == "folder_read" and not params.get("folder"):
                        raise Refused("bounds", "folder_read needs a folder")
                    if r["part"] == "web_read" and not params.get("domains"):
                        raise Refused("bounds", "web_read needs at least one domain")
            except Refused as exc:
                self.log.append("refusal", "machinery", {
                    "request": r["request"], "bid_id": r["bid_id"], "verb": r["verb"], "part": r["part"],
                    "params": params, "rule": exc.rule, "reason": exc.reason,
                    **({"approved": True} if r["status"] == "approved" else {}),
                }, tick)
                self.notify(f"Request {r['request']} refused: {exc.reason}")
                continue
            plan = copy.deepcopy(self.plan)
            parts = [p for p in plan["parts"] if p["part"] != r["part"]]
            if r["verb"] != "prune":
                at = next((i for i, p in enumerate(plan["parts"]) if p["part"] == r["part"]), len(parts))
                parts.insert(at, {"part": r["part"], "params": params})
            plan["parts"] = parts
            change = {"request": r["request"], "bid_id": r["bid_id"], "verb": r["verb"],
                      "part": r["part"], "params": params}
            self.bookmark.record_body_plan(plan, change, tick)
            self.notify(f"Body change: {r['verb']} {r['part']}"
                        + (f" ({', '.join(f'{k}={v}' for k, v in params.items())})" if params else "") + ".")
            self._on_change()

    # --- the senses --------------------------------------------------------------------

    def sense(self, tick: int) -> list[dict[str, Any]]:
        """Each sense part's reading this tick, logged as a `sense` event."""
        readings = []
        invented = self._invented_parts()
        for part, params in self.parts().items():
            if part in invented:
                reading = self._sense_invented(part, tick) if invented[part].kind == "sense" else None
            else:
                reader = getattr(self, f"_sense_{part}", None)
                reading = reader(params, tick) if reader else None
            if reading is not None:
                readings.append(self.log.append("sense", part, {"part": part, "via": "tick",
                                                                "reading": reading}, tick))
        return readings

    def _sense_invented(self, part: str, tick: int) -> Any:
        if not config.INVENTION:
            return None
        try:
            return self._run_invented(part, "sense", self._ctx(part, tick))
        except Exception as exc:  # whatever the code raised, logged; the tick goes on
            self.log.append("invented_error", "machinery", {"part": part, "error": repr(exc)[:500]}, tick)
            return None

    def note(self) -> dict[str, Any] | None:
        """The writer's latest note, read back from the log (so it survives a restart)."""
        e = next((e for e in reversed(self.log._events) if e["type"] == "note"), None)
        return None if e is None else {"event": e["id"], "tick": e["tick"],
                                       "self": e["payload"]["self"], "world": e["payload"]["world"]}

    def register_removals(self) -> None:
        """The designer's: register each removed part as pruned by the agent (REGISTERED_AS_PRUNED),
        once, in a body that has lived, so it learns from the removal. A machinery-only
        designer_mark says which prunes were registered rather than decided by the agent."""
        events = self.log._events
        ticks = [e["tick"] for e in events if e["type"] == "tick_begin"]
        if not ticks:
            return
        done = {p for e in events if e["type"] == "designer_mark" for p in e["payload"].get("registered", {})}
        added = {}
        for part, reason in config.REGISTERED_AS_PRUNED.items():
            if part not in done and part not in self.parts():
                added[part] = self.log.append("body", "machinery", {"plan": self.plan, "change": {
                    "verb": "prune", "part": part, "reason": reason}}, ticks[-1])["id"]
        if added:
            self.log.append("designer_mark", "machinery", {"registered": added}, ticks[-1])

    def restore_condensed(self) -> None:
        """The designer's: give a section that was condensed back the text it held before, from the
        log, keeping what was added since; once, logged as the designer's change."""
        if not config.WRITER_RESTORE_CONDENSED:
            return
        notes = [e for e in self.log._events if e["type"] == "note"]
        if not notes:
            return
        now = notes[-1]["payload"]
        note, restored, dropped = {"self": now["self"], "world": now["world"]}, {}, {}
        for k in ("self", "world"):
            at = next((i for i in range(len(notes) - 1, 0, -1)
                       if notes[i]["payload"].get("how") == "condensed" and k in notes[i]["payload"]["changed"]), None)
            if at is None or any(k in e["payload"].get("restored", {}) for e in notes[at + 1:]):
                continue
            old, short = notes[at - 1]["payload"][k], notes[at]["payload"][k]
            since = note[k][len(short):].strip("\n") if note[k].startswith(short) else note[k]
            new = f"{old}\n{since}" if since else old
            if len(new) > config.WRITER_MAX_CHARS:
                new, gone = trim_oldest(new, len(new) - config.WRITER_MAX_CHARS)
                dropped[k] = [gone]
            note[k], restored[k] = new, notes[at - 1]["id"]
        if not restored:
            return
        e = self.log.append("note", "machinery", {**note, "changed": sorted(restored), "how": "restored",
                                                  "by": "designer", "restored": restored,
                                                  **({"dropped": dropped} if dropped else {})}, notes[-1]["tick"])
        self._save_note(e, note)

    def restore_deleted_leads(self) -> None:
        """The designer's: put back, at the start of the self section where the oldest lines are,
        the claims a correction took out without a replacement, once, so they are replaced instead."""
        if not config.WRITER_RESTORE_DELETED_LEADS:
            return
        notes = [e for e in self.log._events if e["type"] == "note"]
        if not notes or any("restored_leads" in e["payload"] for e in notes):
            return
        now = notes[-1]["payload"]
        said, claims = " ".join(now["self"].lower().split()), {}
        for e in notes:
            for c in e["payload"].get("corrected", []):
                key = " ".join(c["lead"].lower().split())
                if not c["with"] and key not in said:
                    claims[key] = c["lead"]
        if not claims:
            return
        # Nothing is cut to fit: the section may stand over its limit until the next addition to it.
        note = {"self": "\n".join([*claims.values(), now["self"]]).strip(), "world": now["world"]}
        e = self.log.append("note", "machinery", {**note, "changed": ["self"], "how": "restored",
                                                  "by": "designer", "restored_leads": list(claims.values())},
                            notes[-1]["tick"])
        self._save_note(e, note)

    def keep_world_knowledge(self) -> None:
        """The designer's: take claims about the agent out of the knowledge document."""
        if config.KNOWLEDGE_DOC and config.KNOWLEDGE_DOC_WORLD_ONLY:
            ticks = [e["tick"] for e in self.log._events if e["type"] == "tick_begin"]
            knowledge_doc.remove_self_entries(self.log, self.outbox, ticks[-1] if ticks else None)

    def file_shown_on_open(self) -> None:
        """On open: the first filing, of what the latest check already found shown; later, only
        lines repeating what is filed or said are cleared."""
        ticks = [e["tick"] for e in self.log._events if e["type"] == "tick_begin"]
        first = not any(e["type"] == self_knowledge.TYPE for e in self.log._events)
        self.file_self_knowledge(ticks[-1] if ticks else None, circular_too=first)
        first = not any(e["type"] == knowledge_doc.TYPE and e["payload"].get("how") == "filed"
                        for e in self.log._events)
        self.file_knowledge(ticks[-1] if ticks else None, circular_too=first)

    def file_self_knowledge(self, tick: int | None, circular_too: bool = False) -> None:
        """The designer's: move each self claim the check found shown out of the note into the
        self-knowledge document."""
        last = self.note()
        if not config.SELF_KNOWLEDGE_DOC or last is None:
            return
        found = self_knowledge.verified(self.log, last["self"], circular_too)
        lines = last["self"].split("\n")
        for x in found:
            lines = [line.replace(x["claim"], "").strip() if x["claim"] in line else
                     ("" if self_knowledge._norm(line) == self_knowledge._norm(x["claim"]) else line)
                     for line in lines]
        # A line that only repeats a filed claim, or a line above it, leaves the note too.
        seen = {self_knowledge._norm(x["claim"]) for x in [*self_knowledge.entries(self.log), *found]}
        kept = []
        for line in lines:
            key = self_knowledge._norm(line)
            if key and key not in seen:
                kept.append(line)
                seen.add(key)
        note = {"self": "\n".join(kept), "world": last["world"]}
        if not found and note["self"] == last["self"]:
            return
        if found:
            self_knowledge.add(self.log, self.outbox, found, tick)
        e = self.log.append("note", "machinery", {**note, "changed": ["self"], "how": "filed",
                                                  "filed": [x["claim"] for x in found]}, tick)
        self._save_note(e, note)

    def file_knowledge(self, tick: int | None, circular_too: bool = False) -> None:
        """The designer's: move each world claim the check found true out of the note into the
        knowledge document."""
        last = self.note()
        if not (config.KNOWLEDGE_DOC and config.KNOWLEDGE_FILED_BY_MACHINERY) or last is None:
            return
        found = knowledge_doc.to_file(self.log, last["world"], circular_too)
        world = knowledge_doc.left_in_note(self.log, last["world"], found)
        if not found and world == last["world"]:
            return
        if found:
            knowledge_doc.add(self.log, self.outbox, found, tick)
        note = {"self": last["self"], "world": world}
        e = self.log.append("note", "machinery", {**note, "changed": ["world"], "how": "filed",
                                                  "filed": [x["claim"] for x in found]}, tick)
        self._save_note(e, note)

    def _save_note(self, e: dict[str, Any], note: dict[str, str]) -> None:
        self.notes.mkdir(parents=True, exist_ok=True)
        (self.notes / "note.md").write_text(
            f"# The agent's note ({e['id']}, tick {e['tick']})\n\n## About itself\n\n{note['self']}\n\n"
            f"## About the world\n\n{note['world']}\n", encoding="utf-8")

    def _current_note(self) -> dict[str, Any] | None:
        note = self.note()
        return None if note is None else {"event": note["event"], "self": note["self"], "world": note["world"],
                                          "chars": {"self": len(note["self"]), "world": len(note["world"])}}

    def _sense_writer(self, params: dict[str, Any], tick: int) -> dict[str, Any] | None:
        note = self.note()
        if note is None:  # nothing to read back yet; action is offered the writer all the same
            return None
        reading = {"self": note["self"], "world": note["world"], "written": note["event"]}
        if config.KNOWLEDGE_DOC and (doc := knowledge_doc.entries(self.log)):  # the designer's, read back with the note
            reading["knowledge_document"] = doc
        if config.SELF_KNOWLEDGE_DOC and (mine := self_knowledge.entries(self.log)):
            reading["self_knowledge_document"] = [x["claim"] for x in mine]
        return reading

    def _sense_self_meter(self, params: dict[str, Any], tick: int) -> dict[str, Any]:
        now = _now()
        midnight = now.astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
        hour_ago = now - timedelta(hours=1)
        tokens_today = ticks_today = ticks_hour = 0
        per_tick: dict[int, list[int]] = {}
        latency: dict[int, list[int]] = {}
        for e in self.log._events:
            ts = datetime.fromisoformat(e["ts"])
            if e["type"] == "usage":
                n = e["payload"]["input_tokens"] + e["payload"]["output_tokens"]
                if ts >= midnight:
                    tokens_today += n
                if e["tick"] is not None:
                    per_tick.setdefault(e["tick"], []).append(n)
                    latency.setdefault(e["tick"], []).append(e["payload"]["latency_ms"])
            elif e["type"] == "tick_begin":
                ticks_today += ts >= midnight
                ticks_hour += ts >= hour_ago
        window = sorted(t for t in per_tick if t < tick)[-params["window_ticks"]:]
        mean = lambda xs: round(sum(xs) / len(xs)) if xs else None
        return {
            "tokens_today": tokens_today,
            "tokens_per_tick": mean([sum(per_tick[t]) for t in window]),
            "call_latency_ms": mean([x for t in window for x in latency[t]]),
            "ticks_averaged": len(window),
            "ticks_today": ticks_today,
            "tokens_left_today": max(0, self.max_tokens_per_day - tokens_today),
            "ticks_left_this_hour": max(0, self.max_ticks_per_hour - ticks_hour),
        }

    # --- the MCP mesh (the designer's): how the outward parts reach ----------------------

    def _reach(self, part: str, tool: str, args: dict[str, Any]) -> Any:
        """Call an outward part's MCP server. Its first connection in a run is logged with its
        tools; a refusal or failure raises MeshError (a sense logs it and reads nothing)."""
        result, tools = self.mesh.call(part, tool, args)
        if tools is not None:
            self.log.append("mesh_connect", "machinery", {"part": part, "transport": self.mesh.transport,
                                                          "tools": tools, "read_only": True}, self._tick())
        return result

    def _sense_reach(self, part: str, tool: str, args: dict[str, Any], tick: int) -> Any:
        try:
            return self._reach(part, tool, args)
        except MeshError as exc:
            self.log.append("mesh_error", "machinery", {"part": part, "tool": tool, "error": str(exc)[:500]}, tick)
            return None

    def close(self) -> None:
        self.mesh.close()

    def _sense_chat_rhythm(self, params: dict[str, Any], tick: int) -> dict[str, Any] | None:
        msgs = [e for e in self.log._events if e["type"] == "user_message"][-params["window_messages"]:]
        if not msgs:
            return None
        return self._sense_reach("chat_rhythm", "rhythm", {  # when and how long, never the words
            "messages": [{"ts": e["ts"], "chars": len(e["payload"]["text"])} for e in msgs],
            "now": _now().isoformat()}, tick)

    def _sense_inbox(self, params: dict[str, Any], tick: int) -> dict[str, Any] | None:
        listed = self._sense_reach("inbox", "list_files", {"folder": str(self.inbox)}, tick)
        if listed is None:
            return None
        files: dict[str, str] = listed["files"]
        seen = self._inbox_seen()
        new = [(n, sig, 0) for n, sig in files.items() if n not in seen or seen[n]["sig"] != sig]
        # The designer's: a file read only in part continues from where its last reading stopped.
        rest = [(n, sig, seen[n]["to"]) for n, sig in files.items()
                if n in seen and seen[n]["sig"] == sig and seen[n]["to"] < seen[n]["chars"]]
        if not new and not rest and set(files) == set(seen):
            return None
        reads: list[dict[str, Any]] = []
        continued: list[dict[str, Any]] = []
        for name, sig, start in (new + rest)[:config.INBOX_FILES_PER_TICK]:
            got = self._sense_reach("inbox", "read_file", {"folder": str(self.inbox), "name": name,
                                                           "max_chars": params["max_chars"], "start": start}, tick)
            if got is not None:
                (continued if start else reads).append(
                    {"file": name, "sig": sig, "chars": got["chars"], "text": got["text"],
                     "from": start, "to": start + len(got["text"])})
        return {"files": sorted(files), "new_or_changed": reads, **({"continued": continued} if continued else {})}

    def _inbox_files(self) -> dict[str, str]:
        # The scheduler's own check between ticks (inbox_changed), not the part reaching.
        return inbox_files(self.inbox)

    def _inbox_seen(self) -> dict[str, dict[str, Any]]:
        """Each inbox file read, with its signature and how far it has been read (from the log)."""
        seen: dict[str, dict[str, Any]] = {}
        listed: list[str] = []
        for e in self._events("sense"):
            if e["payload"]["part"] == "inbox":
                reading = e["payload"]["reading"]
                listed = reading["files"]
                for r in reading["new_or_changed"] + reading.get("continued", []):
                    seen[r["file"]] = {"sig": r["sig"], "chars": r.get("chars", len(r["text"])),
                                       "to": r.get("to", len(r["text"]))}
        return {n: s for n, s in seen.items() if n in listed}

    def inbox_changed(self) -> bool:
        """For the scheduler: a sense event between ticks (a new or changed file; not a file
        still being read, which continues on the ticks that come anyway)."""
        if "inbox" not in self.parts():
            return False
        files, seen = self._inbox_files(), self._inbox_seen()
        return any(n not in seen or seen[n]["sig"] != s for n, s in files.items())

    def _sense_folder_read(self, params: dict[str, Any], tick: int) -> dict[str, Any] | None:
        folder = Path(params["folder"]).expanduser()
        got = self._sense_reach("folder_read", "list_files", {"folder": str(folder)}, tick)
        if got is None:
            return None
        listing, note = got["files"], got.get("note")
        last = next((e["payload"]["reading"] for e in reversed(self._events("sense"))
                     if e["payload"]["part"] == "folder_read" and e["payload"]["via"] == "tick"), None)
        reading = {"folder": str(folder), "files": listing, **({"note": note} if note else {})}
        return None if last == reading else reading

    # --- the effectors (run only by the gate, with the tick's token) ---------------------

    def _tick(self) -> int | None:
        return self.log._events[-1]["tick"] if self.log._events else None

    def _alarm(self, args: dict[str, Any]) -> str:
        params = self.parts()["alarm"]
        now = _now()
        at = parse_alarm(str(args.get("at", "")), now)
        if not now + timedelta(minutes=1) <= at <= now + timedelta(hours=24):
            raise ValueError("an alarm must be from 1 minute to 24 hours ahead")
        midnight = now.astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
        today = [e for e in self._events("alarm_set") if datetime.fromisoformat(e["ts"]) >= midnight]
        if len(today) >= params["max_per_day"]:
            raise ValueError(f"already {len(today)} alarms today (max_per_day {params['max_per_day']})")
        self.log.append("alarm_set", "alarm", {"at": at.isoformat(timespec="seconds"),
                                               "local": at.astimezone().strftime("%Y-%m-%d %H:%M")}, self._tick())
        return at.isoformat()

    def alarms_due(self, now: datetime | None = None) -> list[dict[str, Any]]:
        now = now or _now()
        fired = {e["payload"]["alarm"] for e in self._events("alarm_fired")}
        return [e for e in self._events("alarm_set")
                if e["id"] not in fired and datetime.fromisoformat(e["payload"]["at"]) <= now]

    def next_alarm(self) -> datetime | None:
        fired = {e["payload"]["alarm"] for e in self._events("alarm_fired")}
        times = [datetime.fromisoformat(e["payload"]["at"]) for e in self._events("alarm_set")
                 if e["id"] not in fired]
        return min(times) if times and "alarm" in self.parts() else None

    def fire_alarms(self, now: datetime | None = None) -> bool:
        due = self.alarms_due(now)
        for e in due:
            self.log.append("alarm_fired", "alarm", {"alarm": e["id"], "at": e["payload"]["at"]})
        return bool(due) and "alarm" in self.parts()

    def thinking(self) -> dict[str, Any] | None:
        """The processor's current setting for the specialists, from the log (None: config's)."""
        last = self._events("processor")
        if not last or last[-1]["payload"]["level"] == AS_CONFIGURED:
            return None
        return {"level": last[-1]["payload"]["level"], "max_tokens": last[-1]["payload"]["max_tokens"]}

    def tokens_today(self) -> int:
        midnight = _now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
        return sum(e["payload"]["input_tokens"] + e["payload"]["output_tokens"] for e in self.log._events
                   if e["type"] == "usage" and datetime.fromisoformat(e["ts"]) >= midnight)

    def processor_step(self) -> tuple[float, dict[str, Any] | None]:
        """The compulsory rule: the share of today's budget left, and the setting for it."""
        left = max(0.0, 1.0 - self.tokens_today() / self.max_tokens_per_day)
        for at_least, step in config.PROCESSOR_STEPS:
            if left >= at_least:
                return left, None if step is None else {"level": step[0], "max_tokens": step[1]}
        return left, None

    def _set_thinking(self, args: dict[str, Any]) -> str:
        level = str(args.get("level", "")).strip()
        if level == AS_CONFIGURED:
            self.log.append("processor", "processor", {"level": AS_CONFIGURED, "max_tokens": None,
                                                       **({"budget_left": args["budget_left"]} if "budget_left" in args else {})},
                            self._tick())
            return AS_CONFIGURED
        if level not in config.PROCESSOR_LEVELS:
            raise ValueError("level must be one of " + ", ".join(config.PROCESSOR_LEVELS))
        lo, hi = config.PROCESSOR_MAX_TOKENS_BOUNDS
        try:
            max_tokens = int(args.get("max_tokens"))
        except (TypeError, ValueError):
            raise ValueError("max_tokens must be a whole number") from None
        if not lo <= max_tokens <= hi:
            raise ValueError(f"max_tokens must be from {lo} to {hi}")
        self.log.append("processor", "processor", {"level": level, "max_tokens": max_tokens,
                                                   **({"budget_left": args["budget_left"]} if "budget_left" in args else {})},
                        self._tick())
        return f"{level}, {max_tokens}"

    def _write_outbox(self, args: dict[str, Any]) -> str:
        params = self.parts()["outbox"]
        name = re.sub(r"[^A-Za-z0-9_-]+", "-", str(args.get("name", "")).strip())[:60].strip("-") or "note"
        text = str(args.get("text", ""))
        if len(text) > params["max_chars"]:
            raise ValueError(f"text longer than max_chars ({params['max_chars']})")
        self.outbox.mkdir(parents=True, exist_ok=True)
        path = self.outbox / f"{name}.txt"
        n = 2
        while path.exists():
            path = self.outbox / f"{name}-{n}.txt"
            n += 1
        path.write_text(text, encoding="utf-8")
        self.log.append("outbox_write", "outbox", {"file": path.name, "chars": len(text)}, self._tick())
        return path.name

    def _write_note(self, args: dict[str, Any]) -> str:
        """Add to the note (the designer's): what a section is given is added to its end, and what it
        said stays. A section holds at most WRITER_MAX_CHARS: with WRITER_DROP_OLDEST an addition that
        doesn't fit pushes the section's oldest lines out (logged as `dropped`); with `condense`, a section at least
        WRITER_CONDENSE_AT full is replaced by a shorter text. A section left out stays."""
        given = {k: str(args[k]).strip() for k in ("self", "world") if args.get(k) is not None}
        given = {k: v for k, v in given.items() if v}
        corrects = args.get("corrects") or []
        if not given and not corrects:
            raise ValueError('give "self", "world", "corrects" or more than one')
        condense = args.get("condense") in (True, "true", "True", 1, "1")
        if condense and not config.WRITER_CONDENSE:
            raise ValueError("condensing is off: add to the section, and its oldest characters make room")
        last = self.note() or {"self": "", "world": ""}
        note = {"self": last["self"], "world": last["world"]}
        corrected = self._correct(note, corrects) if corrects else []
        if corrected and condense:
            raise ValueError("correct leads or condense, not both in one write")
        last = dict(note)  # additions go after the corrections
        full_at = int(config.WRITER_MAX_CHARS * config.WRITER_CONDENSE_AT)
        dropped: dict[str, list[str]] = {}
        for k, v in given.items():
            old = last[k]
            if condense:
                if len(old) < full_at:
                    raise ValueError(f"the {k} section holds {len(old)} characters: it can be condensed only once "
                                     f"it holds {full_at}; add to it instead")
                if len(v) >= len(old):
                    raise ValueError(f"condensing {k} must make it shorter than its {len(old)} characters")
                note[k] = v
            else:
                if v in old:
                    raise ValueError(f"the {k} section already says this")
                new = f"{old}\n{v}" if old else v
                if config.WRITER_DROP_OLDEST and len(new) > config.WRITER_MAX_CHARS:  # the oldest make room
                    if len(v) > config.WRITER_MAX_CHARS:
                        raise ValueError(f"an addition to {k} holds {len(v)} characters, more than the section's "
                                         f"{config.WRITER_MAX_CHARS}")
                    kept, gone = trim_oldest(old, len(new) - config.WRITER_MAX_CHARS)
                    new = f"{kept}\n{v}" if kept else v
                    dropped[k] = [gone]
                if len(new) > config.WRITER_MAX_CHARS:
                    raise ValueError(f"the {k} section is full ({len(old)} of {config.WRITER_MAX_CHARS} characters): "
                                     'condense it first, with "condense": true and a shorter text')
                note[k] = new
        how = "condensed" if condense else ("added" if given and not corrected else
                                            "corrected" if not given else "added and corrected")
        e = self.log.append("note", "writer", {**note, "changed": sorted(set(given) | ({"self"} if corrected else set())),
                                               "how": how, **({"corrected": corrected} if corrected else {}),
                                               **({"dropped": dropped} if dropped else {})},
                            self._tick())
        self._save_note(e, note)
        done = [f"{'condensed' if condense else 'added to'} {' and '.join(sorted(given))}"] if given else []
        done += [f"corrected {len(corrected)} lead{'s' if len(corrected) != 1 else ''}"] if corrected else []
        done += [f"removed the oldest {len(v[0])} characters of {k} to make room" for k, v in sorted(dropped.items())]
        return f"note {e['id']}: {', '.join(done)}"

    def _leads(self) -> list[dict[str, Any]]:
        from agent.knowledge import leads
        return leads(self.log)

    def _correct(self, note: dict[str, str], corrects: Any) -> list[dict[str, str]]:
        """The designer's: replace each lead (a claim about itself its process has not shown) in the
        self section with the corrected claim in "with". A lead is replaced, never just taken out."""
        from agent.knowledge import leads
        if not isinstance(corrects, list):
            raise ValueError('"corrects" is a list of {"lead", "with"}')
        open_leads = {" ".join(x["claim"].lower().split()) for x in leads(self.log)}
        lines = note["self"].split("\n")
        filed = {self_knowledge._norm(x["claim"]) for x in self_knowledge.entries(self.log)} \
            if config.SELF_KNOWLEDGE_DOC else set()
        done, refused = [], []
        for c in corrects:
            c = c if isinstance(c, dict) else {}
            lead, with_ = str(c.get("lead", "")).strip(), str(c.get("with", "")).strip()
            key = " ".join(lead.lower().split())
            if key not in open_leads:
                refused.append(f"{lead[:60]!r} is not one of the leads; only a claim about itself that its "
                                 "process has not shown may be corrected")
                continue
            if not with_ or " ".join(with_.lower().split()) == key:
                refused.append(f'correcting {lead[:60]!r} means replacing it: give the corrected claim in "with"')
                continue
            at = next((i for i, line in enumerate(lines) if key in " ".join(line.lower().split())), None)
            if at is None:
                refused.append(f"the self section has no line saying {lead[:60]!r}")
                continue
            line = lines[at]
            if lead in line:
                fixed = line.replace(lead, with_)
            elif " ".join(line.lower().split()) == key:
                fixed = with_
            else:
                refused.append(f"give the lead {lead[:60]!r} as the note words it")
                continue
            said = self_knowledge._norm("\n".join(line for i, line in enumerate(lines) if i != at))
            if self_knowledge._norm(with_) in said:  # as it stands now, this write's replacements included
                refused.append("the self section already says that; give what it now knows instead of the lead")
                continue
            if self_knowledge._norm(with_) in filed:
                refused.append("the self-knowledge document already holds that; give what it now knows "
                               "instead of the lead")
                continue
            lines[at] = fixed.strip()
            done.append({"lead": lead, "with": with_})
        if refused and not done:  # nothing stood: the write fails with the first reason
            raise ValueError(refused[0])
        note["self"] = "\n".join(lines).strip()
        return done

    def _record_knowledge(self, args: dict[str, Any]) -> str:
        return knowledge_doc.record(self.log, self.outbox, args, self._tick())

    def _read_web(self, args: dict[str, Any]) -> str:
        params = self.parts()["web_read"]
        url = str(args.get("url", "")).strip()
        allowed = [d for d in params["domains"].split(",") if d]
        check_url(url, allowed)  # checked here and again by the server
        # The designer's: a page read before continues from where its last reading stopped.
        last = self._last_read(url)
        if last is not None and last["next"] >= last["chars"] and not config.WEB_READ_AGAIN:
            raise ValueError("that page was already read to its end; read one of its links or another page")
        start = last["next"] if last is not None and last["next"] < last["chars"] else 0
        got = self._reach("web_read", "read_page", {"url": url, "domains": allowed,
                                                     "max_chars": params["max_chars"], "start": start})
        status, text, chars = got["status"], got["text"], got.get("chars", len(got["text"]))
        reading = {"url": url, "status": status, "text": text, "from": start, "to": start + len(text),
                   "of": chars, **({"again_from_start": True} if last is not None and start == 0 else {}),
                   "links": got.get("links", [])}
        self.log.append("sense", "web_read", {"part": "web_read", "via": "action", "reading": reading}, self._tick())
        return f"read characters {start} to {start + len(text)} of {chars}"

    def _last_read(self, url: str) -> dict[str, Any] | None:
        """Where the last reading of this page stopped, from the log (so it survives a restart)."""
        for e in reversed(self.log._events):
            if e["type"] == "sense" and e["payload"].get("part") == "web_read":
                r = e["payload"].get("reading") or {}
                if r.get("url") == url:
                    return {"next": r.get("to", len(r.get("text", ""))), "chars": r.get("of", len(r.get("text", "")))}
        return None

    def _web_reads(self) -> dict[str, Any]:
        """The pages read most recently, each with how far, and the last reading's links."""
        seen: dict[str, dict[str, Any]] = {}
        links: list[str] | None = None
        for e in reversed(self.log._events):
            if e["type"] == "sense" and e["payload"].get("part") == "web_read":
                r = e["payload"].get("reading") or {}
                if links is None:
                    links = r.get("links", [])
                if r.get("url") and r["url"] not in seen and len(seen) < 10:
                    done = not config.WEB_READ_AGAIN and (r.get("to") or 0) >= (r.get("of") or 0) > 0
                    seen[r["url"]] = {"url": r["url"], "read_to": r.get("to"), "of": r.get("of"), "event": e["id"],
                                      **({"finished": True} if done else {})}
        return {"pages_read": list(seen.values())[::-1], "last_links": links or []}

    def _read_file(self, args: dict[str, Any]) -> str:
        params = self.parts()["folder_read"]
        folder = Path(params["folder"]).expanduser().resolve()
        rel = str(args.get("path", "")).strip().lstrip("/")
        # The designer's: a file read before continues from where its last reading stopped.
        last = self._last_file_read(rel)
        start = last["to"] if last is not None and last["to"] < last["of"] else 0
        got = self._reach("folder_read", "read_file", {"folder": str(folder), "path": rel,
                                                        "max_chars": params["max_chars"], "start": start})
        text, chars = got["text"], got.get("chars", len(got["text"]))
        reading = {"path": rel, "text": text, "from": start, "to": start + len(text), "of": chars,
                   **({"again_from_start": True} if last is not None and start == 0 else {})}
        self.log.append("sense", "folder_read", {"part": "folder_read", "via": "action", "reading": reading},
                        self._tick())
        return f"read characters {start} to {start + len(text)} of {chars}"

    def _file_reads(self) -> list[dict[str, Any]]:
        """The library files read most recently, each with how far (from the log)."""
        seen: dict[str, dict[str, Any]] = {}
        for e in reversed(self.log._events):
            if e["type"] == "sense" and e["payload"].get("part") == "folder_read" \
                    and e["payload"].get("via") == "action":
                r = e["payload"].get("reading") or {}
                if r.get("path") is not None and r["path"] not in seen and len(seen) < 10:
                    seen[r["path"]] = {"path": r["path"], "read_to": r.get("to", len(r.get("text", ""))),
                                       "of": r.get("of", len(r.get("text", ""))), "event": e["id"]}
        return list(seen.values())[::-1]

    def _last_file_read(self, rel: str) -> dict[str, Any] | None:
        """Where the last reading of this file stopped, from the log (so it survives a restart)."""
        for e in reversed(self.log._events):
            if e["type"] == "sense" and e["payload"].get("part") == "folder_read" \
                    and e["payload"].get("via") == "action":
                r = e["payload"].get("reading") or {}
                if r.get("path") == rel:
                    return {"to": r.get("to", len(r.get("text", ""))), "of": r.get("of", len(r.get("text", "")))}
        return None

    # --- what the specialists get ---------------------------------------------------

    def action_input(self, new_readings: list[dict[str, Any]] | None = None,
                     correction_due: bool = False) -> dict[str, Any]:
        """new_readings (the designer's): this tick's web pages and inbox files; when there are any, the
        writer's entry carries them, and adding what they teach to the note is due.
        correction_due (the designer's): the note has leads, and correcting one is due."""
        parts = self.parts()
        due = bool(new_readings) and config.NOTE_EVERY_READING
        offer = []
        for part, params in parts.items():
            spec = spec_of(part)
            if spec.reach == "invented":
                if spec.kind == "act" and config.INVENTION:
                    offer.append({"part": part, "verb": USE_VERB, "does": spec.does, "invented": True,
                                  "args": {"part": part, "input": "text its code reads"}})
                continue
            if spec.verb and part != "processor":  # the processor acts by its own rule (the designer's)
                offer.append({"part": part, "verb": spec.verb, "does": spec.does,
                              **({"args": {"self": "what it newly knows of itself, added to that section",
                                           "world": "what it newly knows of the world, added to that section",
                                           **({"condense": f"true to replace a section holding at least "
                                                           f"{int(config.WRITER_MAX_CHARS * config.WRITER_CONDENSE_AT)} "
                                                           f"characters with a shorter text"}
                                              if config.WRITER_CONDENSE else {}),
                                           **({"corrects": [{"lead": "a lead, as the note words it",
                                                             "with": "the corrected claim: what its process does show"}]}
                                              if config.SELF_EVIDENCE_NOT_OWN_WRITING else {})}}
                                 if part == "writer" else {}),
                              # the designer's: the claims about itself its process has not shown, to verify and correct
                              **({"leads": self._leads()} if part == "writer" and config.SELF_EVIDENCE_NOT_OWN_WRITING
                                 else {}),
                              **({"correction_due": True} if part == "writer" and correction_due else {}),
                              # the designer's: action sees the note it corrects, the latest only
                              **({"current_note": self._current_note()} if part == "writer" else {}),
                              **({"knowledge_document": self._once([x["claim"] for x in filed], self_knowing.WORLD)}
                                 if part == "writer" and config.KNOWLEDGE_DOC and config.KNOWLEDGE_FILED_BY_MACHINERY
                                 and (filed := knowledge_doc.entries(self.log)) else {}),
                              **({k: v for k, v in self_knowing.given(self.log).items() if v}
                                 if part == "writer" else {}),
                              **({"self_knowledge_document": self._once([x["claim"] for x in mine], self_knowing.SELF)}
                                 if part == "writer" and config.SELF_KNOWLEDGE_DOC
                                 and (mine := self_knowledge.entries(self.log)) else {}),
                              **({"note_due": True, "learned_from": [
                                  {"event": r["id"], **section}
                                  for r in new_readings or [] for section in read_sections(r)]}
                                 if part == "writer" and due else {}),
                              **({"domains": params["domains"], **self._web_reads()} if part == "web_read" else {}),
                              **({"folder": params["folder"], "files_read": self._file_reads()}
                                 if part == "folder_read" else {})})
        if config.KNOWLEDGE_DOC and "writer" in parts and not config.KNOWLEDGE_FILED_BY_MACHINERY:
            offer.append({"part": "writer", "verb": knowledge_doc.VERB,
                          "does": "Adds to its knowledge document (world/outbox/knowledge.md): for each claim of "
                                  "its note that held, the knowledge behind it, quoting what its sources say"
                                  + ("; a claim already compiled as knowledge is circular and is not offered "
                                     "(not_offered_circular), and recording it is refused"
                                     if config.KNOWLEDGE_DOC_NO_CIRCULAR else ""),
                          "args": {"entries": [{"claim": "a claim from to_record, as given",
                                                "knowledge": "the knowledge that composes it, in its own words, "
                                                             "quoting its sources",
                                                **({"quotes": ["each cited web_read section's own words, copied "
                                                               "exactly from readings"]}
                                                   if config.KNOWLEDGE_DOC_QUOTE_WEB else {}),
                                                "cites": ["the source event ids it draws on"]}],
                                   **({"condense": f"true to replace a document holding at least "
                                                   f"{int(config.KNOWLEDGE_DOC_MAX_CHARS * config.WRITER_CONDENSE_AT)} "
                                                   f"characters with shorter entries"}
                                      if config.WRITER_CONDENSE else {})},
                          **knowledge_doc.offer(self.log)})
        fired = {e["payload"]["alarm"] for e in self._events("alarm_set", "alarm_fired")
                 if e["type"] == "alarm_fired"}
        pending = [{"event": e["id"], "at": e["payload"]["local"]} for e in self._events("alarm_set")
                   if e["id"] not in fired]
        return {"effectors": offer, **({"alarms_set": pending} if "alarm" in parts else {})}

    def environment_map(self, present: tuple[str, ...] | list[str]) -> dict[str, Any]:
        """The designer's map, by the designer's definitions: the agent's environment is its
        body (its senses, its effectors with how their recent uses went, what it could grow, and
        the places its inside parts reach); the world is whatever its parts reach outward (the
        chat, the folders outward parts read, the web). Facts the machinery rebuilds each tick;
        no rules, no chat text, no resource data (that is self_meter's)."""
        parts = self.parts()
        folder_read = Path(parts["folder_read"]["folder"]).resolve() if parts.get("folder_read", {}).get("folder") else None
        reached = {"inbox": ("inbox", "sense: reads what is put here"),
                   "outbox": ("outbox", "effector: writes files here"),
                   config.NOTES_DIR: ("writer", "effector: its note is saved here")}
        folders = []
        if self.world.is_dir():
            for d in sorted(p for p in self.world.iterdir() if p.is_dir() and not p.name.startswith(".")):
                files = sorted(str(f.relative_to(d)) for f in d.rglob("*")
                               if f.is_file() and not any(x.startswith(".") for x in f.relative_to(d).parts))
                part, how = reached.get(d.name, (None, None))
                if folder_read is not None and d.resolve() == folder_read:
                    part, how = "folder_read", "sense: reads files here by path"
                entry = {"folder": f"world/{d.name}", "files": files[:config.ENVIRONMENT_FILES_PER_FOLDER],
                         **({"more_files": len(files) - config.ENVIRONMENT_FILES_PER_FOLDER}
                            if len(files) > config.ENVIRONMENT_FILES_PER_FOLDER else {})}
                if part:
                    entry["reached_by"] = part if part in parts else f"{part} (not grown)"
                    entry["how"] = how
                else:
                    entry["reached_by"] = None
                folders.append(entry)
        if "web_read" in parts:
            web = {"domains": [d for d in parts["web_read"]["domains"].split(",") if d], "reached_by": "web_read"}
        else:
            standing = config.STANDING_APPROVAL.get("web_read", {}).get("domains", "")
            web = {"domains": [d for d in standing.split(",") if d], "reached_by": "web_read (not grown)"}
        # Each ability's record: how its recent uses went (carried out, refused, failed).
        recent = self._events("effector", "effector_result")[-config.ENVIRONMENT_USE_WINDOW:]
        results = {e["payload"]["bid_id"]: e["payload"].get("ok") for e in recent if e["type"] == "effector_result"}
        record: dict[str, dict[str, int]] = {}
        for e in recent:
            if e["type"] != "effector":
                continue
            r = record.setdefault(e["payload"]["verb"], {"carried_out": 0, "not_allowed": 0, "failed": 0})
            if not e["payload"]["allowed"]:
                r["not_allowed"] += 1
            elif results.get(e["payload"]["bid_id"]) is False:
                r["failed"] += 1
            else:
                r["carried_out"] += 1
        senses, effectors, architecture = [], [], []
        for part in parts:
            spec = spec_of(part)
            if spec is None:
                continue
            if spec.kind not in ("sense", "act"):
                architecture.append({"part": part, "does": spec.does})
                continue
            entry = {"part": part, "does": spec.does, "born": spec.reach == "born",
                     "reaches_world": spec.reaches_world}
            if spec.kind == "sense":
                senses.append(entry)
            else:
                verb = USE_VERB if spec.reach == "invented" else spec.verb
                entry["verb"] = verb
                if part == "processor":
                    entry["acts_by_its_own_rule"] = True
                if verb in record:
                    entry["recent_uses"] = record[verb]
                effectors.append(entry)
        speech = next((x for x in effectors if x["part"] == "speech"), None)
        if speech is not None and "say" in record:
            speech["recent_uses"] = record["say"]
        could_grow = []
        for name, spec in full_palette().items():
            if name in parts or spec.reach == "born":
                continue
            approval = ("standing" if name in config.STANDING_APPROVAL else "the designer's") if spec.reach in (
                "outward", "invented") else "none needed"
            could_grow.append({"part": name, "kind": spec.kind, "reach": spec.reach,
                               "reaches_world": spec.reaches_world, "does": spec.does, "approval": approval})

        def outward(folder: dict[str, Any]) -> bool:
            part = (folder.get("reached_by") or "").split(" ")[0]
            spec = spec_of(part) if part else None
            return spec is None or spec.reaches_world  # a folder no part reaches is still out there
        return {
            "world": {"chat": {"present": list(present), "reached_by": list(WORLD_REACHING_BORN)},
                      "folders": [f for f in folders if outward(f)], "web": web},
            "environment": {"body": {"senses": senses, "effectors": effectors, "architecture": architecture},
                            "places": [f for f in folders if not outward(f)],
                            "could_grow": could_grow, "can_invent_parts": config.INVENTION},
            "beyond_reach": list(NEVER_ALLOWED),
        }

    def morphology_input(self, tick: int) -> dict[str, Any]:
        dE: dict[str, list[float]] = {}
        for e in self._events("credit"):
            for item in e["payload"]["items"]:
                if item.get("part"):
                    dE.setdefault(item["part"], []).append(item["realized_dE"])
        history = []
        for e in self._events("body_request", "approval", "decline", "refusal", "wish", "body", "modeler",
                              "invention", "invented_error"):
            history.append({"event": e["id"], "type": e["type"],
                            **{k: v for k, v in e["payload"].items() if k not in ("plan", "analysis", "read", "code")}})
        return {
            "palette": palette_view(),
            "never_allowed": list(NEVER_ALLOWED),
            "body": self.plan,
            "realized_dE_by_part": {p: {"sum": round(sum(v), 4), "count": len(v)} for p, v in dE.items()},
            "history": history[-12:],
            # Every part the body has pruned, with why, however long ago, so it can learn from them.
            "pruned": list({e["payload"]["change"]["part"]: {"part": e["payload"]["change"]["part"],
                                                             "why": e["payload"]["change"].get("reason"),
                                                             "event": e["id"]}
                            for e in self._events("body")
                            if e["payload"]["change"]["verb"] == "prune"}.values()),
            "waiting": [r["request"] for r in self._open()],
            "ticks_until_a_change_is_allowed": self.ticks_until_change(tick),
            "standing_approval": {part: dict(values) for part, values in config.STANDING_APPROVAL.items()},
            "invention": config.INVENTION,
        }


def body_code() -> dict[str, str]:
    """The designer's: the current source of the body's machinery, read from disk each time
    (MORPHOLOGY_CODE_FILES), for morphology only. Read-only: nothing can write it."""
    from pathlib import Path
    here = Path(__file__).parent
    return {name: (here / name).read_text(encoding="utf-8") for name in config.MORPHOLOGY_CODE_FILES}


def parse_alarm(text: str, now: datetime) -> datetime:
    text = text.strip()
    m = re.fullmatch(r"\+\s*(\d{1,4})(\s*(m|min|minutes?))?", text)
    if m:
        return now + timedelta(minutes=int(m.group(1)))
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if m:
        local = now.astimezone()
        at = local.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=0, microsecond=0)
        if at <= local:
            at += timedelta(days=1)
        return at.astimezone(timezone.utc)
    try:
        at = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"can't read the time {text!r}: use +minutes, HH:MM or an ISO time") from None
    return (at if at.tzinfo else at.astimezone()).astimezone(timezone.utc)


# Where a sentence or a line ends: the next one starts after the whitespace.
_SENTENCE_END = re.compile(r"""\n+|[.!?]["'\u201d\u2019)\]]*\s+(?=["'\u201c\u2018(\[]*[A-Z0-9])""")


def trim_oldest(text: str, excess: int) -> tuple[str, str]:
    """Remove at least `excess` characters from the start of the text, whole sentences (or lines)
    at a time, so what is kept starts at one. Returns what is kept and what is removed."""
    if excess <= 0:
        return text, ""
    cut = next((m.end() for m in _SENTENCE_END.finditer(text) if m.end() >= excess), len(text))
    return text[cut:].lstrip(), text[:cut].rstrip()


def read_sections(event: dict[str, Any]) -> list[dict[str, str]]:
    """The text a reading of one of NOTE_SENSES holds, each with its URL or file name (the
    designer's: what the agent writes about)."""
    part = event["payload"].get("part")
    reading = event["payload"].get("reading") or {}
    if event["type"] != "sense" or part not in config.NOTE_SENSES:
        return []
    if part == "inbox":
        return [{"file": r["file"], "text": r["text"]}
                for r in reading.get("new_or_changed", []) + reading.get("continued", []) if r.get("text")]
    return [{"url": reading.get("url"), "text": reading["text"]}] if reading.get("text") else []


def _fetch(url: str, max_chars: int) -> tuple[int, str]:
    """GET a page's text, read-only (see fetch_page)."""
    status, text, _ = fetch_page(url)
    return status, text[:max_chars]


def page_links(html_text: str, base: str) -> list[str]:
    """The pages a page links to, absolute, without fragments or queries, in order, once each;
    namespace pages (a ':' in the last path segment, as Wikipedia's Special: or File:) left out."""
    out: list[str] = []
    for href in re.findall(r'(?i)<a\s[^>]*?href\s*=\s*["\']([^"\']+)["\']', html_text):
        u = urllib.parse.urlsplit(urllib.parse.urljoin(base, html.unescape(href)))
        if u.scheme not in ("http", "https") or u.query or ":" in u.path.rsplit("/", 1)[-1]:
            continue
        link = urllib.parse.urlunsplit((u.scheme, u.netloc, u.path, "", ""))
        if link.rstrip("/") != base.split("#")[0].rstrip("/") and link not in out:
            out.append(link)
    return out


def fetch_page(url: str) -> tuple[int, str, list[str]]:
    """GET a page, read-only: its status, its text (up to WEB_PAGE_MAX_CHARS) and its links.
    Refuses hosts that resolve to this machine or a private network."""
    host = urllib.parse.urlsplit(url).hostname or ""
    for info in socket.getaddrinfo(host, None):
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError(f"{host} resolves to a private address")
    req = urllib.request.Request(url, headers={"User-Agent": "self-knowing-agent/0.1 (read-only)"})
    with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310 (https/http checked by the caller)
        raw = resp.read(1_000_000)
        charset = resp.headers.get_content_charset() or "utf-8"
        ctype = resp.headers.get_content_type()
        status = resp.status
    text = raw.decode(charset, errors="replace")
    links: list[str] = []
    if "html" in ctype:
        links = page_links(text, url)
        text = _strip_html(text)
    return status, text[:config.WEB_PAGE_MAX_CHARS], links


def summarize_body(body: Body) -> str:
    """For /body: the plan, its history, pending requests, wishes and refusals."""
    lines = ["Body plan:"]
    for part, params in body.parts().items():
        spec = spec_of(part)
        ps = ", ".join(f"{k}={v}" for k, v in params.items())
        lines.append(f"  {part:12} {spec.reach:8} {spec.does}" + (f"  [{ps}]" if ps else ""))
    lines.append("History:")
    hist = body._events("body")
    lines += [f"  t{e['tick']}: {e['payload']['change']['verb']} {e['payload']['change']['part']}" for e in hist] \
        or ["  (born with its architecture; no changes yet)"]
    pend = body.pending()
    lines.append("Pending requests:")
    lines += [f"  {r['request']}: {r['verb']} {r['part']} {json.dumps(r['params'])} — \"{r['reason']}\""
              for r in pend] or ["  (none)"]
    inv = list(INVENTED.values())
    lines.append("Invented parts (/code <part> shows the code):")
    lines += [f"  {s.name:12} {s.kind:6} {'in the body' if s.name in body.parts() else 'not grown'}  {s.does}"
              for s in inv] or ["  (none)"]
    wishes = body._events("wish")
    lines.append("Wishes:")
    lines += [f"  t{e['tick']}: {e['payload']['part']} — \"{e['payload']['reason']}\"" for e in wishes[-10:]] \
        or ["  (none)"]
    refusals = body._events("refusal", "decline")
    lines.append("Recent refusals and declines:")
    lines += [f"  t{e['tick'] if e['tick'] is not None else '-'}: "
              + (f"declined {e['payload']['request']}" if e["type"] == "decline"
                 else f"{e['payload']['verb']} {e['payload']['part']}: {e['payload']['reason']}")
              for e in refusals[-8:]] or ["  (none)"]
    return "\n".join(lines)
