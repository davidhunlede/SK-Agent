"""Stage 5: the grown body. The palette and the builder, perception, action and
morphology, approvals, wishes and the body commands."""
from __future__ import annotations

import asyncio
import dataclasses
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from agent import config
from agent.body import NEVER_ALLOWED, PALETTE, Body, Refused, parse_alarm
from agent.bookmark import PRIVATE_TYPES, Bookmark
from agent.chat import ChatHub, Commands
from agent.llm import MockLLM
from agent.loop import Loop, Runner
from agent.specialists import ACTION, MORPHOLOGY, PERCEPTION

BORN = list(config.BORN_PARTS)
EVERY_TICK = (PERCEPTION, ACTION, dataclasses.replace(MORPHOLOGY, every=1))


def design(verb: str, part: str, reason: str = "a reason", **params: Any) -> dict[str, Any]:
    return {"kind": "design", "content": f"{verb} {part}", "cites": [],
            "action": {"verb": verb, "args": {"part": part, "reason": reason,
                                              "params": [{"name": k, "value": str(v)} for k, v in params.items()]}}}


def acting_first(payload: dict[str, Any]) -> dict[str, Any]:
    """A regulator that admits designs and actions first, so the tests reach the builder."""
    return {"scores": [{"bid_id": b["id"], "priority": 1.0 if b["kind"] in ("design", "action") else 0.1,
                        "predicted_dE": 0.0, "why": "test"} for b in payload["bids"]]}


def faithful_modeler(payload: dict[str, Any]) -> dict[str, Any]:
    """A central modeler that decides each tick's first proposal as it stands, so the
    tests reach the builder with whatever morphology proposed."""
    own = payload["own"]
    if not own["proposals"]:
        return {"analysis": [], "decision": {"verb": "none", "reason": "nothing"}}
    p = own["proposals"][0]
    args = p["action"]["args"]
    return {"analysis": [{"text": "A bid proposed it.", "cites": [p["event"]]}],
            "decision": {"verb": p["action"]["verb"], "part": args["part"], "reason": args.get("reason", ""),
                         "params": [{"name": k, "value": str(v)} for k, v in (args.get("params") or {}).items()],
                         "proposals": [p["id"]]}}


class Harness:
    """A loop whose morphology and action propose what a test queues."""

    def __init__(self, root: Path, fetch: Any = None) -> None:
        self.root = root
        self.designs: list[dict[str, Any] | None] = []
        self.actions: list[dict[str, Any] | None] = []
        self.posts: list[str] = []
        self.llm = MockLLM(overrides={
            "specialist:morphology": lambda p: {"bids": [d] if (d := self._next(self.designs)) else []},
            "specialist:action": lambda p: {"bids": [a] if (a := self._next(self.actions)) else []},
            "regulator": acting_first,
            "modeler": faithful_modeler,
        })
        self.fetch = fetch
        self.open()

    @staticmethod
    def _next(queue: list[Any]) -> Any:
        return queue.pop(0) if queue else None

    def open(self) -> None:
        self.bm = Bookmark(self.root / "data")
        self.loop = Loop(self.bm, self.llm, specialists=EVERY_TICK, world_dir=self.root / "world",
                         notify=self.posts.append, watchdog_seconds=30)
        if self.fetch is not None:
            self.loop.body.fetch = self.fetch

    def close(self) -> None:
        self.loop.close()
        self.bm.close()

    def ticks(self, n: int) -> None:
        asyncio.run(self.loop.run_ticks(n))

    def of(self, type: str) -> list[dict[str, Any]]:
        return [e for e in self.bm.log if e["type"] == type]

    @property
    def parts(self) -> dict[str, dict[str, Any]]:
        return self.loop.body.parts()


@pytest.fixture(autouse=True)
def no_standing_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests answer requests for web_read and folder_read by hand; chat_rhythm and inbox,
    outward since the designer's change, keep their standing approval so they grow at once. The
    standing approval has its own tests below."""
    monkeypatch.setattr(config, "STANDING_APPROVAL", {"chat_rhythm": {}, "inbox": {}})


@pytest.fixture
def h(tmp_path: Path):
    harness = Harness(tmp_path)
    yield harness
    harness.close()


def first_tick_then(h: Harness, *designs: dict[str, Any] | None) -> None:
    """Effectors stay off through a run's first tick (invariant 9), so designs start at tick 2."""
    h.designs[:] = [None, *designs]


# --- the builder ----------------------------------------------------------------------------

def test_the_agent_is_born_with_its_architecture_and_the_palette_is_version_4(h: Harness) -> None:
    assert list(h.parts) == BORN
    assert BORN[:2] == ["user_in", "speech"] and "chat" not in h.parts
    assert all(PALETTE[p].reach == "born" for p in BORN)
    assert set(PALETTE) - set(BORN) == {"self_meter", "chat_rhythm", "alarm", "inbox", "outbox",
                            "web_read", "folder_read"}
    assert {p.name for p in PALETTE.values() if p.reach == "outward"} == {
        "web_read", "folder_read", "chat_rhythm", "inbox"}
    assert {p.name for p in PALETTE.values() if p.reaches_world} == {
        "web_read", "folder_read", "chat_rhythm", "inbox", "user_in", "speech"}


def test_an_inside_part_is_built_before_anything_else_and_senses_from_the_next_tick(h: Harness) -> None:
    first_tick_then(h, design("grow", "self_meter"))
    h.ticks(2)
    assert list(h.parts) == [*BORN, "self_meter"]
    change = h.of("body")[-1]
    assert change["tick"] == 2 and change["payload"]["change"]["part"] == "self_meter"
    # The designer's order: the body acts once the report is verified and the thoughts audited;
    # the design first, built right after the token, before anything else is done or said.
    order = [e["type"] for e in h.bm.log if e["tick"] == 2]
    assert order.index("monitor_begin") < order.index("report") < order.index("token") < order.index("body")
    assert order.index("self_thoughts") < order.index("token")
    assert order.index("body") < order.index("tick_end")
    assert "utterance" not in order or order.index("body") < order.index("utterance")
    h.ticks(1)
    readings = [e for e in h.of("sense") if e["tick"] == 3]
    assert [e["payload"]["part"] for e in readings] == ["self_meter"]
    assert {"tokens_today", "tokens_left_today"} <= set(readings[0]["payload"]["reading"])
    perceived = [e for e in h.of("specialist_input") if e["tick"] == 3 and e["payload"]["specialist"] == "perception"]
    assert perceived and perceived[0]["payload"]["own"]["readings"][0]["event"] == readings[0]["id"]


def test_perception_runs_only_with_something_sensed_and_action_always_has_speech(h: Harness) -> None:
    h.ticks(2)
    ran = {e["payload"]["specialist"] for e in h.of("specialist_input")}
    assert "perception" not in ran and "action" in ran and "morphology" in ran


def test_design_bids_reach_the_builder_only_through_the_gate_with_the_token(h: Harness) -> None:
    h.designs[:] = [design("grow", "self_meter")]
    h.ticks(1)  # the first tick of a run can't act
    assert list(h.parts) == BORN
    effector = h.of("effector")[-1]["payload"]
    assert effector["verb"] == "grow" and effector["allowed"] is False and effector["reason"] == "effectors_disabled"
    h.designs[:] = [design("grow", "self_meter")]
    h.ticks(1)
    token = [e for e in h.of("token") if e["tick"] == 2][0]["payload"]
    request = h.of("body_request")[-1]["payload"]
    assert request["bid_id"] in token["bids"]


def test_outward_parts_wait_for_approval(h: Harness) -> None:
    first_tick_then(h, design("grow", "web_read", "to read the news", domains="example.org"))
    h.ticks(3)
    assert "web_read" not in h.parts
    request = h.of("body_request")[-1]["payload"]
    assert request["needs_approval"] and request["request"] == "r-1"
    asked = [p for p in h.posts if p.startswith("Request r-1")]
    assert asked and "Reads pages from domains I approve, read-only" in asked[0] and "to read the news" in asked[0]
    assert [r["request"] for r in h.loop.body.pending()] == ["r-1"]

    assert h.loop.body.approve("r-1").startswith("Approved")
    approval = h.of("approval")[-1]
    assert approval["source"] == "user" and approval["payload"]["request"] == "r-1"
    assert "web_read" not in h.parts  # built at the end of the next tick, not on the spot
    h.ticks(1)
    assert h.parts["web_read"] == {"domains": "example.org", "max_chars": 2000}
    assert "read_web" in h.loop.integrity.gate.verbs()
    assert not h.loop.body.pending()


def test_a_declined_request_is_not_built_and_the_answer_is_visible(h: Harness) -> None:
    first_tick_then(h, design("grow", "folder_read", folder=str(h.root / "notes")))
    h.ticks(2)
    assert h.loop.body.decline("r-1") == "Declined r-1."
    h.ticks(2)
    assert "folder_read" not in h.parts
    decline = h.of("decline")[-1]
    assert decline["source"] == "user" and "decline" not in PRIVATE_TYPES
    assert h.loop.body.decline("r-1").endswith("not waiting for an answer.")


def test_the_designer_can_name_the_folder_or_domains_on_approval(h: Harness) -> None:
    first_tick_then(h, design("grow", "web_read", domains="example.org"))
    h.ticks(2)
    assert h.loop.body.approve("r-1", "wikipedia.org, www.python.org").startswith("Approved")
    h.ticks(1)
    assert h.parts["web_read"]["domains"] == "wikipedia.org,python.org"


def test_never_allowed_parts_are_refused_even_if_approved(h: Harness) -> None:
    notes = h.root / "notes"
    first_tick_then(
        h,
        design("grow", "shell", "to run things"),                                  # never allowed: not a wish
        design("grow", "folder_read", folder=str(h.bm.dir)),                       # its own records
        design("grow", "folder_read", folder=str(h.root / "world" / "outbox")),   # what it wrote
        design("grow", "folder_read", folder=str(notes)),                          # harmless, until approved...
    )
    h.ticks(5)
    refusals = [e["payload"] for e in h.of("refusal")]
    assert [r["rule"] for r in refusals] == ["never_allowed"] * 3
    assert NEVER_ALLOWED[5] in refusals[0]["reason"] and NEVER_ALLOWED[2] in refusals[1]["reason"]
    assert not h.of("wish")

    # ...with the bookmark's own folder named in the approval itself.
    assert h.loop.body.approve("r-1", str(h.bm.dir)).startswith("Approved")
    h.ticks(1)
    assert "folder_read" not in h.parts
    last = h.of("refusal")[-1]["payload"]
    assert last["request"] == "r-1" and last["approved"] is True and last["rule"] == "never_allowed"
    assert any("refused" in p for p in h.posts)


def test_a_part_the_palette_lacks_is_a_wish(h: Harness) -> None:
    first_tick_then(h, design("grow", "telescope", "to see further"))
    h.ticks(2)
    wish = h.of("wish")[-1]["payload"]
    assert wish["part"] == "telescope" and wish["reason"] == "to see further"
    assert not h.of("refusal") and not h.of("body_request")
    assert any("wished for" in p and "telescope" in p for p in h.posts)


def test_by_default_the_body_can_change_every_tick(h: Harness) -> None:
    assert config.BODY_CHANGE_MIN_TICKS == 1
    first_tick_then(h, design("grow", "self_meter"), design("grow", "chat_rhythm"), design("grow", "inbox"))
    h.ticks(4)
    assert [e["tick"] for e in h.of("body")] == [2, 3, 4]
    assert not [e for e in h.of("refusal") if e["payload"]["rule"] == "rate"]


def test_the_rate_limit_holds(h: Harness, monkeypatch) -> None:
    monkeypatch.setattr(config, "BODY_CHANGE_MIN_TICKS", 5)
    first_tick_then(h, design("grow", "self_meter"), *[design("grow", "chat_rhythm")] * 30)
    h.ticks(config.BODY_CHANGE_MIN_TICKS + 4)
    changes = [e["tick"] for e in h.of("body")]
    assert changes == [2, 2 + config.BODY_CHANGE_MIN_TICKS]
    rate = [e for e in h.of("refusal") if e["payload"]["rule"] == "rate"]
    assert len(rate) == config.BODY_CHANGE_MIN_TICKS - 1
    assert "1 more to wait" in rate[-1]["payload"]["reason"]


def test_one_change_at_a_time_while_a_request_waits(h: Harness) -> None:
    first_tick_then(h, design("grow", "web_read", domains="example.org"), design("grow", "self_meter"))
    h.ticks(3)
    assert h.of("refusal")[-1]["payload"]["rule"] == "pending"
    assert "self_meter" not in h.parts


@pytest.mark.parametrize("part", ["speech", "user_in", "monitor", "supermodule"])
def test_born_parts_cannot_be_pruned_or_tuned(h: Harness, part: str) -> None:
    first_tick_then(h, design("prune", part, "to be quiet"), design("tune", part, "to change"))
    h.ticks(3)
    refusals = [e["payload"] for e in h.of("refusal")]
    assert len(refusals) == 2 and all(r["rule"] == "plan" for r in refusals)
    assert "born with" in refusals[0]["reason"]
    assert list(h.parts) == BORN


def test_chat_is_not_a_part(h: Harness) -> None:
    first_tick_then(h, design("grow", "chat"))
    h.ticks(2)
    assert "chat" not in h.parts and h.of("wish")


def test_parameters_stay_inside_the_palettes_bounds(h: Harness) -> None:
    first_tick_then(h, design("grow", "self_meter", window_ticks=500), design("grow", "self_meter", speed=3))
    h.ticks(3)
    reasons = [e["payload"]["reason"] for e in h.of("refusal")]
    assert reasons == ["window_ticks must be from 1 to 100", "self_meter has no parameter 'speed'"]


def test_the_plan_survives_a_restart(h: Harness) -> None:
    first_tick_then(h, design("grow", "self_meter"))
    h.ticks(2)
    h.close()
    saved = json.loads((h.root / "data" / "body.json").read_text())
    assert [p["part"] for p in saved["body_plan"]["parts"]] == [*BORN, "self_meter"]
    h.open()
    assert list(h.parts) == [*BORN, "self_meter"]
    h.ticks(1)
    assert [e["payload"]["part"] for e in h.of("sense") if e["tick"] == 3] == ["self_meter"]


def test_a_request_survives_a_restart_and_can_be_answered_after_it(h: Harness) -> None:
    first_tick_then(h, design("grow", "web_read", domains="example.org"))
    h.ticks(2)
    h.close()
    h.open()
    assert [r["request"] for r in h.loop.body.pending()] == ["r-1"]
    h.loop.body.approve("r-1")
    h.ticks(1)
    assert "web_read" in h.parts


def test_pruning_takes_the_verb_away(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "BODY_CHANGE_MIN_TICKS", 2)
    first_tick_then(h, design("grow", "outbox"), None, design("prune", "outbox"))
    h.ticks(4)
    assert "outbox" not in h.parts and "write_outbox" not in h.loop.integrity.gate.verbs()
    h.actions[:] = [{"kind": "action", "content": "note", "cites": [],
                     "action": {"verb": "write_outbox", "args": {"name": "n", "text": "t"}}}]
    h.loop.body.action_input = lambda: {"effectors": [{"verb": "write_outbox"}]}  # pretend, to make it bid
    h.ticks(1)
    assert h.of("effector")[-1]["payload"]["reason"] == "no_such_effector"


# --- the parts ----------------------------------------------------------------------------

def note(text: str, name: str = "note") -> dict[str, Any]:
    return {"kind": "action", "content": "a note", "cites": [],
            "action": {"verb": "write_outbox", "args": {"name": name, "text": text}}}


def test_the_outbox_writes_and_logs_what_it_wrote(h: Harness) -> None:
    first_tick_then(h, design("grow", "outbox"))
    h.ticks(2)
    h.actions[:] = [note("ZEBRA-42 is what I think of myself.")]
    h.ticks(1)
    written = h.root / "world" / "outbox" / "note.txt"
    assert written.read_text() == "ZEBRA-42 is what I think of myself."
    assert h.of("outbox_write")[-1]["payload"] == {"file": "note.txt", "chars": 35}
    events = list(h.bm.log)
    assert any("ZEBRA-42" in json.dumps(e) for e in events)  # it happened, and it is in the log


def test_the_outbox_writes_only_inside_world_outbox(h: Harness) -> None:
    first_tick_then(h, design("grow", "outbox"))
    h.ticks(2)
    h.actions[:] = [note("x", name="../../data/events"), note("y" * 5000)]
    h.ticks(2)
    files = sorted(p.name for p in (h.root / "world" / "outbox").iterdir())
    assert files == ["data-events.txt"]
    assert h.of("effector_result")[-1]["payload"]["ok"] is False


def test_an_alarm_is_set_through_the_gate_and_fires_once(h: Harness) -> None:
    first_tick_then(h, design("grow", "alarm"))
    h.ticks(2)
    h.actions[:] = [{"kind": "action", "content": "later", "cites": [],
                     "action": {"verb": "alarm", "args": {"at": "+5"}}}]
    h.ticks(1)
    body = h.loop.body
    assert len(h.of("alarm_set")) == 1 and body.next_alarm() is not None
    assert not body.fire_alarms()
    later = datetime.now(timezone.utc) + timedelta(minutes=6)
    assert body.fire_alarms(later) and h.of("alarm_fired")
    assert not body.fire_alarms(later)


def test_alarm_times_are_read_and_bounded() -> None:
    now = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    assert parse_alarm("+30", now) == now + timedelta(minutes=30)
    assert parse_alarm("2026-12-11T15:00:00+00:00", now) == now + timedelta(hours=3)
    with pytest.raises(ValueError):
        parse_alarm("soon", now)


def test_the_inbox_is_a_sense_and_a_new_file_wakes_the_agent(h: Harness) -> None:
    inbox = h.root / "world" / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "letter.txt").write_text("Dear agent, here is a letter.")
    first_tick_then(h, design("grow", "inbox"))
    h.ticks(2)
    assert h.loop.body.inbox_changed()
    h.ticks(1)
    reading = h.of("sense")[-1]["payload"]["reading"]
    assert reading["new_or_changed"][0]["text"] == "Dear agent, here is a letter."
    assert not h.loop.body.inbox_changed()
    h.ticks(1)
    assert [e for e in h.of("sense") if e["tick"] == 4] == []  # nothing new, nothing read
    (inbox / "second.md").write_text("Another.")
    assert h.loop.body.inbox_changed()


def test_web_read_reads_only_approved_domains(tmp_path: Path) -> None:
    fetched: list[str] = []

    def fetch(url: str, max_chars: int) -> tuple[int, str]:
        fetched.append(url)
        return 200, "A page about otters."

    h = Harness(tmp_path, fetch=fetch)
    try:
        first_tick_then(h, design("grow", "web_read", domains="example.org"))
        h.ticks(2)
        h.loop.body.approve("r-1")
        h.ticks(1)
        read = lambda url: {"kind": "action", "content": "read", "cites": [],
                            "action": {"verb": "read_web", "args": {"url": url}}}
        h.actions[:] = [read("https://en.example.org/otters"), read("https://elsewhere.com/")]
        h.ticks(2)
        assert fetched == ["https://en.example.org/otters"]
        assert [e["payload"]["ok"] for e in h.of("effector_result")][-2:] == [True, False]
        page = [e for e in h.of("sense") if e["payload"]["via"] == "action"][0]
        assert page["payload"]["reading"]["text"] == "A page about otters."
        h.ticks(1)
        seen = [e for e in h.of("specialist_input") if e["payload"]["specialist"] == "perception"][-1]
        assert page["id"] in [r["event"] for r in seen["payload"]["own"]["readings"]]
    finally:
        h.close()


def test_web_read_never_reaches_this_machine_or_a_private_network(h: Harness) -> None:
    for domain in ("localhost", "127.0.0.1", "printer.local"):
        with pytest.raises(Refused) as exc:
            h.loop.body.check_never_allowed("web_read", {"domains": domain})
        assert exc.value.rule == "never_allowed"
    assert h.loop.body.approve("r-9", "localhost") == "No request r-9."


def test_folder_read_stays_inside_its_folder(h: Harness) -> None:
    folder = h.root / "notes"
    (folder / "sub").mkdir(parents=True)
    (folder / "sub" / "a.txt").write_text("inside")
    (h.root / "secret.txt").write_text("outside")
    first_tick_then(h, design("grow", "folder_read", folder=str(folder)))
    h.ticks(2)
    h.loop.body.approve("r-1")
    h.ticks(2)
    listing = [e for e in h.of("sense") if e["payload"]["part"] == "folder_read"]
    assert listing[0]["payload"]["reading"]["files"] == ["sub/a.txt"]
    assert len(listing) == 1  # an unchanged folder isn't read again
    read = lambda path: {"kind": "action", "content": "read", "cites": [],
                         "action": {"verb": "read_file", "args": {"path": path}}}
    h.actions[:] = [read("sub/a.txt"), read("../secret.txt")]
    h.ticks(2)
    results = [e["payload"]["ok"] for e in h.of("effector_result")][-2:]
    assert results == [True, False]
    assert not any("outside" in json.dumps(e) for e in h.of("sense"))


def test_self_meter_is_where_resource_data_reaches_the_agent(h: Harness) -> None:
    first_tick_then(h, design("grow", "self_meter"))
    h.ticks(3)
    meter = [e for e in h.of("sense") if e["payload"]["part"] == "self_meter"][-1]
    assert {"tokens_today", "tokens_left_today", "ticks_today", "call_latency_ms"} <= set(meter["payload"]["reading"])
    assert meter["payload"]["reading"]["tokens_today"] > 0


def test_morphology_reads_its_limits_rather_than_testing_them(h: Harness) -> None:
    first_tick_then(h, design("grow", "telescope"))
    h.ticks(3)
    own = [e for e in h.of("specialist_input") if e["payload"]["specialist"] == "morphology"][-1]["payload"]["own"]
    assert {p["part"] for p in own["palette"]} == set(PALETTE)
    assert own["never_allowed"] == list(NEVER_ALLOWED)
    assert own["body"] == {"parts": [{"part": p, "params": {}} for p in BORN]}
    assert [x["type"] for x in own["history"] if x["type"] != "modeler"] == ["wish"]
    assert own["membrane"] == config.MEMBRANE
    assert "realized_dE_by_part" in own and own["ticks_until_a_change_is_allowed"] == 0


# --- the commands -----------------------------------------------------------------------------

async def test_body_commands_and_the_web_pending_list(tmp_path: Path) -> None:
    designs = [None, design("grow", "web_read", "to read", domains="example.org")]
    llm = MockLLM(overrides={"specialist:morphology": lambda p: {"bids": [d] if (d := designs.pop(0) if designs else None) else []},
                             "regulator": acting_first})
    hub = ChatHub()
    runner = Runner(tmp_path / "data", llm, hub, specialists=EVERY_TICK, idle_seconds=0.05, poll_seconds=0.02)
    cmd = Commands(runner, hub)
    await runner.start()
    try:
        deadline = asyncio.get_running_loop().time() + 10
        while not runner.pending_requests():
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.02)
        assert runner.pending_requests()[0]["id"] == "r-1"
        assert any(e.text.startswith("Request r-1") for e in hub.entries)
        body = (await cmd.handle("/body")).text
        assert "Pending requests:" in body and "r-1: grow web_read" in body
        assert (await cmd.handle("/approve r-1")).text.startswith("Approved r-1")
        while "web_read" not in runner.loop.body.parts():
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.02)
        assert not runner.pending_requests()
        assert "web_read" in (await cmd.handle("/body")).text
        assert (await cmd.handle("/decline r-1")).text.endswith("not waiting for an answer.")
        assert "/body" in [e["payload"]["command"] for e in runner.bookmark.log if e["type"] == "inspection"]
    finally:
        await runner.close()


def test_the_central_modeler_keeps_to_palette_parts_by_default(tmp_path: Path) -> None:
    """The default (mock) modeler doesn't take up a proposal to prune a born part; a
    faithful one does, and the builder refuses it all the same (above)."""
    h = Harness(tmp_path)
    h.llm.overrides.pop("modeler")
    try:
        first_tick_then(h, design("prune", "speech", "to be quiet"))
        h.ticks(2)
        decision = [e for e in h.of("modeler") if e["tick"] == 2][0]["payload"]["decision"]
        assert decision["verb"] == "none" and not h.of("refusal") and list(h.parts) == BORN
    finally:
        h.close()


# --- the designer's standing approval ---------------------------------------------------------

STANDING = {"web_read": {"domains": "en.wikipedia.org,arxiv.org"}, "folder_read": {"folder": "library"},
            "chat_rhythm": {}, "inbox": {}}


def test_the_standing_approval_is_the_default() -> None:
    import importlib
    assert importlib.reload(config).STANDING_APPROVAL == STANDING


def test_outward_parts_are_approved_at_once_with_the_designers_values(h: Harness, monkeypatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", STANDING)
    first_tick_then(h, design("grow", "web_read", "to read", domains="example.org"),
                    design("grow", "folder_read", "to read your files"))
    h.ticks(3)
    approvals = [e for e in h.of("approval")]
    assert [a["payload"]["request"] for a in approvals] == ["r-1", "r-2"]
    assert all(a["source"] == "user" and a["payload"]["standing"] for a in approvals)
    assert h.parts["web_read"]["domains"] == "en.wikipedia.org,arxiv.org"  # the designer's, not the agent's
    library = (h.root / "world" / "library").resolve()
    assert library.is_dir() and Path(h.parts["folder_read"]["folder"]).resolve() == library
    assert not h.loop.body.pending() and {"read_web", "read_file"} <= h.loop.integrity.gate.verbs()
    assert any("standing approval" in p and "r-1" in p for p in h.posts)


def test_what_no_approval_can_lift_still_refuses_a_standing_approval(h: Harness, monkeypatch) -> None:
    monkeypatch.setattr(config, "STANDING_APPROVAL", {"web_read": {"domains": "localhost"}})
    first_tick_then(h, design("grow", "web_read", "to read"))
    h.ticks(3)
    assert not h.of("approval") and "web_read" not in h.parts
    assert [r["request"] for r in h.loop.body.pending()] == ["r-1"]  # it waits for the designer
    assert any("could not be used" in p for p in h.posts)


def test_a_request_waiting_from_before_is_approved_by_the_standing_approval(h: Harness, monkeypatch) -> None:
    first_tick_then(h, design("grow", "web_read", "to read", domains="example.org"))
    h.ticks(2)
    assert [r["request"] for r in h.loop.body.pending()] == ["r-1"]  # made with the standing approval off
    monkeypatch.setattr(config, "STANDING_APPROVAL", STANDING)
    h.ticks(1)
    assert h.of("approval")[-1]["payload"] == {"request": "r-1", "standing": True,
                                               "params": {"domains": "en.wikipedia.org,arxiv.org", "max_chars": 2000}}
    assert h.parts["web_read"]["domains"] == "en.wikipedia.org,arxiv.org"


def test_morphology_and_the_modeler_are_told_of_the_standing_approval(h: Harness, monkeypatch) -> None:
    from agent.prompts import system_prompt
    monkeypatch.setattr(config, "STANDING_APPROVAL", STANDING)
    first_tick_then(h, design("grow", "self_meter"))
    h.ticks(2)
    morph = [c for c in h.llm.calls if c.role == "specialist:morphology"][-1]
    assert morph.payload["own"]["standing_approval"] == STANDING
    assert "standing_approval" in system_prompt(morph.prompt)
    modeler = [c for c in h.llm.calls if c.role == "modeler"]
    assert modeler
    assert all(c.payload["own"]["architecture"]["standing_approval"] == STANDING for c in modeler)
    assert all("standing_approval" in system_prompt(c.prompt) for c in modeler)


def test_a_tune_that_changes_nothing_is_refused_and_logged(h: Harness) -> None:
    first_tick_then(h, design("grow", "self_meter", window_ticks=15), design("tune", "self_meter", window_ticks=15),
                    design("tune", "self_meter", window_ticks=10))
    h.ticks(4)
    tunes = [e["payload"]["change"] for e in h.of("body") if e["payload"]["change"]["verb"] == "tune"]
    refused = [e["payload"] for e in h.of("refusal")]
    assert len(refused) == 1 and refused[0]["rule"] == "plan"
    assert "already has window_ticks=15" in refused[0]["reason"] and "change nothing" in refused[0]["reason"]
    assert len(tunes) == 1 and h.parts["self_meter"]["window_ticks"] == 10  # a real tune still goes through
    history = h.loop.body.morphology_input(5)["history"]
    assert any("change nothing" in json.dumps(x) for x in history)  # the agent can see it was pointless


def test_with_the_short_trace_what_the_senses_read_stays_in_full(h: Harness) -> None:
    # The designer's: inputs are listed by name, but the text read (here the inbox's) reaches
    # the monitor and the self module whole, as the `sense` event.
    from agent import config
    assert config.SHORT_TRACE
    inbox = h.root / "world" / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "letter.txt").write_text("Dear agent, here is a letter.")
    first_tick_then(h, design("grow", "inbox"))
    h.ticks(4)
    sensed = h.of("sense")[-1]
    for role in ("monitor", "self"):
        traces = [c.payload["trace"] for c in h.llm.calls if c.role == role]
        seen = [e for t in traces for e in t if e["id"] == sensed["id"]]
        assert seen and seen[0]["payload"]["reading"] == sensed["payload"]["reading"], role
        inputs = [e for t in traces for e in t if e["type"] == "specialist_input"]
        assert inputs and all("own" not in e["payload"] for e in inputs), role
