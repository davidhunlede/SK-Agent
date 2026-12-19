"""The shared state: the admitted items plus the monitor's reserved slot.

The slot holds the report verified at the end of the previous tick, or the integrity
notice that replaced it. It never competes with bids. By the designer's choice the
report is hidden from the agent: only the regulator reads it (that is how exactness is
measured). Beside it, a slot of the self module's own holds the thoughts it concluded
from a live view of the monitor; only action receives them. The broadcast to every
specialist is the admitted items alone.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class Slot:
    kind: Literal["report", "notice"]
    event_id: str
    content: dict[str, Any]  # report: report, claims, open_questions; notice: notice

    def view(self) -> dict[str, Any]:
        return copy.deepcopy(self.content)


@dataclass(frozen=True)
class SharedState:
    items: tuple[dict[str, Any], ...] = ()
    slot: Slot | None = None
    event_id: str | None = None  # the shared_state event that recorded it
    thoughts: tuple[dict[str, Any], ...] = ()  # the self module's slot: its latest thoughts
    thoughts_id: str | None = None  # the self_thoughts event they were logged as
    thinking: dict[str, Any] | None = None  # the designer's: the thoughts worked into connected thinking
    plan: tuple[dict[str, Any], ...] = ()  # the awareness module's slot: its latest plan
    plan_id: str | None = None  # the awareness event it was logged as
    orientation: tuple[dict[str, Any], ...] = ()  # the consciousness module's slot: its latest orientation
    orientation_id: str | None = None  # the consciousness event it was logged as

    def broadcast(self) -> dict[str, Any]:
        """What every specialist receives. Copies, so no component can alter it.
        Neither the report nor the self module's thoughts."""
        return {"items": copy.deepcopy(list(self.items))}

    def for_action(self) -> list[dict[str, Any]]:
        """The self module's slot, which only action receives (it proposes what speech says)."""
        return copy.deepcopy(list(self.thoughts))

    def thinking_for_action(self) -> dict[str, Any] | None:
        """The designer's: the self module's thinking, in its slot, for action (and the plan run, from the log)."""
        return copy.deepcopy(self.thinking)

    def plan_for_action(self) -> list[dict[str, Any]]:
        """The awareness module's slot, which only action receives."""
        return copy.deepcopy(list(self.plan))

    def orientation_for_action(self) -> list[dict[str, Any]]:
        """The consciousness module's slot, which only action receives."""
        return copy.deepcopy(list(self.orientation))

    def report_view(self) -> dict[str, Any] | None:
        """What the regulator reads in the slot: the report, or the notice that replaced it."""
        return self.slot.view() if self.slot else None

    def record(self) -> dict[str, Any]:
        """Logged by reference: report text lives only in its report event, the thoughts
        in their self_thoughts event."""
        return {
            "items": [b["id"] for b in self.items],
            "slot": self.slot.event_id if self.slot else None,
            "self": self.thoughts_id,
            "awareness": self.plan_id,
            "consciousness": self.orientation_id,
        }
