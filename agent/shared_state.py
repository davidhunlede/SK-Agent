"""The shared state: the admitted items plus the monitor's reserved slot.

The slot holds the report verified at the end of the previous tick, or the integrity
notice that replaced it. It never competes with bids. By the designer's choice the
report is hidden from the agent: the regulator reads it (that is how exactness is
measured), but the specialists' broadcast carries in the slot only a live view of the
monitor, the events it is reading (id, type, source), not what it concludes.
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
    reading: tuple[dict[str, Any], ...] | None = None  # what the monitor read: id, type, source

    def broadcast(self) -> dict[str, Any]:
        """What every specialist receives. Copies, so no component can alter it.
        Not the report: what the monitor is reading."""
        return {
            "items": copy.deepcopy(list(self.items)),
            "slot": {"reading": copy.deepcopy(list(self.reading))} if self.reading is not None else None,
        }

    def report_view(self) -> dict[str, Any] | None:
        """What the regulator reads in the slot: the report, or the notice that replaced it."""
        return self.slot.view() if self.slot else None

    def record(self) -> dict[str, Any]:
        """Logged by reference: report text lives only in its report event; the monitor's
        reading as the ids of the events it read."""
        return {
            "items": [b["id"] for b in self.items],
            "slot": self.slot.event_id if self.slot else None,
            "reading": [e["id"] for e in self.reading] if self.reading is not None else None,
        }
