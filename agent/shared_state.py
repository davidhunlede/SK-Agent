"""The shared state: K admitted items plus the monitor's reserved slot.

It is broadcast to every specialist on the next tick. The slot holds the report
verified at the end of the previous tick, or the integrity notice that replaced it.
It never competes with bids.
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

    def broadcast(self) -> dict[str, Any]:
        """What every specialist receives. Copies, so no component can alter it."""
        return {
            "items": copy.deepcopy(list(self.items)),
            "slot": self.slot.view() if self.slot else None,
        }

    def record(self) -> dict[str, Any]:
        """Logged by reference: report text lives only in its report event."""
        return {
            "items": [b["id"] for b in self.items],
            "slot": self.slot.event_id if self.slot else None,
        }
