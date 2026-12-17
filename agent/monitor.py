"""The self-monitor: reads the trace and writes a bounded report with citations.

The trace is every event logged since its previous call began (exactly what that
call could not see), minus machinery-only data, as components see events. Its own
call in progress is never in it: that blind spot is intended.
"""
from __future__ import annotations

from typing import Any

from agent import config
from agent.llm import LLM, LLMResult
from agent.schemas import MonitorOut

PROMPT = "monitor_v13"  # the full trace (the designer cancelled the short one)
SHORT_PROMPT = "monitor_v15"  # told its inputs are shortened, readings whole (SHORT_TRACE)


async def write_report(llm: LLM, trace: list[dict[str, Any]],
                       past_reports: list[dict[str, Any]] | None = None) -> LLMResult:
    """`past_reports`: its own last reports that stood, oldest first, read from the log."""
    return await llm.call("monitor", SHORT_PROMPT if config.SHORT_TRACE else PROMPT, {"trace": trace, "past_reports": past_reports or []}, MonitorOut)
