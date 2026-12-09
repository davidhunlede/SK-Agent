"""All settings, in one place (CLAUDE.md, Conventions).

Stage 1 uses the paths, the specialists, the weight bounds and WATCHDOG_SECONDS.
The rest are listed now so there is a single place to look.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

# --- Paths (runtime data, gitignored) ---
DATA_DIR = Path("data")
WORLD_DIR = Path("world")

# --- The workspace ---
K = 3  # admitted items per tick, plus the reserved monitor slot
MAX_BIDS_PER_SPECIALIST = 2
SPECIALISTS: tuple[str, ...] = (
    "user_in", "speech", "memory", "social", "perception", "action", "morphology",
)
MORPHOLOGY_EVERY = 5  # ticks
REPORT_MAX_WORDS = 250

# --- Exactness and learning ---
TAU = 0.25
WEIGHT_INITIAL = 1.0
WEIGHT_LEARNING_RATE = 0.05
WEIGHT_MIN = 0.25
WEIGHT_MAX = 4.0
USER_PRIORITY_FLOOR: float | None = None  # off by default

# --- Integrity ---
INTEGRITY_MODE: Literal["enforce", "audit"] = "enforce"
WATCHDOG_SECONDS = 120.0

# --- The process ---
IDLE_TICK_SECONDS = 300
MAX_TICKS_PER_HOUR = 60
MAX_TOKENS_PER_DAY = 2_000_000

# --- The body ---
BODY_CHANGE_MIN_TICKS = 20
BIRTH_BODY_PLAN: dict = {"parts": [{"part": "chat", "params": {}}]}

# --- Models (stage 4; stages 1-3 run on MockLLM) ---
SPECIALIST_MODEL = "claude-haiku-5-5"
REGULATOR_MODEL = "claude-haiku-5-5"
VERIFIER_MODEL = "claude-haiku-5-5"
MONITOR_MODEL = "claude-sonnet-5-5"
SPECIALIST_EFFORT = "low"

# --- Chat ---
WEB_HOST = "127.0.0.1"  # never other interfaces
WEB_PORT = 8765
