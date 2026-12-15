"""Invented parts (the designer's addition).

`morphology` may invent a part the palette doesn't have: a name, a kind (a sense or an
effector), what it does, and its Python code. The machinery checks the code without
running it (it must parse and define the part's function) and adds the part to the
palette, reach "invented", logging the full code. The central modeler can then decide to
grow it like any part, but an invented part's code runs only after the designer has read
it and approved it: growing one (or moving it to changed code) is a request that waits for
/approve. By the designer's choice, approved code runs unsandboxed, inside the agent's own
process.

The contract an invented part's code must meet:
- a sense defines `sense(ctx)`, called every tick; what it returns is the reading.
- an effector defines `act(input, ctx)`, called when `action` uses it (verb "use", with the
  part's name and a text input); what it returns is the result.
`ctx` is a dict: the tick, the local time, the part's name and the world folder.
"""
from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import re
from typing import Any

from agent import config

INVENT_VERB = "invent"
USE_VERB = "use"
FUNCTION = {"sense": ("sense", 1), "act": ("act", 2)}  # the function a kind defines, and its arguments
NAME = re.compile(r"^[a-z][a-z0-9_]{1,31}$")


def code_hash(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]


def check(part: str, kind: str, does: str, code: str, taken: set[str]) -> str | None:
    """Why an invention can't be added to the palette, or None. The code is parsed, never run."""
    if not config.INVENTION:
        return "invention is off (INVENTION in config.py)"
    if not NAME.fullmatch(part):
        return "a part's name is 2 to 32 lowercase letters, digits or underscores, starting with a letter"
    if part in taken:
        return f"{part} is already a palette part the agent did not invent"
    if kind not in FUNCTION:
        return 'kind is "sense" or "act"'
    if not does.strip() or len(does) > 300:
        return "what it does is said in 1 to 300 characters"
    if not code.strip() or len(code) > config.INVENTED_MAX_CODE_CHARS:
        return f"its code is 1 to {config.INVENTED_MAX_CODE_CHARS} characters"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"its code does not parse: {exc.msg} (line {exc.lineno})"
    name, n = FUNCTION[kind]
    fn = next((d for d in tree.body if isinstance(d, ast.FunctionDef) and d.name == name), None)
    if fn is None:
        return f"a {'sense' if kind == 'sense' else 'effector'} defines {name}({', '.join(['input', 'ctx'][-n:])}) at the top level"
    if len(fn.args.args) != n:
        return f"{name} takes {n} argument{'s' if n > 1 else ''}"
    return None


def load(code: str, part: str) -> dict[str, Any]:
    """Run the module's top level, unsandboxed, as the designer chose. Only approved code gets here."""
    namespace: dict[str, Any] = {"__name__": f"invented_{part}"}
    exec(compile(code, f"<invented part {part}>", "exec"), namespace)  # noqa: S102 (approved by the designer)
    return namespace


_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="invented")


def call(fn: Any, *args: Any) -> Any:
    """Call an invented part's function; give up waiting after INVENTED_TIMEOUT_SECONDS (the
    thread can't be stopped, but the tick goes on)."""
    return _POOL.submit(fn, *args).result(timeout=config.INVENTED_TIMEOUT_SECONDS)


def bounded(value: Any) -> Any:
    """What a part returned, made loggable and cut to INVENTED_OUTPUT_CHARS."""
    limit = config.INVENTED_OUTPUT_CHARS
    try:
        text = json.dumps(value, default=str)
    except (TypeError, ValueError):
        text = json.dumps(str(value))
    if len(text) <= limit:
        return json.loads(text)
    return {"text": (value if isinstance(value, str) else text)[:limit], "cut": True}
