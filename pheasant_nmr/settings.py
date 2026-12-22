"""Small settings of the person (not of a project), in ``settings.json`` beside ``session.json``: now the number of cores for the long steps."""
from __future__ import annotations

import json
import os

from . import session


def path() -> str:
    return os.path.join(os.path.dirname(session.path()), "settings.json")


def load() -> dict:
    try:
        d = json.load(open(path()))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def workers():
    """The number of worker processes the person chose, None when nothing is saved."""
    v = load().get("workers")
    return int(v) if isinstance(v, int) and v >= 1 else None


def save_workers(n: int) -> int:
    from .parallel import max_workers
    n, top = int(n), max_workers()
    if not 1 <= n <= top:
        raise ValueError(f"cores: 1 ... {top} (the physical cores; more does not make it faster)")
    d = load()
    d["workers"] = n
    os.makedirs(os.path.dirname(path()), exist_ok=True)
    tmp = path() + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=1)
    os.replace(tmp, path())
    return n


def sign_choice(pulprog: str):
    """the A / B choice of autoProcess for this pulse program, "A", "B" or None"""
    v = (load().get("sign_choice") or {}).get(str(pulprog).lower())
    return v if v in ("A", "B") else None


def save_sign_choice(pulprog: str, choice: str) -> None:
    if choice not in ("A", "B"):
        raise ValueError("choice: A or B")
    d = load()
    d.setdefault("sign_choice", {})[str(pulprog).lower()] = choice
    os.makedirs(os.path.dirname(path()), exist_ok=True)
    tmp = path() + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=1)
    os.replace(tmp, path())
