"""Relaxation (the decay of the peaks through a delay series): the rate R and the time T of every peak, to the analysis table."""
from __future__ import annotations

import os
import re

from . import register


def _job_dir(path_: str):
    m = re.match(r"^(.*/[^/]+)/PheasantNMR/[^/]+$", os.path.realpath(path_).replace(os.sep, "/"))
    return m.group(1) if m else None


def kind_of(spectrum: str) -> str:
    """The name of the rate that the experiment of this spectrum measures: R1, R2, R1rho, or R when it is not known (from the experiment type and the pulse program)."""
    d = _job_dir(spectrum or "")
    if not d:
        return "R"
    try:
        from ..exptype import classify
        from ..bruker import read_jcamp
        label = (classify(d) or {}).get("label", "").lower()
        prog = str(read_jcamp(os.path.join(d, "acqus")).get("PULPROG", "")).lower()
    except Exception:
        return "R"
    if "t1rho" in prog or "t1p" in prog or "r1rho" in prog:
        return "R1rho"
    if "t1" in label or "t1" in prog:
        return "R1"
    if "t2" in label or "t2" in prog or "cpmg" in prog:
        return "R2"
    return "R"


def suggest(req: dict):
    r = kind_of(req.get("spectrum", ""))
    if req.get("output") == "time":
        return (("T" + r[1:]) if r != "R" else "T", f"the time of the {r} experiment" if r != "R" else "")
    return (r, "from the experiment type" if r != "R" else "")


register(dict(
    id="relax", title="Relaxation", group="2d",
    needs=dict(spectra=">=3 with a delay each", peaks="traced"),
    outputs=[dict(key="rate", err="rate_err", label="rate R (s-1)", unit="1/s"), dict(key="time", err="time_err", label="time T (ms)", unit="ms")],
    suggest=suggest,
))
