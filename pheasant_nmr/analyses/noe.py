"""Peak ratios (experimental / reference of two spectra). The name proposed for the analysis table is hetNOE when the pair is a heteronuclear NOE."""
from __future__ import annotations

import os
import re

from . import register


def hetnoe_pair(reference: str, experimental: str):
    """Is this pair of spectra a heteronuclear NOE (reference = without saturation, experimental = with)? Returns a short description, or None when it is not known to be one.
    Known: the ``<job>-REF-PheasantNMR.ucsf`` and ``<job>-NOE-PheasantNMR.ucsf`` that Pheasant NMR writes for an interleaved hetNOE (same job); or two experiments that both run a
    ``hsqcnoe`` pulse program (the two halves of a TopSpin split)."""
    def job_of(p):
        m = re.match(r"^(.*)/([^/]+)/PheasantNMR/([^/]+)$", os.path.realpath(p).replace(os.sep, "/"))
        return (m.group(1), m.group(2), m.group(3)) if m else (None, None, os.path.basename(p))
    pr, jr, nr = job_of(reference)
    pe, je, ne = job_of(experimental)
    if jr and jr == je and pr == pe and re.match(rf"^{re.escape(jr)}-REF-PheasantNMR\.ucsf$", nr) and re.match(rf"^{re.escape(je)}-NOE-PheasantNMR\.ucsf$", ne):
        return "interleaved hetNOE of job " + jr
    if jr and je and jr != je:
        try:
            from ..bruker import read_jcamp
            pp = [str(read_jcamp(os.path.join(a, b, "acqus")).get("PULPROG", "")).lower() for a, b in ((pr, jr), (pe, je))]
            if all("hsqcnoe" in x for x in pp):
                return f"hetNOE: jobs {jr} (reference) and {je} (saturated)"
        except OSError:
            pass
    return None


def suggest(req: dict):
    what = hetnoe_pair(req.get("reference", ""), req.get("experimental", ""))
    return ("hetNOE", what) if what else ("ratio", "")


register(dict(
    id="noe", title="Peak ratios", group="2d",
    needs=dict(spectra=2, roles=("reference", "experimental"), peaks="pair"),
    outputs=[dict(key="value", err="err", label="ratio", unit="")],
    suggest=suggest,
))
