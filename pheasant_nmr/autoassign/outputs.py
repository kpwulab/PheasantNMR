"""What an assignment run writes: a CSV table by residue, the assigned HSQC peaks as a Pheasant NMR peak table (and so as a Sparky / POKY ``.list``, NEF, ...), and a JSON summary."""
from __future__ import annotations

import csv
import json
import os
from typing import Optional

from .. import peakio, peaktable as pt
from .backbone import BackboneResult, classify

COLUMNS = ["residue", "aa", "N", "H", "p", "class", "consensus", "root"]


def write_csv(res: BackboneResult, path: str, first: int = 1) -> None:
    """One row for every residue: number, letter, N and H of its HSQC peak, probability, class, consensus fraction of the runs, root number."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for r in res.rows(first):
            w.writerow([r["residue"], r["aa"], "" if r["N"] is None else "%.3f" % r["N"], "" if r["H"] is None else "%.4f" % r["H"], "" if r["p"] is None else "%.3f" % r["p"], r["cls"],
                        "" if r["consensus"] is None else "%.2f" % r["consensus"], "" if r["root"] is None else r["root"]])


def to_peak_table(res: BackboneResult, first: int = 1, min_p: float = 0.5) -> dict:
    """The assigned HSQC peaks (probability >= ``min_p``) as a Pheasant NMR peak table: dims 1H, 15N; label ``M1N-H``; the probability and its class are in the notes."""
    t = pt.new_table(dims=[dict(axis="1H"), dict(axis="15N")], name="autoassign")
    for r in res.rows(first):
        if r["p"] is None or r["p"] < min_p:
            continue
        q = pt.new_peak(len(t["peaks"]) + 1, [r["H"], r["N"]], label="%s%dN-H" % (r["aa"], r["residue"]))
        q["notes"] = "autoassign p=%.2f (%s)" % (r["p"], classify(r["p"]))
        q["origin"] = dict(kind="autoassign", method="backbone")
        t["peaks"].append(q)
    return t


def write_poky(res: BackboneResult, path: str, first: int = 1, min_p: float = 0.5) -> int:
    """The assigned peaks as a Sparky / POKY ``.list`` (w1 = 15N, w2 = 1H). Returns the number of peaks written."""
    t = to_peak_table(res, first, min_p)
    text, _ = peakio.write_poky(t)
    with open(path, "w") as fh:
        fh.write(text)
    return len(t["peaks"])


def write_json(res: BackboneResult, path: str, params: Optional[dict] = None) -> None:
    doc = dict(format="pheasant-autoassign-backbone", params=params or {}, summary=res.summary(), offsets_13c=res.offsets, warnings=res.warnings, calibration=res.calibration, n_roots=int(len(res.roots)),
               n_assigned=int(len(res.decision)))
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1)
