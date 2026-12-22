"""Is the aromatic ring range in the data?.

The research on ICV68 / ICV84 / ubiquitin (/path/to/software) showed that the ring CH of most projects were not in the processed
spectra at all: the 13C-HSQC processed with a 1H window ending at 7.0 ppm (ubiquitin) or 8.0 ppm (ICV68), a 13C-NOESY whose detected 1H stops at 7.0 ppm (no
strips of the ring protons). So before a ring is called "not assigned", the user is told what the data cover:

* ring protons 6.3 - 7.7 ppm (Phe, Tyr, Trp; His HD2 ~7.0), His HE1 up to 8.8 ppm; ring carbons 110 - 140 ppm (inside the 13C window, or folded into it, which
  is usable: the carbon is recovered by whole spectral widths);
* per spectrum: the 1H window of the processed spectrum (the detected one; for a NOESY also the indirect one) and the 13C window of the acquisition;
* the aromatic experiments ((HB)CB(CGCD)HD / HE, aromatic 13C-HSQC / TROSY, aromatic 13C-NOESY) present or not."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

RING_H = (6.3, 7.7)
HIS_HE1 = 8.8
RING_C = (110.0, 140.0)
AROMATIC_KINDS = ("AROHD", "AROHE", "HSQCARO", "NOESY13CARO")


def _axes(expdir: str):
    from .autoassign import tocsy_pick as TP
    from .ucsf import read_ucsf
    try:
        return read_ucsf(TP.find_ucsf(expdir)).axes
    except Exception:
        return None


def _covers(hi: float, lo: float, rng) -> str:
    """"full" / "partial" / "none" for the range rng = (lo, hi) inside the window [lo, hi]"""
    a, b = rng
    if lo <= a and hi >= b:
        return "full"
    if hi < a or lo > b:
        return "none"
    return "partial"


def check(project: str, lists: List[dict], seq: str) -> Optional[dict]:
    """``lists``: [dict(job, kind)] of the run; None when the sequence has no aromatic residue. Returns dict(residues, spectra [dict(job, kind, what, h, c, verdict)],
    aromatic_experiments, covered (bool: something in the data can give ring shifts), lines (text for the report / warnings))."""
    aro = sorted(set(a for a in seq if a in "FYWH"))
    if not aro:
        return None
    has_his = "H" in aro
    spectra, lines = [], []
    aro_exp = [l for l in lists if l.get("kind") in AROMATIC_KINDS]
    for l in lists:
        k = l.get("kind")
        if k not in ("HSQC13C", "NOESY13C") and k not in AROMATIC_KINDS:
            continue
        d = os.path.join(project, l["job"])
        ax = _axes(d)
        if not ax:
            spectra.append(dict(job=l["job"], kind=k, verdict="not processed", text="%s (%s): not processed yet" % (l["job"], k)))
            continue
        hs = [a for a in ax if a.label == "1H"]
        cs = [a for a in ax if a.label == "13C"]
        det = hs[-1]                                                     # the detected 1H is the last axis
        ind = hs[0] if len(hs) > 1 else None
        hwin = (det.hi_ppm, det.hi_ppm - det.sw_ppm)
        cov_h = _covers(hwin[0], hwin[1], RING_H)
        his_ok = hwin[0] >= HIS_HE1
        c = cs[0] if cs else None
        if c is not None:
            clo, chi = c.hi_ppm - c.sw_ppm, c.hi_ppm
            cov_c = "inside" if clo <= RING_C[0] and chi >= RING_C[1] else ("partly inside" if chi >= RING_C[0] else "folded")
        else:
            cov_c = "-"
        what = []
        what.append("1H window %.1f to %.1f ppm: ring protons (%.1f-%.1f) %s" % (hwin[0], hwin[1], RING_H[0], RING_H[1],
                                                                             {"full": "covered", "partial": "partly covered", "none": "NOT covered"}[cov_h]))
        if has_his and k in ("HSQC13C", "HSQCARO", "NOESY13C", "NOESY13CARO"):
            what.append("His HE1 (to %.1f) %s" % (HIS_HE1, "covered" if his_ok else "not covered"))
        if c is not None and k not in ("AROHD", "AROHE"):                 # the 13C of (HB)CB(CGCD)HD / HE is the CB, not a ring carbon
            what.append("13C window %.1f to %.1f ppm: ring carbons %s" % (chi, clo, cov_c))
        if ind is not None:
            iw = (ind.hi_ppm, ind.hi_ppm - ind.sw_ppm)
            what.append("indirect 1H %.1f to %.1f ppm: ring protons as NOE partners %s" % (iw[0], iw[1], {"full": "covered", "partial": "partly covered",
                                                                                                       "none": "NOT covered"}[_covers(iw[0], iw[1], RING_H)]))
        verdict = cov_h
        if k in ("NOESY13C",) and cov_h != "full":
            what.append("no strips of the ring protons (the detected 1H does not reach them)")
        if k == "HSQC13C" and cov_h != "full":
            what.append("reprocess with the 1H window to about 9 ppm to see the ring CH (folded in 13C)")
        spectra.append(dict(job=l["job"], kind=k, verdict=verdict, h_window=[round(hwin[0], 2), round(hwin[1], 2)], carbon=cov_c,
                            text="%s (%s): %s" % (l["job"], k, "; ".join(what))))
    covered = bool(aro_exp) or any(s["verdict"] == "full" for s in spectra if s["kind"] == "HSQC13C")
    names = {"F": "Phe", "Y": "Tyr", "W": "Trp", "H": "His"}
    lines.append("aromatic ring range (%s in the sequence): %s" % (", ".join(names[a] for a in aro),
                 "aromatic experiments %s" % ", ".join("%s (%s)" % (l["job"], l["kind"]) for l in aro_exp) if aro_exp else "no aromatic experiment ((HB)CB(CGCD)HD / HE, aromatic HSQC / NOESY)"))
    lines += ["  " + s["text"] for s in spectra]
    if not covered:
        lines.append("  the ring CH are not in the data as processed: ring atoms stay unassigned (red frames in the overview); this is the data, not a failed assignment")
    return dict(residues=aro, spectra=spectra, aromatic_experiments=[l["job"] for l in aro_exp], covered=covered, lines=lines)
