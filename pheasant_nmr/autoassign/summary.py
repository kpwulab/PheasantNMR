"""The assignment summary of a SpinWeave run: how many of the expected atoms have a shift (backbone N, H, CA, CB, C', HA; side-chain C and H;
NH2 of Asn / Gln), and, for every spectrum that took part, how many of its picked peaks the assignment explains (the matching rules of the writeback, ``writeback.label_peak``;
nothing is written). A spectrum with few explained peaks is worth a look (offsets, a wrong kind, a mirrored axis, many artefacts)."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import writeback as wb
from .template import TOPO, AROMATIC

MIN_P = 0.8


def _expected_side(aa: str):
    """(carbons, protons) expected beyond CA / CB for the aliphatic side chain of ``aa`` (the 13C-HSQC kind of CH groups): a CH2 has two proton shifts, a CH and a methyl one."""
    top = TOPO.get(aa, {})
    arom = set(AROMATIC.get(aa, ()))
    c = h = 0
    for car, nb in top.items():
        if car in ("CA", "CB") or car in arom:
            continue
        c += 1
        h += 2 if len(nb) == 2 else 1
    return c, h


def _is_assigned(x: dict) -> bool:
    """assigned (the third of confident / probable / assigned, docs/SIDECHAIN_V2.md): v2 side-chain rows: Pf >= 0.5 and (Pa >= 0.1 or an ambiguity set); else p >= 0.1"""
    if x.get("pf") is not None:
        return x["pf"] >= 0.5 and ((x.get("pa") or 0) >= 0.1 or x.get("status") == "ambiguous")
    return (x.get("p") or 0) >= 0.1


def completeness(rows: List[dict], side_rows: List[dict], nh2_rows: List[dict], seq: str, first: int, min_p: float = MIN_P) -> List[dict]:
    """[dict(atom, assigned, probable, assigned_any, expected)]: ``assigned`` = confident (p >= min_p; tentative NOESY-rescue rows not counted), ``probable`` p >= 0.5, ``assigned_any`` =
    assigned in the sense of the three numbers (p >= 0.1; v2 side chains: Pf >= 0.5 and Pa >= 0.1 or an ambiguity set)."""
    out = []
    byres = {r["residue"]: r for r in rows}
    nonpro = [first + i for i, a in enumerate(seq) if a != "P"]
    allres = [first + i for i in range(len(seq))]
    nongly = [first + i for i, a in enumerate(seq) if a != "G"]

    def bb(key, resl, label, pakey=None):
        a = n = pr = 0
        for r in resl:
            x = byres.get(r) or {}
            v = x.get(key)
            if v is None:
                continue
            p = (x.get("pa") or {}).get(pakey or key, x.get("p")) if key not in ("N", "H") else x.get("p")
            n += (p or 0) >= 0.1
            pr += (p or 0) >= 0.5 and not x.get("tentative")
            a += (p or 0) >= min_p and not x.get("tentative")
        out.append(dict(atom=label, assigned=a, probable=pr, expected=len(resl), assigned_any=n))
    bb("N", nonpro, "N (amide)")
    bb("H", nonpro, "H (amide)")
    bb("CA", allres, "CA")
    bb("CB", nongly, "CB")
    bb("CO", allres, "C'")

    def side(sel, keyf, label, expected):
        X = [x for x in side_rows if sel(x) and x.get("p") is not None]
        out.append(dict(atom=label, assigned=len({keyf(x) for x in X if x["p"] >= min_p}), probable=len({keyf(x) for x in X if x["p"] >= 0.5}), expected=expected,
                        assigned_any=len({keyf(x) for x in X if _is_assigned(x)})))
    side(lambda x: x["carbon"] == "CA" and x.get("H") is not None, lambda x: (x["residue"], x.get("tag") or ""), "HA", sum(2 if a == "G" else 1 for a in seq))
    ec = eh = 0
    for a in seq:
        c, h = _expected_side(a)
        ec, eh = ec + c, eh + h
    side(lambda x: x["carbon"] == "CB" and x.get("H") is not None, lambda x: (x["residue"], x.get("tag") or ""), "HB",
         sum(0 if a == "G" else (1 if TOPO.get(a, {}).get("CB") is not None and len(TOPO[a]["CB"]) != 2 else 2) for a in seq))
    arom = lambda x: (x["carbon"] in AROMATIC.get(seq[x["residue"] - first], ())) if 0 <= x["residue"] - first < len(seq) else False
    side(lambda x: x["carbon"] not in ("CA", "CB") and not arom(x), lambda x: (x["residue"], x["carbon"]), "side-chain C (beyond CB)", ec)
    side(lambda x: x["carbon"] not in ("CA", "CB") and not arom(x) and x.get("H") is not None, lambda x: (x["residue"], x["carbon"], x.get("tag") or ""), "side-chain H (beyond HB)", eh)
    nq = sum(1 for a in seq if a in "NQ")
    if nq:
        got = [x for x in (nh2_rows or []) if x.get("residue")]
        out.append(dict(atom="NH2 (Asn / Gln)", assigned=sum(1 for x in got if (x.get("p") or 0) >= min_p), probable=sum(1 for x in got if (x.get("p") or 0) >= 0.5), expected=nq, assigned_any=len(got)))
    return out


BACKBONE_KINDS = ("HSQC", "HNCA", "HNcoCA", "CBCANH", "CBCAcoNH", "HNCO", "HNcaCO", "HNCANNH")


def _points(project: str, job: str, kind: str, frames, off: dict):
    """(n, len(frames)) ppm of the peaks of a table, the offsets of the spectrum added"""
    from .. import peaktable as pt
    from .service import _expdir, _AXIS
    t = pt.load(_expdir(project, job))
    if not t or not t.get("peaks"):
        return np.zeros((0, len(frames)))
    axes = [d.get("axis") for d in t.get("dims", [])]
    col = wb.frame_columns(axes, kind, frames, _AXIS)
    P = [[float(q["pos"][col[f]]["ppm"]) + wb._off(off, f) for f in frames] for q in t["peaks"] if len(q.get("pos") or []) == len(axes) and all(x.get("ppm") is not None for x in q["pos"])]
    return np.array(P).reshape(-1, len(frames))


def peak_counts(project: str, lists: List[dict], result_like: dict, offsets_by_job: Dict[str, dict], seq: str, first: int, min_p: float = 0.5, nh2_rows: Optional[List[dict]] = None,
                nh2_offsets: Optional[Dict[str, dict]] = None) -> List[dict]:
    """For every spectrum (``lists`` = [dict(job, kind)]): the picked peaks in three classes: **explained** (every dimension on an assigned atom), **unused** (a
    real peak the assignment did not use: its N / H sits on a peak of the 15N-HSQC, assigned or not; 13C-edited: its C / H on a peak of the 13C-HSQC), **noise** (on no HSQC peak: noise or
    an artefact). NH2 protons count as HSQC peaks, in the NH-selective spectra at their NHD offset (``nh2_offsets``). NOESY tables: explained is left to autoNOE (``strip_only`` = on an
    assigned strip). The older fields stay: ``strip_only`` (on an assigned strip, not explained) and ``none`` (on no assigned strip)."""
    from .. import peaktable as pt
    from .model import EXPERIMENTS
    from .service import _expdir, _AXIS
    A = wb.Assigned(result_like, seq, first, min_p)
    nh2xy = [(x["N"], h) for x in (nh2_rows or []) if x.get("residue") and (x.get("p") or 0) >= 0.8 for h in (x["H1"], x["H2"])]
    ref15 = ref13 = None                                                   # every peak of the 15N-HSQC / 13C-HSQC: where a real peak can be
    for u in lists:
        try:
            if u["kind"] == "HSQC":
                ref15 = _points(project, u["job"], "HSQC", EXPERIMENTS["HSQC"], {k: v for k, v in (offsets_by_job.get(u["job"]) or {}).items() if k != "note"})
            elif u["kind"] == "HSQC13C":
                ref13 = _points(project, u["job"], "HSQC13C", EXPERIMENTS["HSQC13C"], {k: v for k, v in (offsets_by_job.get(u["job"]) or {}).items() if k != "note"})
        except Exception:
            pass
    pairs = [(x["N"], x["H1"], x["H2"]) for x in (nh2_rows or []) if "N" in x]

    def real15(n, h, kind):
        if ref15 is not None and len(ref15):
            fr = list(EXPERIMENTS["HSQC"])
            nn, hh = ref15[:, fr.index("N")], ref15[:, fr.index("H")]
            if np.any((np.abs(nn - n) <= 0.3) & (np.abs(hh - h) <= 0.03)):
                return True
        o = (nh2_offsets or {}).get(kind) or {}
        if o.get("applied"):
            for pn, h1, h2 in pairs:
                for hp, w in ((h1, "1"), (h2, "2")):
                    if abs(pn + o.get("dN" + w, o.get("dN", 0.0)) - n) <= 0.3 and abs(hp + o.get("dH" + w, o.get("dH", 0.0)) - h) <= 0.03:
                        return True
        return False

    def real13(c, h):
        if ref13 is None or not len(ref13):
            return True
        fr = list(EXPERIMENTS["HSQC13C"])
        return bool(np.any((np.abs(ref13[:, fr.index("CALI")] - c) <= 0.4) & (np.abs(ref13[:, fr.index("H")] - h) <= 0.03)))
    out = []
    for u in lists:
        kind, job = u["kind"], u["job"]
        row = dict(job=job, kind=kind, peaks=0, full=0, strip_only=0, none=0, unused=0, noise=0, note="")
        try:
            t = pt.load(_expdir(project, job))
        except Exception as e:
            row["note"] = "no peak table (%s)" % e
            out.append(row)
            continue
        if not t or not t.get("peaks"):
            row["note"] = "no peaks"
            out.append(row)
            continue
        frames = EXPERIMENTS.get(kind)
        axes = [d.get("axis") for d in t.get("dims", [])]
        try:
            col = wb.frame_columns(axes, kind if kind in wb.EXPECT else kind, frames, _AXIS)
        except Exception as e:
            row["note"] = str(e)
            out.append(row)
            continue
        off = {k: v for k, v in (offsets_by_job.get(job) or {}).items() if k != "note"}
        for q in t["peaks"]:
            pos = q.get("pos") or []
            if len(pos) != len(axes) or any(x.get("ppm") is None for x in pos):
                continue
            row["peaks"] += 1
            vals = {fr: float(pos[col[fr]]["ppm"]) + wb._off(off, fr) for fr in frames}
            hh = vals["HALI"] if (kind == "HCCHTOCSY" and wb.HCCH_ON == "F1") else vals.get("H")            # HCCH-TOCSY: the carbon's proton is the indirect one
            real = (real13(vals["CALI"], hh) if "CALI" in vals and kind in ("HSQC13C", "HCCHTOCSY", "CCHTOCSY", "NOESY13C") else
                    real15(vals["N"], vals["H"], kind) if "N" in vals else True)
            if kind in ("NOESY", "NOESY13C"):
                on = A.root_near(vals["N"], vals["H"]) if kind == "NOESY" else A.group_near(vals["CALI"], vals["H"])
                row["strip_only" if on else "none"] += 1
                if not on:
                    row["unused" if real else "noise"] += 1
                continue
            a = wb.label_peak(A, kind, vals, axes, col)
            if a is None and kind == "HSQC" and nh2xy and any(abs(vals["N"] - n_) <= 0.3 and abs(vals["H"] - h_) <= 0.03 for n_, h_ in nh2xy):
                row["full"] += 1                                                    # a side-chain NH2 proton that the NH2 step gave a residue
                row["nh2"] = row.get("nh2", 0) + 1
            elif a is None:
                row["none"] += 1
                row["unused" if real or kind in ("HSQC", "HSQC13C") else "noise"] += 1
            elif a.get("dims") and all(d is not None for d in a["dims"]):
                row["full"] += 1
            else:
                row["strip_only"] += 1
                row["unused"] += 1
        n = max(row["peaks"], 1)
        if kind in BACKBONE_KINDS and row["peaks"] and row["full"] / n < 0.5:                # every peak of these should belong to an assigned amide
            row["level"], row["note"] = "warning", "fewer than half of the peaks explained: check the offsets, the kind of experiment, the axis orientation or the picking (artefacts)"
        elif kind in ("NOESY", "NOESY13C") and row["peaks"] and row["strip_only"] / n < 0.5:
            row["level"], row["note"] = "warning", "fewer than half of the peaks on an assigned strip: check the offsets or the axis orientation"
        elif kind not in BACKBONE_KINDS and kind not in ("NOESY", "NOESY13C") and row["peaks"] and row["full"] / n < 0.2:
            row["level"], row["note"] = "note", "few peaks explained: normal while the side chains are incomplete; check the offsets if the side chains are done"
        else:
            row["level"] = "ok"
        out.append(row)
    return out
