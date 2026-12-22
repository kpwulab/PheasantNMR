"""The autoNOE tab of the page, and the NOESY step of SpinWeave: the NOESY peak tables of a project are assigned with the help of a template structure.

    list_tables(project)           the NOESY tables of the project (kind guessed), and whether a SpinWeave result is there to inherit
    run(project, body)             assign; ``body.source`` = ``spinweave`` (the assigned atoms, the offsets of every spectrum and the sequence of the last SpinWeave run) or ``table`` (a shift
                                   table of nuclei shifts that is given: NEF, BMRB NMR-STAR, Sparky / Poky resonance list or CSV, and the sequence)
    run_with(...)                  the same without the body: what SpinWeave calls
    load_result(project)           the last run of the project (``<project>/PheasantNMR/autonoe.json``)
    export(project, fmt)           the assignments as CSV
    writeback(project, body)       the partner atom of every assigned NOE peak into the peak tables (preserve / ignore known assignments)

The template structure is required (without it there is nothing to guess from). Nothing in a peak table is changed except by ``writeback``.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np

from .. import paths, peaktable as pt
from ..autoassign import noesy as N, shifts_io, sidechain13c as S13, template as T, writeback as wb
from ..autoassign import service as aas
from ..autoassign.model import EXPERIMENTS

RESULT_NAME = "autonoe.json"
FORMAT = "pheasant-autonoe-run"
NOE_KINDS = ("NOESY", "NOESY13C", "NOESY4D_CN", "NOESY4D_CC", "NOESY4D_NN")       # the 4D NOESY peak tables (nus4d picking, saved to the experiment's peak table)
KINDS_4D = ("NOESY4D_CN", "NOESY4D_CC", "NOESY4D_NN")
KIND_LABELS = [dict(kind="NOESY", label="15N-NOESY-HSQC"), dict(kind="NOESY13C", label="13C-NOESY-HSQC"), dict(kind="NOESY4D_CN", label="4D 13C/15N NOESY (CH to NH)"),
               dict(kind="NOESY4D_CC", label="4D 13C/13C NOESY (CH to CH)"), dict(kind="NOESY4D_NN", label="4D 15N/15N NOESY (NH to NH)")]


def _res4d(expdir: str):
    """(heavy-atom sigma, 1H sigma) of the source pair of a 4D NOESY: half a point of its F1 / F2 axes (positions refined between points), at least 0.3 / 0.02 ppm; the defaults
    without the cube"""
    try:
        from ..nus4d import service as S4
        from ..ucsf import read_ucsf
        import struct
        f = S4.output_path(expdir)
        raw = open(f, "rb").read(180 + 2 * 128)
        nd = raw[10]
        ax = []
        for i in range(2):
            o = 180 + 128 * i
            nuc, _, n, size, bsize, obs, sw, center = struct.unpack(">6s h 3I 3f", raw[o:o + 32])
            ax.append(sw / obs / n)
        return max(0.3, 0.5 * ax[0]), max(0.02, 0.5 * ax[1])
    except Exception:
        return 0.3, 0.02


def guess_4d(expdir: str, table: dict) -> Optional[str]:
    """the kind of a 4D NOESY table: from the axes of the table (F4 detected 1H, F3 detected heavy atom, F2 source 1H, F1 source heavy atom)"""
    ax = [d.get("axis") for d in (table or {}).get("dims", [])]
    if len(ax) != 4:
        return None
    src, det = ax[3], ax[1]
    return {("13C", "15N"): "NOESY4D_CN", ("13C", "13C"): "NOESY4D_CC", ("15N", "15N"): "NOESY4D_NN"}.get((src, det))
MIN_MATCH = 0.15                       # at least this share of the peaks of a table must sit on an assigned strip (after the offsets) for the table to be used
OWN = ("spinweave", "autonoe")


def result_path(project: str) -> str:
    return os.path.join(paths.out_dir(project), RESULT_NAME)


def load_result(project: str) -> Optional[dict]:
    p = result_path(project)
    if not project or not os.path.isfile(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def list_tables(project: str) -> dict:
    """``dict(jobs=[...], spinweave=dict(sequence, first, n_residues, saved) or None)``: the tables of the project that can be NOESY lists, and the SpinWeave result that can be inherited."""
    base = aas.list_tables(project)
    jobs = [j for j in base["jobs"] if j["kind"] in NOE_KINDS or (j.get("guess") in NOE_KINDS) or j["ndim"] in (3, 4)]
    for j in jobs:                                                     # a 4D NOESY table: its kind from its axes
        if j["ndim"] == 4:
            try:
                g = guess_4d(aas._expdir(project, j["job"]), pt.load(aas._expdir(project, j["job"])))
            except Exception:
                g = None
            if g:
                j["guess"] = g
                if j.get("kind") not in NOE_KINDS:
                    j["kind"] = g
    sw = aas.load_result(project)
    return dict(jobs=jobs, kinds=KIND_LABELS,
                spinweave=None if not sw else dict(sequence=sw["inputs"]["sequence"], first=sw["inputs"]["first"], n_residues=len(sw["result"]["rows"]), saved=sw.get("saved"),
                                                   side_chains=bool(sw["result"].get("sidechain"))), setup=load_setup(project))


SETUP_NAME = "autonoe-setup.json"


def load_setup(project: str) -> Optional[dict]:
    p = os.path.join(paths.out_dir(project), SETUP_NAME) if project else ""
    try:
        return json.load(open(p)) if p and os.path.isfile(p) else None
    except (OSError, ValueError):
        return None


def save_setup(project: str, body: dict) -> dict:
    doc = dict(format="pheasant-autonoe-setup", updated=time.strftime("%Y-%m-%dT%H:%M:%S"), **{k: body.get(k) for k in ("source", "sequence", "first", "jobs", "options", "structure_name", "chain")})
    p = os.path.join(paths.out_dir(project), SETUP_NAME)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(doc, fh, indent=1)
    os.replace(p + ".tmp", p)
    return doc


def _trosy_corners(project: str, d: str):
    """the TROSY / HSQC corners (trosy.corners) between the 15N-HSQC of the SpinWeave result and the NOESY in ``d``"""
    try:
        from .. import trosy as TR
        hj = ((aas.load_result(project) or {}).get("result") or {}).get("hsqc_job")
        return TR.corners(aas._expdir(project, hj), d) if hj else []
    except Exception:
        return []


def estimate_offsets(table: dict, kind: str, A: wb.Assigned, corners=None) -> dict:
    """The offsets (ppm) to add to the axes of a NOESY table so that its strips sit on the assigned atoms of the shift table: the 15N and 1H of the amide strips on the HSQC roots, the 13C and 1H
    of the 13C strips on the CH groups (``sidechain13c.align_offset``, +-5 ppm in 13C, +-2 ppm in 15N, +-0.1 in 1H). Returns ``dict(offsets, matched, total)``."""
    frames = EXPERIMENTS[kind]
    axes = [d.get("axis") for d in table.get("dims", [])]
    col = wb.frame_columns(axes, kind, frames, aas._AXIS)
    pts = []
    for q in table.get("peaks", []):
        pos = q.get("pos") or []
        if len(pos) == len(axes) and all(x.get("ppm") is not None for x in pos):
            pts.append([float(pos[col["N" if kind == "NOESY" else "CALI"]]["ppm"]), float(pos[col["H"]]["ppm"])])
    pts = np.array(pts)
    if kind == "NOESY":
        ref = np.array([[n, h] for _, n, h, _ in A.roots])
        span, tol = (2.0, 0.1), (0.3, 0.02)
    else:
        ref = np.array([[c, h] for c, h, *_ in A.groups])
        span, tol = (5.0, 0.1), (0.3, 0.02)
    if not len(pts) or not len(ref):
        return dict(offsets={}, matched=0, total=len(pts))
    c0 = (0.0, 0.0)
    if kind == "NOESY" and corners:                                     # a TROSY NOESY against HSQC roots (or the reverse): the corner the data prefer first (trosy.py)
        from .. import trosy as TR
        c0, _n, _n0 = TR.best_shift(pts, ref, corners)
    dc, dh, n, _ = S13.align_offset(pts + np.array(c0), ref, tol=tol, span=span, step=(0.05, 0.005))
    dc, dh = dc + c0[0], dh + c0[1]
    return dict(offsets=({"N": dc, "H": dh} if kind == "NOESY" else {"CALI": dc, "H": dh}), matched=int(n), total=int(len(pts)), trosy_corner=c0 if c0 != (0.0, 0.0) else None)


def _window_of(expdir: str, kind: str):
    from .. import folding as FD
    return FD.proc_window(expdir, "13C" if kind == "NOESY13C" else "15N")


def _unfold_table(t: dict, kind: str, A, win, warnings: list, job: str) -> dict:
    """the heavy-atom shifts of a 3D NOESY table back to the true ones when its window is narrower than the assigned roots / CH groups (folding.unfold; the table on disk
    keeps the positions of the spectrum). The attached 1H is the detected one (the first 1H of the table)."""
    from .. import folding as FD
    if not win or kind not in ("NOESY", "NOESY13C"):
        return t
    ref = np.array([(c, h) for c, h, *_ in A.groups]) if kind == "NOESY13C" else np.array([(n, h) for _, n, h, _ in A.roots])
    if not len(ref) or (ref[:, 0].max() <= win[0] + 0.3 and ref[:, 0].min() >= win[0] - win[1] - 0.3):
        return t
    axes = [d.get("axis") for d in t.get("dims", [])]
    nuc = "13C" if kind == "NOESY13C" else "15N"
    if nuc not in axes or "1H" not in axes:
        return t
    ix, ih = axes.index(nuc), axes.index("1H")
    P = [p for p in t.get("peaks", []) if len(p.get("pos") or []) == len(axes) and p["pos"][ix].get("ppm") is not None and p["pos"][ih].get("ppm") is not None]
    x = np.array([p["pos"][ix]["ppm"] for p in P], float)
    h = np.array([p["pos"][ih]["ppm"] for p in P], float)
    xt, moved = FD.unfold(x, h, ref, win, (float(ref[:, 0].min()), float(ref[:, 0].max())))
    if not moved:
        return t
    import copy
    t2 = copy.deepcopy(t)
    P2 = [p for p in t2.get("peaks", []) if len(p.get("pos") or []) == len(axes) and p["pos"][ix].get("ppm") is not None and p["pos"][ih].get("ppm") is not None]
    for p, v in zip(P2, xt):
        p["pos"][ix]["ppm"] = float(v)
    warnings.append("job %s (%s): %s window %.1f - %.1f ppm; %d peaks unfolded onto the assigned %s" % (job, kind, nuc, win[0] - win[1], win[0], moved, "CH groups" if nuc == "13C" else "amides"))
    return t2


def run_with(project: str, *, seq: str, first: int, result_like: dict, offsets_by_job: Optional[dict], lists: List[dict], structure: dict, options: Optional[dict] = None,
             source_note: str = "", prior=None, prior_source: str = "", refs: Optional[dict] = None, windows: Optional[dict] = None) -> dict:
    """The assignment (see the module text). ``result_like``: ``rows`` + ``sidechain`` (a SpinWeave result, or ``shifts_io.to_result``); ``offsets_by_job``: the offsets of every spectrum by job (None:
    estimated from the strips); ``lists``: ``[dict(job, kind)]``; ``structure``: ``dict(text, chain, name, source)``; ``prior``: the predicted shifts of the protons that are not assigned (``{(residue, NEF atom):
    [(value, sigma)]}``, else the typical shifts)."""
    o = options or {}
    min_p = float(o.get("min_p", 0.5))
    r_cut = float(o.get("r_cut", N.R_CUT))
    if not (structure or {}).get("text"):
        raise ValueError("autoNOE needs the template structure (a PDB / mmCIF file): the NOE peaks are assigned from the distances of the structure")
    bad = [x for x in lists if x.get("kind") not in NOE_KINDS]
    if bad or not lists:
        raise ValueError("choose at least one NOESY table (15N-NOESY-HSQC, 13C-NOESY-HSQC or a 4D NOESY)")
    A = wb.Assigned(result_like, seq, first, min_p)
    if not A.roots and not A.groups:
        raise ValueError("no assigned atoms: the shift table has no amide N, H and no CH groups, or the SpinWeave result has none above the probability %.2f" % min_p)
    t0 = time.time()
    sites, info = T.build_sites(structure["text"], structure.get("chain") or None, seq, first)
    if not sites:
        raise ValueError("the template structure gave no proton sites")
    if prior is None:
        from ..autoassign import typical
        prior, prior_source = typical.prior(seq, first), "typical shifts of the amino acids (no prediction given)"
    R6 = T.r6_matrix(sites)
    if o.get("stereo_free"):                                            # (with the stereo swap): the partners of a Val / Leu methyl do not depend on which methyl is called 1 or 2
        R6, _pairs = T.prochiral_union(sites, R6)
    M = N.Model(sites, R6, A, prior)
    peaks, used, warnings, offs_out = [], [], [], {}
    for u in lists:
        d = aas._expdir(project, u["job"])
        t = pt.load(d)
        if not t or not t.get("peaks"):
            raise ValueError("job %s has no saved peak table" % u["job"])
        if u["kind"] in KINDS_4D:                                       # a 4D NOESY: its own frame (processed apart, often referenced differently): always measured from its peaks
            est = N.offsets4d(t, u["kind"], A)
            off = {k: est[k] for k in ("Hd", "Xd", "Hs", "Xs")}
            note = "4D offsets measured: detected side %d, source side %d of %d sampled peaks on assigned groups" % (est["matched_det"], est["matched_src"], est["n"])
            if est["n"] and min(est["matched_det"], est["matched_src"]) < MIN_MATCH * est["n"]:
                warnings.append("job %s (%s): few peaks on assigned groups after the offsets (%s): check that the 4D belongs to this sample" % (u["job"], u["kind"], note))
            offs_out[u["job"]] = dict(off, note=note)
            htol, dsig = _res4d(d)                                       # the precision of the source pair from the points of the 4D (R3: tolerances from the spectrum)
            pk = N.peaks_from_table4d(t, u["kind"], u["job"], A, off, heavy_tol=htol, delta_sig=dsig)
            peaks += pk
            used.append(dict(job=u["job"], kind=u["kind"], n_peaks=len(pk), on_strips=sum(1 for p_ in pk if p_["strip"])))
            continue
        if offsets_by_job is not None and u["job"] in offsets_by_job:
            off = offsets_by_job.get(u["job"], {})
            note = "offsets of SpinWeave"
        else:
            est = estimate_offsets(t, u["kind"], A, _trosy_corners(project, d) if u["kind"] == "NOESY" else None)
            off, note = est["offsets"], "offsets estimated: %d of %d peaks on an assigned strip" % (est["matched"], est["total"])
            if est.get("trosy_corner"):
                note += "; TROSY / HSQC corner 15N %+.2f / 1H %+.3f ppm" % tuple(est["trosy_corner"])
            if est["total"] and est["matched"] < MIN_MATCH * est["total"]:
                warnings.append("job %s (%s): only %d of %d peaks sit on an assigned strip even after the offsets were estimated (%s): the shift table and this spectrum may not belong together" % (u["job"], u["kind"], est["matched"], est["total"], ", ".join("%s %+.3f" % kv for kv in off.items())))
        offs_out[u["job"]] = dict(off, note=note)
        t = _unfold_table(t, u["kind"], A, (windows or {}).get(u["job"]) or _window_of(d, u["kind"]), warnings, u["job"])     # a narrower heavy-atom window (folded)
        pk = N.peaks_from_table(t, u["kind"], u["job"], A, off, EXPERIMENTS[u["kind"]], aas._AXIS)
        peaks += pk
        used.append(dict(job=u["job"], kind=u["kind"], n_peaks=len(pk), on_strips=sum(1 for p_ in pk if p_["strip"])))
    res = N.assign(M, peaks, r_cut=r_cut)
    classify(res, peaks, refs)
    missing = N.missing_contacts(M, res["peaks"])
    for kind, v in res["summary"]["by_kind"].items():
        if v["rho"] is not None and v["rho"] < 0.2:
            warnings.append("%s: the heights of the assigned peaks do not follow the distances (Spearman %+.2f; an NOE gets weaker with r^-6): treat these assignments as candidates, or check the template and the mixing time" % (kind, v["rho"]))
    s = res["summary"]
    out = dict(format=FORMAT, version=1, saved=time.strftime("%Y-%m-%dT%H:%M:%S"),
               inputs=dict(source=source_note, sequence=seq, first=first, structure=dict(name=structure.get("name"), chain=structure.get("chain"), **info), lists=used,
                           options=dict(min_p=min_p, r_cut=r_cut, stereo_free=bool(o.get("stereo_free"))), prior=prior_source),
               result=dict(summary=s, peaks=res["peaks"], missing=missing, offsets=offs_out, warnings=warnings, template=info, assigned_atoms=dict(roots=len(A.roots), groups=len(A.groups)), assigned=result_like,
                           seconds=round(time.time() - t0, 1)))
    p = result_path(project)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(out, fh)
    os.replace(p + ".tmp", p)
    return out


def run(project: str, body: dict) -> dict:
    """``body``: ``source`` (``spinweave`` | ``table``), ``lists`` [{job, kind}], ``structure`` {text, chain, name, source}, ``options`` {min_p, r_cut}; for ``table``: ``shifts`` {text} and ``sequence``, ``first``."""
    source = body.get("source") or "spinweave"
    st = body.get("structure") or {}
    if not st.get("text"):
        raise ValueError("autoNOE needs the template structure: choose a PDB / mmCIF file")
    if source == "spinweave":
        sw = aas.load_result(project)
        if not sw:
            raise ValueError("there is no SpinWeave result in this project: run SpinWeave first, or give a shift table")
        seq, first = sw["inputs"]["sequence"], int(sw["inputs"]["first"])
        result_like = dict(rows=sw["result"]["rows"], sidechain=sw["result"].get("sidechain"))
        offsets = {x["job"]: x.get("offsets") or {} for x in sw["result"].get("spectra", [])}
        note = "the SpinWeave result of %s" % sw.get("saved", "")
    elif source == "table":
        seq = aas.clean_sequence(body.get("sequence", ""))
        first = int(body.get("first") or 1)
        shifts, names, notes = shifts_io.read_shifts((body.get("shifts") or {}).get("text", ""))
        result_like, warn = shifts_io.to_result(shifts, names, seq, first)
        offsets = None
        note = "a shift table (%s; %d atoms)%s" % (notes[0], len(shifts), ("; " + "; ".join(warn[:3])) if warn else "")
    else:
        raise ValueError("source: spinweave | table")
    pr = dict(type="structure", text=st["text"], chain=st.get("chain") or None, source=st.get("source") or "crystal", name=st.get("name") or "")
    try:
        prior, psrc = aas.side_chain_prior(project, dict(predictor=pr), seq, first)
    except Exception as e:                                           # no S2CS model here: the typical shifts guess the protons that are not assigned
        prior, psrc = None, "typical shifts (S2CS prediction not available: %s)" % e
    refs = None
    if source == "spinweave":                                        # the 15N- / 13C-HSQC of the SpinWeave run: where a real peak can be (explained / unused / noise)
        from ..autoassign import summary as SUM
        from ..autoassign.model import EXPERIMENTS as EX
        refs = {}
        for u in sw["inputs"].get("lists") or []:
            k = {"HSQC": "NOESY", "HSQC13C": "NOESY13C"}.get(u["kind"])
            if k:
                try:
                    P = SUM._points(project, u["job"], u["kind"], EX[u["kind"]], {a: v for a, v in (offsets.get(u["job"]) or {}).items() if a != "note"})
                    fr = list(EX[u["kind"]])
                    refs[k] = P[:, [fr.index("N" if k == "NOESY" else "CALI"), fr.index("H")]]
                except Exception:
                    pass
    return run_with(project, seq=seq, first=first, result_like=result_like, offsets_by_job=offsets, lists=body.get("lists") or [], structure=st, options=body.get("options"), source_note=note,
                    prior=prior, prior_source=psrc, refs=refs)


def classify(res: dict, peaks: List[dict], refs: Optional[dict]):
    """explained / unused / noise per experiment (as in the SpinWeave summary): **explained** = a partner from the template (p >= 0.1) or a diagonal peak; **unused** = a real peak
    without a partner: on an assigned strip but not explained by the template, or on a peak of the 15N- / 13C-HSQC that is not assigned; **noise** = on no HSQC peak. Without the HSQC
    (a shift table as the source) unused and noise are not told apart (noise = None)."""
    pos = {(q["job"], q["id"]): q.get("root") for q in peaks}
    tc = {"NOESY": (0.3, 0.03), "NOESY13C": (0.4, 0.03)}
    for kind, v in res["summary"]["by_kind"].items():
        sel = [r for r in res["peaks"] if r["kind"] == kind]
        v["explained"] = sum(1 for r in sel if r["state"] in ("assigned", "diagonal"))
        unex = sum(1 for r in sel if r["state"] == "unexplained")
        ns = [r for r in sel if r["state"] == "no strip"]
        R = (refs or {}).get(kind)
        if R is None or not len(R):
            v["unused"], v["noise"] = unex + len(ns), None
            continue
        t1, t2 = tc[kind]
        real = 0
        for r in ns:
            xy = pos.get((r["job"], r["id"]))
            if xy and np.any((np.abs(R[:, 0] - xy[0]) <= t1) & (np.abs(R[:, 1] - xy[1]) <= t2)):
                real += 1
        v["unused"], v["noise"] = unex + real, len(ns) - real


COLUMNS = ["job", "kind", "peak", "strip_residue", "strip_atom", "indirect_1H", "state", "residue", "atom", "p", "distance_A", "second_residue", "second_atom", "second_p"]


def export(project: str, fmt: str = "csv"):
    run_ = load_result(project)
    if run_ is None:
        raise ValueError("there is no result yet: run autoNOE first")
    if fmt != "csv":
        raise ValueError("format: csv")
    lines = [",".join(COLUMNS)]
    for r in run_["result"]["peaks"]:
        c = r.get("candidates") or []
        a = [r["job"], r["kind"], r["id"], r["strip"][0] if r.get("strip") else "", r["strip"][1] if r.get("strip") else "", "%.3f" % r["delta"], r["state"]]
        a += [c[0]["res"], c[0]["label"], "%.3f" % r["p"], c[0]["r"]] if c and r["state"] == "assigned" else ["", "", "", ""]
        a += [c[1]["res"], c[1]["label"], "%.3f" % c[1]["p"]] if len(c) > 1 and r["state"] == "assigned" else ["", "", ""]
        lines.append(",".join(str(x) for x in a))
    return "\n".join(lines) + "\n", "text/csv", "autonoe_assignments.csv"


def writeback(project: str, body: dict) -> dict:
    """The partner atom of every assigned NOE peak goes into the peak table of its experiment (the strip atoms too): ``mode`` ``preserve`` (an assignment of another source is left) or ``ignore``; ``min_p``
    (default 0.5). The table is copied to ``<job>/PheasantNMR/before-autonoe/peaks.json`` the first time."""
    import shutil
    run_ = load_result(project)
    if run_ is None:
        raise ValueError("there is no result yet: run autoNOE first")
    mode = body.get("mode") or "preserve"
    if mode not in ("preserve", "ignore"):
        raise ValueError("mode: preserve | ignore")
    min_p = float(body.get("min_p", 0.5))
    I, R = run_["inputs"], run_["result"]
    result_like = R.get("assigned")                                    # the assigned atoms of this run are kept with it (also those of a shift table that is given)
    if not result_like:
        raise ValueError("this result has no assigned atoms: run autoNOE again")
    A = wb.Assigned(result_like, I["sequence"], int(I["first"]), min_p)
    by_job: Dict[str, dict] = {}
    for r in R["peaks"]:
        by_job.setdefault(r["job"], {})[r["id"]] = r
    out = []
    for u in I["lists"]:
        d = aas._expdir(project, u["job"])
        t = pt.load(d)
        bk = os.path.join(paths.out_dir(d), "before-autonoe", "peaks.json")
        if not os.path.isfile(bk):
            os.makedirs(os.path.dirname(bk), exist_ok=True)
            shutil.copy2(pt.peaks_path(d), bk)
        off = {k: v for k, v in (R["offsets"].get(u["job"]) or {}).items() if k != "note"}
        n = wb.label_noe_table(t, u["kind"], A, off, mode, EXPERIMENTS[u["kind"]], aas._AXIS, by_job.get(u["job"], {}), min_p)
        pt.save(d, t)
        out.append(dict(job=u["job"], kind=u["kind"], **n))
    return dict(mode=mode, min_p=min_p, jobs=out, labelled=sum(x["labelled"] for x in out), preserved=sum(x["preserved"] for x in out))
