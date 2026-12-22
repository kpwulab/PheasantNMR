"""Strip picking at the HSQC peaks, each peak with a probability (Peaks tab, 3D; pick 13C TOCSY and NOESY peaks; in crowded
regions "make a judgement, not always throw away information or keep all").

For a 3D HCCH-TOCSY, (H)CCH-TOCSY, 15N-NOESY-HSQC or 13C-NOESY-HSQC of the project:
1. the roots: the peaks of the project's 13C-HSQC (15N-HSQC for a 15N-NOESY) peak table;
2. calibration first: the cube against that HSQC from the cube's own diagonal at every root (``autoassign.tocsy_pick.calibrate``); for a NOESY also the protons of the other HSQC
   against the cube's partner axis (amide protons in a 13C-NOESY, aliphatic ones in a 15N-NOESY): the 1H offset with the most other-HSQC protons on strip maxima;
3. every strip maximum >= 3 x the strip's noise, with its features and a probability (``tocsy_pick`` / ``noesy_pick`` models) and flags (mirror peak seen, at a known 1H / 13C,
   crowded); the diagonal peaks too (probability 1).
Nothing is saved until the person saves: then the table of the job is backed up (``PheasantNMR/before-strippick/peaks-<time>.json``) and the peaks with P >= the chosen value are
added to it (or replace it)."""
from __future__ import annotations

import os
import shutil
import time
from typing import Optional

import numpy as np

from . import peaktable
from .autoassign import hn_pick as HP, noesy_pick as NP, tocsy_pick as TP

KINDS = {"HCCHTOCSY": "HCCH", "CCHTOCSY": "CCH", "NOESY": "N15", "NOESY13C": "N13"}
HN_KINDS = tuple(HP.CLASS)                       # the HN-based 3D: read at the 15N-HSQC peaks with hn_pick (HNCA, HN(CO)CA, CBCANH, CBCA(CO)NH, HNCO, ...)
HN_P = {"C": 0.7, "CO": 0.8, "H": 0.7, "N": 0.8}   # their thresholds per class (labels on four proteins; decoys from the negated cube are not valid for HN 3D)
HN_EXPECT = {"HNCA": 2, "HNcoCA": 1, "CBCANH": 4, "CBCAcoNH": 2, "HNCO": 1, "HNcaCO": 2, "CcoNH": None, "HcoNH": None, "HBHAcoNH": 2, "HBHANH": 4, "TOCSY": None, "HNCANNH": None}
_CACHE: dict = {}


def kind_of(cube, saved_kind: Optional[str]) -> str:
    """HCCH / CCH / N15 / N13 / an HN-based kind (HNCA ...) from the saved kind of the experiment, else from the axes (1H 13C 1H without a kind: HCCH-TOCSY is not told
    from a 13C-NOESY; 13C 15N 1H without a kind: which HN 3D it is decides the model: the person chooses)"""
    if saved_kind in KINDS:
        return KINDS[saved_kind]
    if saved_kind in HN_KINDS:
        return saved_kind
    labs = [a.label for a in cube.axes]
    if "15N" in labs and labs.count("1H") == 2 and labs[0] == "1H" and cube.axes[0].hi_ppm < 9.0:
        return "N15"
    if "15N" in labs:
        raise ValueError("choose the kind of this 3D (HNCA, HN(CO)CA, CBCANH, HNCO, ... or 15N-NOESY) in the SpinWeave setup or here")
    if labs.count("13C") == 2:
        return "CCH"
    raise ValueError("choose the kind of this 3D (HCCH-TOCSY or 13C-NOESY) in the SpinWeave setup or here")


def _hsqc_table(project: str, job: str):
    t = peaktable.load(os.path.join(project, job))
    if not t or not t.get("peaks"):
        raise ValueError("job %s has no saved peak table" % job)
    dims = [d.get("axis") for d in t["dims"]]
    hv = [d for d in dims if d != "1H"]
    if len(dims) != 2 or len(hv) != 1:
        raise ValueError("job %s is not a 2D HSQC peak table" % job)
    return np.array([[p["pos"][dims.index(hv[0])]["ppm"], p["pos"][dims.index("1H")]["ppm"]] for p in t["peaks"] if all(x.get("ppm") is not None for x in p["pos"])]), hv[0]


def _find_kind(project: str, kind: str) -> Optional[str]:
    from .autoassign import service as AS
    for name in sorted(os.listdir(project)):
        d = os.path.join(project, name)
        if os.path.isdir(d) and (AS.saved_kind(d) or AS.kind_of_job(d)) == kind and TP.find_ucsf(d):
            return name
    return None


def find_hsqc(project: str, nucleus: str) -> Optional[str]:
    """the job of the project's 13C- / 15N-HSQC (its saved kind; else the first 2D table of that nucleus)"""
    from .autoassign import service as AS
    want = "HSQC13C" if nucleus == "13C" else "HSQC"
    try:
        jobs = AS.list_tables(project)["jobs"]
    except Exception:
        jobs = []
    if not jobs:                                                   # no Bruker folders listed: the saved tables of the project's job folders
        for name in sorted(os.listdir(project)):
            d = os.path.join(project, name)
            if not os.path.isdir(d):
                continue
            try:
                t = peaktable.load(d)
            except Exception:
                t = None
            if t and t.get("peaks"):
                jobs.append(dict(job=name, kind=AS.saved_kind(d) or AS.kind_of_job(d), ndim=len(t["dims"]), axes=[x.get("axis") for x in t["dims"]]))
    for j in jobs:
        if j.get("kind") == want:
            return j["job"]
    for j in jobs:
        if j.get("ndim") == 2 and nucleus in (j.get("axes") or []):
            return j["job"]
    return None


def _pairs_offset(c15, roots15, c13, roots13, t: float = 0.015) -> tuple:
    """delta = 13C-HSQC 1H minus 15N-HSQC 1H from the NOE pairs seen in both NOESY: the amide strip i (15N-NOESY) has a peak at proton a (H_a - delta) AND the strip of a
    (13C-NOESY) has a peak at amide i (H_i + delta); the delta with most such pairs (S/N >= 8; both partner axes ~0.04 ppm per point, the joint condition keeps chance pairs few).
    Inputs: candidates of each cube with the roots in their own HSQC frame (the cube's calibration removed)"""
    A = {}
    for r, x, sn in zip(c15["root"], c15["x"], c15["log_snr"]):
        if sn >= np.log10(8):
            A.setdefault(int(r), []).append(x)
    B = {}
    for r, x, sn in zip(c13["root"], c13["x"], c13["log_snr"]):
        if sn >= np.log10(8):
            B.setdefault(int(r), []).append(x)
    Hi, Ha = roots15[:, 1], roots13[:, 1]
    ia = [i for i in A if Hi[i] > 6.0]
    aa = [a for a in B if Ha[a] < 6.0]
    if len(ia) < 10 or len(aa) < 10:
        return 0.0, 0
    best = (0, 0.0)
    for d in np.arange(-0.08, 0.0801, 0.002):
        MA = np.array([[np.min(np.abs(np.asarray(A[i]) - (Ha[a] - d))) <= t for a in aa] for i in ia])
        MB = np.array([[np.min(np.abs(np.asarray(B[a]) - (Hi[i] + d))) <= t for a in aa] for i in ia])
        n = int((MA & MB).sum())
        if n > best[0]:
            best = (n, float(d))
    return best[1], best[0]


def _saved_delta(project: str):
    """13C-HSQC 1H minus the 15N side (HN strips) as measured by the last SpinWeave run (sidechain13c), else None"""
    try:
        from .autoassign import service as AS
        r = AS.load_result(project) or {}
        v = ((r.get("result") or {}).get("sidechain") or {}).get("offsets", {}).get("HSQC vs HN-strip 1H")
        return None if v is None else float(v)
    except Exception:
        return None


def run(project: str, job: str, cube, saved_kind: Optional[str] = None, hsqc_job: Optional[str] = None, kind: Optional[str] = None) -> dict:
    """pick the cube at the HSQC peaks (nothing saved): dict(kind, hsqc_job, calibration, notes, peaks [dict(pos (table order: direct first), p, height, snr, root, flags, diag)])"""
    kind = kind or kind_of(cube, saved_kind)
    if kind in HN_KINDS:
        return _run_hn(project, job, cube, kind, hsqc_job)
    nuc = "15N" if kind == "N15" else "13C"
    hsqc_job = hsqc_job or find_hsqc(project, nuc)
    if not hsqc_job:
        raise ValueError("no %s-HSQC peak table in the project: pick the HSQC first (its peaks are the roots of the strips)" % nuc)
    roots, hv = _hsqc_table(project, hsqc_job)
    if hv != nuc:
        raise ValueError("job %s is a %s-HSQC; this 3D needs the %s-HSQC" % (hsqc_job, hv, nuc))
    tk = "HCCH" if kind in ("HCCH", "N15", "N13") else "CCH"
    geo = None
    if kind == "HCCH":                                             # the carbon on the F1 (standard) or the F3 proton: from the data; the cube is read with F1 and F3 exchanged for F1
        geo, gcount = TP.hcch_geometry(cube, roots)
    cube = TP.oriented(cube, kind, geo)
    dc, dh, n = TP.calibrate(cube, tk, roots)
    rs = roots + [dc, dh]
    notes = ["calibration first: the cube against the %s-HSQC (job %s) from its diagonal at %d of %d roots: %+.3f ppm %s, %+.4f ppm 1H%s" % (
        nuc, hsqc_job, n, len(roots), dc, nuc, dh, " (the size of the water / temperature referencing: one of them was processed without it)" if abs(abs(dc) - TP.REF_DC) < 0.35 else "")]
    if geo:
        notes.append("HCCH-TOCSY: the carbon is on the %s proton (strong partners at HSQC protons: %d with the carbon on F1, %d on F3); the strips run along %s" % (
            "F1 (indirect)" if geo == "F1" else "F3 (detected)", gcount["F1"], gcount["F3"], "F3 (detected)" if geo == "F1" else "F1"))
    pref = None
    if kind in ("N15", "N13"):                                     # every known proton, the other HSQC's moved onto this cube's 1H frame (calibration first)
        other_job = find_hsqc(project, "13C" if kind == "N15" else "15N")
        pref = rs[:, 1]
        if other_job:
            other, _ = _hsqc_table(project, other_job)
            delta, how = _saved_delta(project), "measured by the last SpinWeave run (13C-HSQC vs the HN strips)"
            if delta is None:                                      # the NOE pairs seen in both NOESY
                delta, how = None, "not measured (no SpinWeave result and no second NOESY): taken as 0; check the referencing of the two HSQC"
                ojob = _find_kind(project, "NOESY13C" if kind == "N15" else "NOESY")
                if ojob:
                    try:
                        from .ucsf import read_ucsf
                        oc = read_ucsf(TP.find_ucsf(os.path.join(project, ojob)))
                        odc, odh, _ = TP.calibrate(oc, "HCCH", other)
                        mine, _ = TP.candidates(cube, "HCCH", rs)
                        theirs, _ = TP.candidates(oc, "HCCH", other + [odc, odh])
                        mine = dict(mine, x=mine["x"] - dh)
                        theirs = dict(theirs, x=theirs["x"] - odh)
                        if kind == "N15":
                            delta, npair = _pairs_offset(mine, roots, theirs, other)
                        else:
                            delta, npair = _pairs_offset(theirs, other, mine, roots)
                        how = "from %d NOE pairs seen in both NOESY (job %s)" % (npair, ojob)
                    except Exception as e:
                        how = "not measured (%s): taken as 0" % e
                delta = delta or 0.0
            sh = delta if kind == "N13" else -delta                # 15N-HSQC protons into the 13C frame, or 13C-HSQC protons into the 15N frame
            pref = np.concatenate([rs[:, 1], other[:, 1] + sh + dh])
            notes.append("protons of the %s-HSQC (job %s) on this cube's 1H frame: %+.3f ppm, %s" % ("13C" if kind == "N15" else "15N", other_job, sh, how))
    cand, st = TP.candidates(cube, tk, rs, partner_ref=pref)
    pr = TP.probability(cand, tk) if kind in ("HCCH", "CCH") else NP.probability(cand, kind)
    dtol = 0.4 if kind == "CCH" else (0.03 if kind == "HCCH" else 0.06)
    peaks = []
    for i in range(len(cand["x"])):
        r = int(cand["root"][i])
        c, h = rs[r]
        x = float(cand["x"][i])
        diag = bool(cand["diag"][i] < dtol)
        snr = float(10 ** cand["log_snr"][i])
        pos = [x, c, h] if geo == "F1" else [h, c, x]              # the table order (detected 1H first): HCCH with the carbon on F1: partner (F3), carbon, root proton (F1); else root, carbon, partner
        flags = dict(mirror=bool(cand["sym"][i] >= np.log10(1 + 5.0)), known=bool(cand["at_hsqc"][i] <= 1.0), crowded=bool(cand["crowd"][i] >= 3))
        peaks.append(dict(pos=[round(v, 4) for v in pos], p=1.0 if diag else round(float(pr[i]), 3), height=float(cand["height"][i]), snr=round(snr, 1), root=r, diag=diag, **flags))
    p_sug, p_curve, p_how = None, None, ""
    if kind in ("HCCH", "CCH"):                                    # the table threshold of this TOCSY from its own decoys (tocsy_pick.decoy_threshold)
        dt = TP.decoy_threshold(cube, tk, rs)
        p_sug, p_curve = dt["p"], dt["curve"]
        p_how = "from this spectrum's decoys (the same picking on the negated cube): the lowest P with an estimated false share <= 10 %, not below 0.5" + (" - WARNING: the false share stays high, check the phase / the roots" if dt["flag"] else "")
        notes.append("threshold of this spectrum from its decoys (the same picking on the negated cube): P >= %.2f (decoy FDR %.0f %%; at P 0.5 / 0.7 / 0.9: %.0f / %.0f / %.0f %%)%s" % (
            dt["p"], 100 * dt["fdr_at_p"], 100 * dt["fdr"]["0.5"], 100 * dt["fdr"]["0.7"], 100 * dt["fdr"]["0.9"],
            "; WARNING: the decoy FDR stays high: check the phase / processing or the roots (the threshold stays at the floor)" if dt["flag"] else ""))
    if kind in ("N15", "N13"):                                     # the table threshold of this spectrum from its own decoys (noesy_pick.decoy_threshold)
        dt = NP.decoy_threshold(cube, rs, kind, partner_ref=pref)
        p_sug, p_curve = dt["p"], dt["curve"]
        p_how = "from this spectrum's decoys (the same picking on the negated cube): the lowest P with an estimated false share <= 10 %, not below 0.5" + (" - WARNING: the false share stays high, check the phase / the roots" if dt["flag"] else "")
        notes.append("threshold of this spectrum from its decoys (the same picking on the negated cube): P >= %.2f (decoy FDR %.0f %%; at P 0.5 / 0.7 / 0.9: %.0f / %.0f / %.0f %%)%s" % (
            dt["p"], 100 * dt["fdr_at_p"], 100 * dt["fdr"]["0.5"], 100 * dt["fdr"]["0.7"], 100 * dt["fdr"]["0.9"],
            "; WARNING: many negative features that are not lobes of a positive peak, the FDR stays high: check the phase / processing of this spectrum or the roots (the threshold stays at the floor)" if dt["flag"] else ""))
    out = dict(kind=kind, geometry=geo, hsqc_job=hsqc_job, roots=[[round(float(a), 3), round(float(b), 4)] for a, b in rs], calibration=dict(d_heavy=dc, d_h=dh, n_diag=n), notes=notes, peaks=peaks,
               p_suggested=p_sug, p_curve=p_curve, p_how=p_how, expect=None)
    _CACHE[job] = out
    return out


def _run_hn(project: str, job: str, cube, kind: str, hsqc_job: Optional[str]) -> dict:
    """an HN-based 3D at the 15N-HSQC peaks (hn_pick): calibration first ((15N, HN) projection onto the roots), every strip maximum with its probability; the
    threshold of its class; peaks per amide against what one amide gives"""
    hsqc_job = hsqc_job or find_hsqc(project, "15N")
    if not hsqc_job:
        raise ValueError("no 15N-HSQC peak table in the project: pick the HSQC first (its peaks are the roots of the strips)")
    roots, hv = _hsqc_table(project, hsqc_job)
    if hv != "15N":
        raise ValueError("job %s is a %s-HSQC; this 3D needs the 15N-HSQC" % (hsqc_job, hv))
    dn, dh, n = HP.calibrate(cube, roots, kind)
    rs = roots + [dn, dh]
    cand = HP.candidates(cube, kind, rs)
    pr = HP.probability(cand, kind)
    cls = HP.CLASS[kind]
    p_sug = HN_P[cls]
    notes = ["calibration first: the cube's (15N, HN) projection against the 15N-HSQC (job %s) at %d of %d roots: %+.3f ppm 15N, %+.4f ppm 1H" % (hsqc_job, n, len(roots), dn, dh)]
    A = cube.axes
    peaks = []
    for i in range(len(cand["x"])):
        r = int(cand["root"][i])
        nn, h = rs[r]
        x = float(cand["x"][i])
        diag = bool((A[0].label == "1H" and abs(x - h) < 0.03) or (A[0].label == "15N" and abs(x - nn) < 0.3))      # 15N-TOCSY / HNCANNH: the root itself
        peaks.append(dict(pos=[round(h, 4), round(nn, 4), round(x, 4)], p=1.0 if diag else round(float(pr[i]), 3), height=float(cand["height"][i]),
                          snr=round(float(10 ** cand["log_snr"][i]), 1), root=r, diag=diag, negative=bool(cand["height"][i] < 0), mirror=False, known=False,
                          crowded=bool(cand["crowd"][i] >= 2)))
    off = np.array([not q["diag"] for q in peaks], bool)
    pp = np.array([q["p"] for q in peaks]) if peaks else np.zeros(0)
    roots_arr = np.array([q["root"] for q in peaks]) if peaks else np.zeros(0, int)
    curve = []
    for t in np.arange(0.3, 0.951, 0.05):
        m = off & (pp >= t)
        per = np.bincount(roots_arr[m], minlength=len(rs)) if len(rs) else np.zeros(0)
        curve.append(dict(p=round(float(t), 2), n=int(m.sum()), per_root=float(np.median(per)) if len(per) else 0.0, fdr=None))
    out = dict(kind=kind, geometry=None, hsqc_job=hsqc_job, roots=[[round(float(a), 3), round(float(b), 4)] for a, b in rs], calibration=dict(d_heavy=dn, d_h=dh, n_diag=n),
               notes=notes, peaks=peaks, p_suggested=p_sug, p_curve=curve, expect=HN_EXPECT.get(kind),
               p_how="the threshold of the %s class (%.1f), set on four proteins with labels from their assignments; decoys from the negated cube do not work for HN-based 3D" % (cls, p_sug))
    _CACHE[job] = out
    return out


def save(project: str, job: str, cube, p_min: float = 0.7, mode: str = "add", experiment: str = "") -> dict:
    """the cached result of ``run`` for ``job``: its peaks with P >= p_min into the job's table (``mode`` add / replace), the old table backed up first"""
    res = _CACHE.get(job)
    if not res:
        raise ValueError("pick first (the result is not saved until you press Save)")
    d = os.path.join(project, job)
    old = peaktable.peaks_path(d)
    backup = None
    if os.path.isfile(old):
        bdir = os.path.join(os.path.dirname(old), "before-strippick")
        os.makedirs(bdir, exist_ok=True)
        backup = os.path.join(bdir, "peaks-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
        shutil.copy2(old, backup)
    labs = [a.label for a in cube.axes][::-1]
    t = peaktable.load(d)
    if t is None or mode == "replace":
        prev = t
        t = peaktable.new_table(job, [dict(axis=a.label, sf_mhz=round(float(getattr(a, "obs_mhz", 0) or 0), 4)) for a in cube.axes[::-1]], experiment)
        if prev is not None:
            for k in ("sequence", "shifts", "spectrum"):
                if prev.get(k) is not None:
                    t[k] = prev[k]
    elif [x.get("axis") for x in t["dims"]] != labs:
        raise ValueError("the saved peak list has the dimensions %s, the cube %s" % (", ".join(str(x.get("axis")) for x in t["dims"]), ", ".join(labs)))
    new = [peaktable.new_peak(0, pk["pos"], height=pk["height"], pos_source="picked",
                              origin=dict(kind="strip", p=pk["p"], snr=pk["snr"], diag=pk["diag"], mirror=pk["mirror"], known=pk["known"], crowded=pk["crowded"],
                                          root=res["roots"][pk["root"]], hsqc_job=res["hsqc_job"]))
           for pk in res["peaks"] if pk["p"] >= p_min]
    tol = [{"1H": 0.02, "15N": 0.2, "13C": 0.2}.get(n, 0.1) for n in labs]
    before = len(t["peaks"])
    added = peaktable.merge(t, new, "add", origin=None, tol=tol)
    peaktable.save(d, t)
    return dict(table=t, added=added, had=before if mode == "add" else 0, kept=len(new), backup=backup, p_min=p_min, mode=mode)


STRIP_HALF = {"HCCH": 0.18}                      # the strip's half width (ppm of the root's 1H axis): the HCCH root proton is the indirect F1 (0.035 ppm per point): wider (author: 0.15-0.2)
STRIP_HALF_DEFAULT = 0.06


def strip(job: str, cube, root: int, wh: Optional[float] = None) -> dict:
    """the 2D strip of one root for the page: the plane at the root's carbon / nitrogen, axis 0 x the root's 1H within +-wh (default per kind, at least 4 points);
    S/N (the strip's own noise) and the peaks"""
    res = _CACHE.get(job)
    if not res:
        raise ValueError("pick first")
    c, h = res["roots"][root]
    cube = TP.oriented(cube, res["kind"], res.get("geometry"))
    A = cube.axes
    i1 = int(round((A[1].hi_ppm - c) / A[1].dppm))
    i2 = int(round((A[2].hi_ppm - h) / A[2].dppm))
    wh = float(wh) if wh else STRIP_HALF.get(res["kind"], STRIP_HALF_DEFAULT)
    w = max(4, int(round(wh / A[2].dppm)))
    i1 = int(np.clip(i1, 0, A[1].n - 1))
    lo, hi = max(i2 - w, 0), min(i2 + w + 1, A[2].n)
    P = np.asarray(cube.data[:, i1, lo:hi], float)
    ss = max(float(1.4826 * np.median(np.abs(P - np.median(P)))), 1e-12)
    return dict(root=root, c=c, h=h, ax0=[round(A[0].hi_ppm - k * A[0].dppm, 4) for k in range(A[0].n)], hx=[round(A[2].hi_ppm - k * A[2].dppm, 4) for k in range(lo, hi)],
                snr=np.round(P / ss, 1).tolist(), axis0=A[0].label, horizontal=res.get("geometry") == "F1", half_width=round(w * A[2].dppm, 3),
                peaks=[dict(x=pk["pos"][0] if res.get("geometry") == "F1" else pk["pos"][2], p=pk["p"], diag=pk["diag"], negative=bool(pk.get("negative"))) for pk in res["peaks"] if pk["root"] == root])
