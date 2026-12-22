"""autoPilot step b: every peak table picked from the processed spectra, no person's list (the Track 2 chain of with the
models shipped in assets/): the 15N-HSQC (CLIP peaks; amides = HSQC S/N >= 20, not the foot of a 10x stronger peak, a strong peak in >= 2 HN-based 3D, NH2 pairs kept),
the HN-based 3D at those roots (hn_pick), the 13C-HSQC by counted TOCSY evidence (tocsy_pick.roots_13c), the CCH / HCCH-TOCSY strips (tocsy_pick), the 15N- / 13C-NOESY
strips (noesy_pick, the threshold of each spectrum from its own decoys) with the diagonal added. Every table is written into the job of the run's own project copy
(peaks.json); each spectrum's calibration against its HSQC is returned for the gate."""
from __future__ import annotations

import os
from typing import Callable, Dict, List

import numpy as np

PMIN, PMIN_CLASS = 0.7, {"CO": 0.8, "N": 0.8}
NSUP_WEAK, SNR_WEAK = 3, 10                 # a 15N-HSQC peak of S/N 10-20 is an amide with the support of >= 3 HN 3D
NSUP = 2                                    # HN-based 3D that must show a strong peak at a root for it to be an amide
EXPECT = {"HNCA": 2, "HNcoCA": 1, "CBCANH": 4, "CBCAcoNH": 2, "HNCO": 1, "HNcaCO": 2}


def _save(d: str, job: str, axes, peaks, experiment: str, non_backbone=None) -> int:
    from .. import peaktable
    t = peaktable.new_table(job, [dict(axis=a.label, sf_mhz=round(float(getattr(a, "obs_mhz", 0) or 0), 4)) for a in axes[::-1]], experiment)
    t["peaks"] = [peaktable.new_peak(i + 1, list(pos), height=float(h), pos_source="picked", origin=dict(kind="autopilot", p=round(float(p), 3))) for i, (pos, h, p) in enumerate(peaks)]
    if non_backbone:
        t["non_backbone"] = non_backbone
    peaktable.save(d, t)
    return len(peaks)


def _roots_for(R, hsqc_dir: str, spec_dir: str, nuc: str, log=None):
    """the HSQC roots (heavy, 1H) as a spectrum shows them (folded or not): folded into the spectrum's heavy-atom window when it differs from the
    HSQC's; moved by the TROSY / HSQC corner (about J(NH)/2 in 15N and 1H,
    trosy.py) when one of the two is TROSY-type and the other not and the data prefer the corner"""
    from .. import folding as FD
    if R is None or not len(R):
        return R
    if nuc == "15N":
        R = _trosy_corner(R, hsqc_dir, spec_dir, log)
    wh, w3 = FD.proc_window(hsqc_dir, nuc), FD.proc_window(spec_dir, nuc)
    if not wh or not w3 or FD.same_window(wh, w3) or (w3[0] >= wh[0] - 0.3 and w3[0] - w3[1] <= wh[0] - wh[1] + 0.3):
        return R                                                         # the same window, or a wider one that holds the HSQC's: nothing folds
    R = np.array(R, float)
    R[:, 0] = FD.fold(R[:, 0], *w3)
    return R


def _alt_votes(cube, kind, rs, cand, p, hsqc_dir, spec_dir, dn):
    """HSQC roots that have no strong 3D peak at the position the HSQC gives may be folded by different
    widths in the HSQC and in the 3D (the 15N-HSQC 18 ppm, the 3D 22 ppm, the same carrier: G38 and V40, the two strongest HSQC peaks of XYZ, were left without 3D support and dropped from
    the amides). For each such root the true shifts x + j sw(HSQC), j = -2..2, are folded into the 3D window and looked up there. Returns {root: {j: strongest height}} for the j with
    strong peaks; ``pick_all_strip`` keeps a j only when several 3D agree on it (a chance peak at a wrong position differs from one 3D to the next)."""
    from .. import folding as FD
    from ..autoassign import hn_pick as HP
    wh, w3 = FD.proc_window(hsqc_dir, "15N"), FD.proc_window(spec_dir, "15N")
    if not wh or not w3 or FD.same_window(wh, w3):
        return {}
    h = np.abs(cand["height"])
    strong = p >= 0.8
    ref = float(np.median(np.sort(h[strong])[-100:])) if strong.any() else 1.0
    have = set(cand["root"][strong & (h >= 0.05 * ref)].tolist())
    taken = np.array(rs, float)[sorted(have)] if have else np.zeros((0, 2))
    rows, who = [], []
    for r in range(len(rs)):
        if r in have:
            continue
        for j in (-2, -1, 1, 2):
            n = float(FD.fold(rs[r, 0] - dn + j * wh[1], *w3)) + dn
            if abs(n - rs[r, 0]) < 0.3:
                continue
            if taken.size and ((np.abs(taken[:, 0] - n) < 0.3) & (np.abs(taken[:, 1] - rs[r, 1]) < 0.02)).any():
                continue                                                 # that 3D position is the own position of another root with strong peaks: not free to be this root's
            rows.append([n, rs[r, 1]])
            who.append((r, j))
    out = {}
    if not rows:
        return out
    ca = HP.candidates(cube, kind, np.array(rows))
    pa = HP.probability(ca, kind)
    ha = np.abs(ca["height"])
    for k, (r, j) in enumerate(who):
        sel = (ca["root"] == k) & (pa >= 0.8) & (ha >= 0.05 * ref)
        if sel.any():
            out.setdefault(r, {})[j] = float(ha[sel].max())
    return out


def _hsqc15(d: str, job: str):
    from ..ucsf import read_ucsf
    from .. import picking
    from ..autoassign import tocsy_pick as TP
    S = read_ucsf(TP.find_ucsf(d))
    ax = S.axes
    iN = [a.label for a in ax].index("15N")
    D = np.asarray(S.data, float)
    axs = ax if iN == 0 else ax[::-1]
    D = D if iN == 0 else D.T
    pk = picking.pick(D, [axs[0], axs[1]], mult=6.0, contrast=10.0, sign=1)
    return S, pk["peaks"]


def _trosy_corner(R, hsqc_dir: str, spec_dir: str, log=None):
    from .. import trosy as TR
    cands = TR.corners(hsqc_dir, spec_dir)
    if not cands:
        return R
    try:
        from ..ucsf import read_ucsf
        from ..autoassign import hn_pick as HP, tocsy_pick as TP, service as aas
        pts = HP.calibrate(read_ucsf(TP.find_ucsf(spec_dir)), np.asarray(R, float), aas.kind_of_job(spec_dir), points_only=True)
        c, n, n0 = TR.best_shift(np.asarray(R, float), pts, cands)
    except Exception as e:
        if log:
            log("%s: TROSY / HSQC corner not checked (%s)" % (os.path.basename(spec_dir), e))
        return R
    if log:
        log("%s: %s against %s roots: %s" % (os.path.basename(spec_dir), "TROSY" if TR.is_trosy(spec_dir) else "HSQC-type", "TROSY" if TR.is_trosy(hsqc_dir) else "HSQC",
                                            "roots moved by 15N %+.2f / 1H %+.3f ppm (the TROSY corner: %d against %d roots on peaks)" % (c[0], c[1], n, n0) if c != (0.0, 0.0)
                                            else "no corner shift (%d roots on peaks without it)" % n0))
    return np.asarray(R, float) + np.array(c) if c != (0.0, 0.0) else R


def pick_all_strip(project: str, spectra: List[dict], log: Callable[[str], None], cancel=None, level: str = "standard", c13_level: str = None) -> Dict:
    """the strip picking of (Track 2); ``spectra``: [dict(job, kind, peaks: "auto" | "existing")] of the run's project copy. Returns dict(tables={job: n}, calibration={job: dict(d1, d2, n)}, notes,
    failed={job: reason})."""
    from ..ucsf import read_ucsf
    from .. import peaktable
    from ..autoassign import hn_pick as HP, tocsy_pick as TP, noesy_pick as NP
    out = dict(tables={}, calibration={}, notes=[], failed={}, amides=None, roots=None)
    by = {}
    for s in spectra:
        by.setdefault(s["kind"], []).append(s)
    auto = lambda s: s.get("peaks") != "existing"
    stop = lambda: cancel is not None and cancel.is_set()
    hs = (by.get("HSQC") or [None])[0]
    if hs is None:
        out["failed"]["HSQC"] = "no 15N-HSQC"
        return out
    d15 = os.path.join(project, hs["job"])
    S15, pk = _hsqc15(d15, hs["job"])
    if auto(hs):
        roots = np.array([[q["pos"][0], q["pos"][1]] for q in pk]) if pk else np.zeros((0, 2))
        snr = np.array([q["snr"] for q in pk]) if pk else np.zeros(0)
        hgt = np.array([q["height"] for q in pk]) if pk else np.zeros(0)
    else:
        t = peaktable.load(d15)
        dims = [x["axis"] for x in t["dims"]]
        roots = np.array([[q["pos"][dims.index("15N")]["ppm"], q["pos"][dims.index("1H")]["ppm"]] for q in t["peaks"]])
        snr = np.full(len(roots), 100.0)
        hgt = np.array([abs(q.get("height") or 1.0) for q in t["peaks"]])
    out["roots"] = len(roots)
    res3, support = {}, np.zeros(len(roots), int)
    alt_votes = {}
    for kind, lst in by.items():
        if kind not in HP.CLASS:
            continue
        for s in lst:
            if stop():
                return out
            d = os.path.join(project, s["job"])
            try:
                cube = read_ucsf(TP.find_ucsf(d))
                rj = _roots_for(roots, d15, d, "15N", log)                   # folded as this 3D shows them; the TROSY / HSQC corner
                dn, dh, n = HP.calibrate(cube, rj, kind)
                out["calibration"][s["job"]] = dict(kind=kind, d_heavy=round(float(dn), 3), d_h=round(float(dh), 4), n=int(n), against=hs["job"])
                rs = rj + [dn, dh]
                cand = HP.candidates(cube, kind, rs)
                p = HP.probability(cand, kind)
                alt_votes[s["job"]] = _alt_votes(cube, kind, rs, cand, p, d15, d, dn)
                res3[s["job"]] = (s, d, cube, rs, cand, p)
                h = np.abs(cand["height"])
                strong = p >= 0.8
                ref = float(np.median(np.sort(h[strong])[-100:])) if strong.any() else 1.0
                for r in set(cand["root"][strong & (h >= 0.05 * ref)].tolist()):
                    support[r] += 1
            except Exception as e:
                out["failed"][s["job"]] = "%s: %s" % (type(e).__name__, e)
    # roots folded differently in the HSQC and in the 3D: a j (whole HSQC widths) that several 3D agree on
    tally = {}
    for job, v in alt_votes.items():
        for r, js in v.items():
            for j in js:
                tally.setdefault(r, {}).setdefault(j, []).append(job)
    ok_now = support >= min(NSUP, max(1, len(res3)))
    snr_min = max(20.0, 0.3 * float(np.median(snr[ok_now]))) if ok_now.any() else 20.0       # a peak with the strength of the amides, not a small fraction of it
    need = min(len(res3), max(NSUP + 1, (len(res3) + 1) // 2))          # a true folding shows in most 3D; a chance peak at a wrong position does not repeat
    chosen = {}
    for r, t in tally.items():
        j, jobs = max(t.items(), key=lambda kv: (len(kv[1]), -abs(kv[0])))
        if len(jobs) >= need and snr[r] >= snr_min:                          # a strong HSQC peak only: a weak one is as likely a chance match (the weak-peak rule below keeps its own support count)
            chosen[r] = (j, jobs)
    if chosen and not stop():
        from .. import folding as FD
        from ..autoassign import hn_pick as HP
        wh = FD.proc_window(d15, "15N")
        for r, (j, jobs) in chosen.items():
            support[r] += len(jobs)
            for job in jobs:
                s_, d_, cube_, rs_, cand_, p_ = res3[job]
                w3 = FD.proc_window(d_, "15N")
                dn_ = out["calibration"][job]["d_heavy"]
                rs_ = np.array(rs_, float)
                rs_[r, 0] = float(FD.fold(rs_[r, 0] - dn_ + j * wh[1], *w3)) + dn_
                res3[job] = (s_, d_, cube_, rs_, cand_, p_)
        for job in {jb for _, (_, jobs) in chosen.items() for jb in jobs}:
            s_, d_, cube_, rs_, cand_, p_ = res3[job]
            cand_ = HP.candidates(cube_, s_["kind"], rs_)
            res3[job] = (s_, d_, cube_, rs_, cand_, HP.probability(cand_, s_["kind"]))
        log("15N-HSQC %s: %d roots are folded differently in the HSQC (%.1f ppm window) and in the 3D, found by %d or more 3D: %s" % (
            hs["job"], len(chosen), wh[1], need, ", ".join("%.2f / %.3f (%+d window%s)" % (roots[r, 0], roots[r, 1], j, "" if abs(j) == 1 else "s") for r, (j, _) in sorted(chosen.items()))))
    if auto(hs):
        sat = np.zeros(len(roots), bool)
        nh2 = np.zeros(len(roots), bool)
        for i, (a, b) in enumerate(roots):
            near = (np.abs(roots[:, 1] - b) <= 0.03) & (np.abs(roots[:, 0] - a) <= 1.5) & (np.arange(len(roots)) != i)
            sat[i] = bool(near.any() and hgt[near].max() >= 10 * hgt[i])
            if 105 <= a <= 117 and 6.5 <= b <= 7.9 and snr[i] >= 20:
                mate = (np.abs(roots[:, 0] - a) <= 0.15) & (np.abs(roots[:, 1] - b) >= 0.3) & (np.abs(roots[:, 1] - b) <= 1.2) & (roots[:, 1] >= 6.5) & (roots[:, 1] <= 7.9) & (snr >= 20)
                nh2[i] = bool(mate.any())
        amide = ((support >= min(NSUP, max(1, len(res3)))) & (snr >= 20) & ~sat) | nh2
        # a weaker HSQC peak (S/N 10-20) is an amide when
        # >= 3 HN 3D support it; a heuristic for weak HSQC, not a guarantee
        weak = (support >= NSUP_WEAK) & (snr >= SNR_WEAK) & (snr < 20) & ~sat & ~amide if len(res3) >= NSUP_WEAK else np.zeros(len(roots), bool)
        amide = amide | weak
        # strong peaks without the 3D support of an amide (for example the Trp indole NE1-HE1, a peak only in the HNCO;
        # keep them in the table, marked, not as backbone roots): S/N at least the median of the amides kept, not a foot, not NH2 -> the table's
        # "non_backbone" list (shown on the page; every reader of "peaks" leaves them out)
        nb = ~amide & ~sat & ~nh2 & (snr >= (np.median(snr[amide]) if amide.any() else np.inf))
        nonbb = [dict(pos=[dict(ppm=float(b)), dict(ppm=float(a))], height=float(hgt[i]), snr=round(float(snr[i]), 1), support=int(support[i]),
                      notes="strong 15N-HSQC peak without the 3D support of a backbone amide (%d of %d HN 3D; side-chain NH such as Trp NE1-HE1?)" % (int(support[i]), len(res3)))
                 for i, (a, b) in enumerate(roots) if nb[i]]
        out["tables"][hs["job"]] = _save(d15, hs["job"], S15.axes, [([b, a], h, 1.0) for (a, b), h, k in zip(roots, hgt, amide) if k], "2D 15N HSQC (autoPilot)", nonbb)
        out["non_backbone"] = [(round(float(roots[i, 0]), 2), round(float(roots[i, 1]), 3), round(float(snr[i]))) for i in np.flatnonzero(nb)]
        log("15N-HSQC %s: %d peaks, %d amides kept (NH2 %d, feet of stronger peaks %d; %d weaker peaks, S/N %d-20, kept by the support of >= %d HN 3D)" % (
            hs["job"], len(roots), int(amide.sum()), int(nh2.sum()), int(sat.sum()), int(weak.sum()), SNR_WEAK, NSUP_WEAK))
        if nonbb:
            log("15N-HSQC %s: %d strong peaks kept as non-backbone (no 3D support of an amide; side-chain NH such as Trp NE1-HE1?): %s" % (
                hs["job"], len(nonbb), ", ".join("%.2f / %.3f (S/N %d)" % x for x in out["non_backbone"])))
    else:
        amide = np.ones(len(roots), bool)
        out["tables"][hs["job"]] = len(roots)
    out["amides"] = int(amide.sum())
    excess = np.zeros(len(roots), int)
    for job, (s, d, cube, rs, cand, p) in res3.items():
        e = EXPECT.get(s["kind"])
        if e:
            for r in range(len(roots)):
                if ((cand["root"] == r) & (p >= 0.8)).sum() > e:
                    excess[r] += 1
    twin = amide & (excess >= 2)
    kept = {}
    for job, (s, d, cube, rs, cand, p) in res3.items():
        if not auto(s):
            out["tables"][job] = len(peaktable.load(d).get("peaks") or [])
            continue
        pmin = PMIN_CLASS.get(HP.CLASS[s["kind"]], PMIN)
        keep = np.flatnonzero(((p >= pmin) | ((p >= 0.5) & twin[cand["root"]])) & amide[cand["root"]])
        kept[s["kind"]] = [(int(cand["root"][i]), float(cand["x"][i])) for i in keep]
        out["tables"][job] = _save(d, job, cube.axes, [([rs[cand["root"][i], 1], rs[cand["root"][i], 0], cand["x"][i]], cand["height"][i], p[i]) for i in keep], s["kind"] + " (autoPilot)")
        log("%s %s: %d peaks (P >= %.2f) at the amides; calibration against the 15N-HSQC %+.3f / %+.4f ppm (%d)" % (
            s["kind"], job, out["tables"][job], pmin, out["calibration"][job]["d_heavy"], out["calibration"][job]["d_h"], out["calibration"][job]["n"]))
    # 13C side
    h13 = (by.get("HSQC13C") or [None])[0]
    cch, hcch = (by.get("CCHTOCSY") or [None])[0], (by.get("HCCHTOCSY") or [None])[0]
    roots13 = None
    if h13 is not None and not stop():
        d13 = os.path.join(project, h13["job"])
        try:
            S13 = read_ucsf(TP.find_ucsf(d13))
            if auto(h13):
                Sc = read_ucsf(TP.find_ucsf(os.path.join(project, cch["job"]))) if cch else None
                Sh = read_ucsf(TP.find_ucsf(os.path.join(project, hcch["job"]))) if hcch else None
                cs, hh = {}, {}
                for r, x in kept.get("CcoNH", []):
                    cs.setdefault(r, []).append(x)
                for k in ("HcoNH", "HBHAcoNH"):
                    for r, x in kept.get(k, []):
                        hh.setdefault(r, []).append(x)
                hn_pairs = np.array([[c, h] for r in cs for c in cs[r] for h in hh.get(r, [])])
                r13, tab, cal13 = TP.roots_13c(S13, Sc, Sh, hn_pairs if len(hn_pairs) else None, level=c13_level or level)
                for c in cal13:
                    out["calibration"]["%s->%s" % (c["source"], h13["job"])] = dict(kind="13C", d_heavy=round(float(c["dC"]), 3), d_h=round(float(c["dH"]), 4), n=int(c["n"]), against=h13["job"])
                k = tab["keep"]
                out["tables"][h13["job"]] = _save(d13, h13["job"], S13.axes, [([h, c], hv, 1.0) for c, h, hv in zip(tab["C"][k], tab["H"][k], tab["height"][k])], "2D 13C HSQC (autoPilot)")
                roots13 = np.c_[tab["C"][k], tab["H"][k]]
                log("13C-HSQC %s: %d CLIP peaks, %d kept by TOCSY evidence (%s rule)" % (h13["job"], len(tab["C"]), int(k.sum()), c13_level or level))
            else:
                t = peaktable.load(d13)
                dims = [x["axis"] for x in t["dims"]]
                roots13 = np.array([[q["pos"][dims.index("13C")]["ppm"], q["pos"][dims.index("1H")]["ppm"]] for q in t["peaks"]])
                out["tables"][h13["job"]] = len(roots13)
        except Exception as e:
            out["failed"][h13["job"]] = "%s: %s" % (type(e).__name__, e)
    for s, kind in ((cch, "CCH"), (hcch, "HCCH")):
        if s is None or stop():
            continue
        d = os.path.join(project, s["job"])
        if not auto(s):
            out["tables"][s["job"]] = len(peaktable.load(d).get("peaks") or [])
            continue
        if roots13 is None or not len(roots13):
            out["failed"][s["job"]] = "no 13C-HSQC roots"
            continue
        try:
            path = TP.find_ucsf(d)
            S = read_ucsf(path)
            rows, _, info = TP.from_spectrum(path, kind, _roots_for(roots13, os.path.join(project, h13["job"]), d, "13C"))
            pos = (lambda r: [r[2], r[0], r[1]]) if kind == "CCH" else (lambda r: [r[0], r[1], r[2]])
            out["tables"][s["job"]] = _save(d, s["job"], S.axes, [(pos(r), r[3], 1.0) for r in rows], kind + "-TOCSY (autoPilot)")
            out["calibration"][s["job"]] = dict(kind=kind, d_heavy=round(float(info["dc"]), 3), d_h=round(float(info["dh"]), 4), n=int(info.get("n", 0) or 0), against=h13["job"])
            log("%s-TOCSY %s: %d strip peaks (P >= %.1f)" % (kind, s["job"], out["tables"][s["job"]], TP.P_KEEP))
        except Exception as e:
            out["failed"][s["job"]] = "%s: %s" % (type(e).__name__, e)
    # the aromatic ring 2D (autoassign/aromatic.py): CLIP peaks of the major sign in the ring 1H window (5.8 - 9 ppm)
    for kind in ("AROHD", "AROHE", "HSQCARO"):
        for s in by.get(kind) or []:
            if stop() or not auto(s):
                continue
            d = os.path.join(project, s["job"])
            try:
                from .. import picking as PK2
                S = read_ucsf(TP.find_ucsf(d))
                ax = S.axes
                iC = [a.label for a in ax].index("13C")
                D = np.asarray(S.data, float)
                axs, D = (ax, D) if iC == 0 else (ax[::-1], D.T)
                pk = PK2.pick(D, [axs[0], axs[1]], mult=6.0, contrast=10.0, sign=0)["peaks"]
                hv = np.array([q["height"] for q in pk]) if pk else np.zeros(0)
                sg = 1 if not len(hv) or hv[hv > 0].sum() >= -hv[hv < 0].sum() else -1
                keep = [q for q in pk if np.sign(q["height"]) == sg and 5.8 <= q["pos"][1] <= 9.0]
                order = (lambda q: [q["pos"][1], q["pos"][0]]) if iC == 0 else (lambda q: [q["pos"][0], q["pos"][1]])    # the table holds the direct dimension first
                out["tables"][s["job"]] = _save(d, s["job"], S.axes, [(order(q), q["height"], 1.0) for q in keep], kind + " (autoPilot)")
                log("%s %s: %d ring peaks (CLIP, major sign %s)" % (kind, s["job"], len(keep), "+" if sg > 0 else "-"))
            except Exception as e:
                out["failed"][s["job"]] = "%s: %s" % (type(e).__name__, e)
    # NOESY
    R15 = roots[amide] if len(roots) else roots
    for exp, kind_np, rts in (("NOESY", "N15", R15), ("NOESY13C", "N13", roots13)):
        for s in by.get(exp) or []:
            if stop():
                return out
            d = os.path.join(project, s["job"])
            if not auto(s):
                out["tables"][s["job"]] = len(peaktable.load(d).get("peaks") or [])
                continue
            if rts is None or not len(rts):
                out["failed"][s["job"]] = "no %s roots" % ("15N-HSQC" if exp == "NOESY" else "13C-HSQC")
                continue
            try:
                path = TP.find_ucsf(d)
                S = read_ucsf(path)
                rj = _roots_for(rts, os.path.join(project, (hs if exp == "NOESY" else h13)["job"]), d, "15N" if exp == "NOESY" else "13C", log)
                pref = np.r_[R15[:, 1] if len(R15) else [], roots13[:, 1] if roots13 is not None and len(roots13) else []]
                rows, info = NP.from_spectrum(path, kind_np, rj, pref if len(pref) else None)
                dt = NP.decoy_threshold(S, rj + [info["dx"], info["dh"]], kind_np, partner_ref=None if not len(pref) else pref + info["dh"])
                keep = rows[rows[:, 4] >= dt["p"]]
                diag = np.c_[rj[:, 1] + info["dh"], rj[:, 0] + info["dx"], rj[:, 1] + info["dh"], np.ones(len(rj)), np.ones(len(rj))]
                allr = np.r_[keep, diag]
                out["tables"][s["job"]] = _save(d, s["job"], S.axes, [([r[2], r[1], r[0]], r[3], r[4]) for r in allr], exp + " (autoPilot)")
                out["calibration"][s["job"]] = dict(kind=exp, d_heavy=round(float(info["dx"]), 3), d_h=round(float(info["dh"]), 4), n=int(info["n_diag"]), against=(hs if exp == "NOESY" else h13)["job"])
                out.setdefault("noesy_fdr", {})[s["job"]] = dict(p=dt["p"], fdr=dt["fdr_at_p"], flag=bool(dt["flag"]))
                log("%s %s: %d peaks with P >= %.2f (decoy FDR %.0f %%) + %d diagonal" % (exp, s["job"], len(keep), dt["p"], 100 * dt["fdr_at_p"], len(rts)))
            except Exception as e:
                out["failed"][s["job"]] = "%s: %s" % (type(e).__name__, e)
    return out


# ---------------------------------------------------------------------------------------------------- the 3D tables by autopick with decoy contrast
STRIP_DIR = os.path.join("PheasantNMR", "autopilot", "strip-tables")


def peaktable_path(d: str) -> str:
    from .. import peaktable
    return peaktable.peaks_path(d)


DECOY_KINDS = ("HNCO", "HNcaCO", "HNCA", "HNcoCA", "CBCANH", "CBCAcoNH", "HNCACBi", "HCCHCOSY", "CcoNH", "HcoNH", "HBHAcoNH", "HBHANH", "TOCSY", "HNCANNH", "NOESY", "HCCHTOCSY", "CCHTOCSY", "NOESY13C")
GB_PER_PICK = 3.0                            # memory of one 3D pick (the cube and the maximum filter, about 3.6 x the cube)


def _decoy_one(path: str, kind: str, roots, workdir: str, target=None):
    """one 3D in its own process (python -m pheasant_nmr.autopick): (positions in table order, heights, p, axes (label, sf), info)"""
    import json
    import subprocess
    import sys
    import tempfile
    os.makedirs(workdir, exist_ok=True)
    fd, rf = tempfile.mkstemp(suffix=".npy", dir=workdir)
    os.close(fd)
    np.save(rf, np.asarray(roots, float))
    out = rf[:-4] + ".json"
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = "1"
    pr = subprocess.run([sys.executable, "-m", "pheasant_nmr.autopick", path, kind, rf, out] + ([str(target)] if target else []), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    try:
        doc = json.load(open(out))
    except (OSError, ValueError):
        raise RuntimeError("autopick of %s ended without a result (exit %s): %s" % (os.path.basename(path), pr.returncode, (pr.stderr or "")[-300:]))
    finally:
        for f in (rf, out):
            if os.path.exists(f):
                os.remove(f)
    info = doc["info"]
    if info.get("offset"):
        info["offset"] = tuple(info["offset"])
    return doc["pos"], doc["height"], doc["p"], doc["axes"], info


def pick_4d(project: str, spectra: List[dict], out: Dict, log: Callable[[str], None]) -> None:
    """the 4D NOESY with peaks "auto": the automatic 4D picking (nus4d.service.auto_pick: candidates, cross-check with the 3D NOESY of the project, saved to the job's table);
    a 4D without a reconstructed spectrum fails (not processed)"""
    from ..nus4d import service as N4
    for s in spectra:
        if not str(s.get("kind", "")).startswith("NOESY4D") or s.get("peaks") == "existing":
            continue
        try:
            r = N4.auto_pick(os.path.join(project, s["job"]), project)
            out["tables"][s["job"]] = int(r.get("saved") or 0)
            log("%s %s: %s peaks (4D picking, checked against %s: %s of %s confirmed)" % (s["kind"], s["job"], r.get("saved"), r.get("check3d"), r.get("confirmed"), r.get("checked")))
        except Exception as e:
            out["failed"][s["job"]] = "4D picking: %s: %s" % (type(e).__name__, e)


def pick_all(project: str, spectra: List[dict], log: Callable[[str], None], cancel=None, method: str = "decoy", workers: int = 4, level: str = "standard",
             c13_level: str = None, strip_kinds=()) -> Dict:
    """autoPilot step b. The 2D tables as before (the 15N-HSQC amides: S/N, feet, support in the HN-based 3D, NH2 pairs; the 13C-HSQC by counted TOCSY evidence:
    the strip picking gives that evidence). ``method`` "decoy" (default since): every 3D table is then picked again with autopick (pheasant_nmr/autopick.py:
    every peak at its own 3D position, the contrast by HSQC-root decoys, FDR 1 % / 10 % for TOCSY and NOESY; research autopick_vs_strip: ICV68 backbone 78/80, ICV84
    80/81 against 76/81, 74/81 with the strip tables); "strip": the strip tables of . The 3D are picked ``workers`` at a time, each in its own process.
    ``level``: the picking level (autopick.PICK_LEVELS: strict / standard / weak;) for the FDR targets and the 13C-HSQC roots; ``c13_level``: another rule
    for the 13C-HSQC roots only (autoPilot's side-chain retry, first step). ``strip_kinds``: kinds that keep their strip table in the decoy mode (autoPilot's backbone
    retry chose the strip tables for the HN backbone 3D). The strip tables of the decoy mode are kept in STRIP_DIR of the project (``strip_tables``)."""
    import shutil
    from .. import autopick as AK
    out = pick_all_strip(project, spectra, log, cancel, level, c13_level)
    if method != "decoy" or (cancel is not None and cancel.is_set()):
        pick_4d(project, spectra, out, log)
        return out
    sdir = os.path.join(project, STRIP_DIR)
    os.makedirs(sdir, exist_ok=True)
    for s in spectra:
        if s["kind"] in DECOY_KINDS and s.get("peaks") != "existing" and s["job"] not in out["failed"]:
            f = peaktable_path(os.path.join(project, s["job"]))
            if os.path.isfile(f):
                shutil.copy2(f, os.path.join(sdir, s["job"] + ".peaks.json"))
    out["strip_tables"] = sdir
    import concurrent.futures as cf
    from .. import peaktable
    from ..autoassign import tocsy_pick as TP
    roots = {}
    for kind, nuc in (("HSQC", "15N"), ("HSQC13C", "13C")):
        j = next((s["job"] for s in spectra if s["kind"] == kind), None)
        if j is None:
            continue
        t = peaktable.load(os.path.join(project, j)) or {}
        dims = [d["axis"] for d in t.get("dims") or []]
        if nuc in dims and "1H" in dims:
            roots[nuc] = (j, np.array([[q["pos"][dims.index(nuc)]["ppm"], q["pos"][dims.index("1H")]["ppm"]] for q in t["peaks"]]))
    todo = []
    for s in spectra:
        if s["kind"] not in DECOY_KINDS or s["kind"] in strip_kinds or s.get("peaks") == "existing" or s["job"] in out["failed"]:
            continue
        nuc = "13C" if s["kind"] in ("HCCHTOCSY", "CCHTOCSY", "NOESY13C", "HCCHCOSY") else "15N"
        if nuc not in roots:
            continue
        try:
            todo.append((s, TP.find_ucsf(os.path.join(project, s["job"])), nuc))
        except Exception as e:
            out["failed"][s["job"]] = "%s: %s" % (type(e).__name__, e)
    if not todo:
        return out
    from .. import memguard                                                  # /proc/meminfo (Linux) -> memguard (Linux, macOS, Windows; PHEASANT_MEM_GB)
    avail = memguard.available()
    avail = avail / memguard.GB if avail else None
    nw = max(1, min(int(workers or 1), len(todo), int(avail // GB_PER_PICK) if avail else int(workers or 1)))
    log("autopick of %d 3D (contrast by HSQC-root decoys), %d at a time; picking level: %s" % (len(todo), nw, AK.PICK_LEVELS[level]["label"]))
    work = os.path.join(project, "PheasantNMR", "autopilot", "autopick-tmp")
    with cf.ThreadPoolExecutor(max_workers=nw) as ex:                      # each thread waits for its own process (python -m pheasant_nmr.autopick)
        futs = {ex.submit(_decoy_one, path, s["kind"], _roots_for(roots[nuc][1], os.path.join(project, roots[nuc][0]), os.path.join(project, s["job"]), nuc), work,
                          AK.fdr_for(s["kind"], level)): (s, nuc) for s, path, nuc in todo}
        for fu in cf.as_completed(futs):
            s, nuc = futs[fu]
            job = s["job"]
            try:
                pos, hs, ps, ax, info = fu.result()
            except Exception as e:
                out["failed"][job] = "autopick: %s: %s" % (type(e).__name__, e)
                continue
            if info.get("method") != "HSQC-root decoys":
                log("%s %s: autopick by %s (the strip table is kept)" % (s["kind"], job, info.get("method")))
                continue
            if int(info.get("n_on") or 0) < max(10, 0.1 * len(roots[nuc][1])):    # almost nothing on the HSQC peaks (a spectrum badly phased, mirrored or of another sample:
                log("%s %s: autopick found only %d peaks on HSQC peaks (the strip table is kept; check this spectrum)" % (s["kind"], job, int(info.get("n_on") or 0)))   # R4 HNCACB 0 peaks
                out["notes"].append("%s %s: autopick found almost nothing on the HSQC peaks; check the spectrum (phase, orientation)" % (s["kind"], job))
                continue
            t = peaktable.new_table(job, [dict(axis=lab, sf_mhz=sf) for lab, sf in ax[::-1]], s["kind"] + " (autoPilot autopick)")
            t["peaks"] = [peaktable.new_peak(i + 1, p_, height=h, pos_source="picked", origin=dict(kind="autopilot", method="autopick", p=round(pr, 3)))
                          for i, (p_, h, pr) in enumerate(zip(pos, hs, ps))]
            peaktable.save(os.path.join(project, job), t)
            out["tables"][job] = len(pos)
            out["calibration"][job] = dict(kind=s["kind"], d_heavy=round(info["offset"][0], 3), d_h=round(info["offset"][1], 4), n=int(info["n_on"]), against=roots[nuc][0])
            if s["kind"] in ("NOESY", "NOESY13C"):
                out.setdefault("noesy_fdr", {})[job] = dict(p=None, fdr=info["fdr"], flag=False)
            log("%s %s: %d peaks (autopick, contrast %.0f by HSQC-root decoys, FDR %.0f %%, %d on HSQC peaks); calibration against the %s-HSQC %+.3f / %+.4f ppm" % (
                s["kind"], job, len(pos), info["contrast"], 100 * info["fdr"], info["n_on"], nuc, info["offset"][0], info["offset"][1]))
    pick_4d(project, spectra, out, log)                              # the 4D last: their picks are checked against the 3D NOESY tables just made
    return out


def repick(project: str, spectra: List[dict], targets: Dict[str, float], log: Callable[[str], None]) -> Dict[str, int]:
    """autopick of the jobs in ``targets`` again with the given FDR (the side-chain retry of autoPilot): the table is replaced as in pick_all;
    returns {job: peaks} of the tables written"""
    from .. import peaktable
    from ..autoassign import tocsy_pick as TP
    roots = {}
    for kind, nuc in (("HSQC", "15N"), ("HSQC13C", "13C")):
        j = next((s["job"] for s in spectra if s["kind"] == kind), None)
        t = peaktable.load(os.path.join(project, j)) if j else None
        dims = [d["axis"] for d in (t or {}).get("dims") or []]
        if t and nuc in dims and "1H" in dims:
            roots[nuc] = (j, np.array([[q["pos"][dims.index(nuc)]["ppm"], q["pos"][dims.index("1H")]["ppm"]] for q in t["peaks"]]))
    work = os.path.join(project, "PheasantNMR", "autopilot", "autopick-tmp")
    done = {}
    for s in spectra:
        if s["job"] not in targets:
            continue
        nuc = "13C" if s["kind"] in ("HCCHTOCSY", "CCHTOCSY", "NOESY13C", "HCCHCOSY") else "15N"
        if nuc not in roots:
            continue
        try:
            pos, hs, ps, ax, info = _decoy_one(TP.find_ucsf(os.path.join(project, s["job"])), s["kind"],
                                               _roots_for(roots[nuc][1], os.path.join(project, roots[nuc][0]), os.path.join(project, s["job"]), nuc), work, targets[s["job"]])
        except Exception as e:
            log("%s %s: autopick at FDR %.0f %% failed (%s)" % (s["kind"], s["job"], 100 * targets[s["job"]], e))
            continue
        if info.get("method") != "HSQC-root decoys" or int(info.get("n_on") or 0) < max(10, 0.1 * len(roots[nuc][1])):
            log("%s %s: autopick at FDR %.0f %% gave no usable table (kept as it was)" % (s["kind"], s["job"], 100 * targets[s["job"]]))
            continue
        t = peaktable.new_table(s["job"], [dict(axis=lab, sf_mhz=sf) for lab, sf in ax[::-1]], s["kind"] + " (autoPilot autopick, FDR %.0f %%)" % (100 * targets[s["job"]]))
        t["peaks"] = [peaktable.new_peak(i + 1, p_, height=h, pos_source="picked", origin=dict(kind="autopilot", method="autopick", p=round(pr, 3)))
                      for i, (p_, h, pr) in enumerate(zip(pos, hs, ps))]
        peaktable.save(os.path.join(project, s["job"]), t)
        done[s["job"]] = len(pos)
        log("%s %s: %d peaks (autopick, FDR %.0f %%, contrast %.0f)" % (s["kind"], s["job"], len(pos), 100 * targets[s["job"]], info["contrast"]))
    return done
