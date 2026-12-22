"""NOESY assignment guided by a template structure (15N-NOESY-HSQC and 13C-NOESY-HSQC).

For every NOE peak the strip gives the source (the amide proton of an assigned HSQC root, or the proton of an assigned CH group) and the indirect 1H shift gives the target.
The template structure provides the candidates: the proton groups within a distance cutoff of the source, each with the shift it should have, the assigned shift where that
proton is assigned (narrow), else the predicted shift (S2CS of the same structure, or typical shifts; wide). The probability of a candidate is its likelihood (shift agreement
x chance of seeing a contact at that distance) against all others and against "none of them":

    L(t) = N(delta; mu_t, sigma_t) x p_det(r_st)        p_det(r) = 1 / (1 + exp((r - r50) / w))
    p(t | peak) = L(t) / (L_null + sum L)               L_null = null_weight / span

Reciprocity: a contact s -> t that is also seen from t (a peak in the strip of t at the shift of s) is more likely real; if the strip of t exists and shows nothing there, less.
Diagonal peaks (indirect shift equal to the proton of the strip) are not counted. A template is required.
Reported: ``assigned`` = peaks with p >= 0.1 for the best candidate, ``success`` = p >= 0.8 (and the share of all non-diagonal peaks), ``unexplained`` = peaks the template
explains with p < 0.1 (another conformation, an unassigned proton, an impurity or an artefact), a list to check.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from . import template as T

R_CUT, R50, W_DET = 6.5, 5.0, 0.45            # contacts farther than R_CUT A are not candidates; half of the contacts are seen at R50 A
NULL_WEIGHT, SPAN = 0.05, 8.0                 # the weight of "no candidate explains this peak" and the width (ppm) it is spread over
P_REAL_CLIP = (0.02, 0.98)                    # the picker's probability (strip-picked peaks, strippick.py), clipped; the prior of "real" against the noise level of the strip
USE_P_REAL = True
SIG_ASSIGNED, SIG_FLOOR = 0.03, 0.12          # the width of an assigned proton shift; the least width of a predicted one
DIAG_TOL = 0.045
RECIP_TOL, RECIP_YES, RECIP_NO = 0.05, 3.0, 0.5
STRIP_SURE = 0.8                              # a peak on overlapping strips goes to one of them when it holds this share of the probability


HEAVY_DIAG_TOL = 0.5          # ppm: a 4D peak is on the diagonal only when its source heavy atom is the strip's own too
HEAVY_UNKNOWN = 0.3           # the weight of a candidate whose heavy atom has no shift (assigned or predicted) in a 4D NOESY


def _gauss(x: float, mu: float, sig: float) -> float:
    return float(np.exp(-0.5 * ((x - mu) / sig) ** 2) / (sig * 2.5066282746))


def _p_det(r: float) -> float:
    return float(1.0 / (1.0 + np.exp((r - R50) / W_DET)))


class Model:
    """The sites of a template with their shifts and distances. ``A``: ``writeback.Assigned`` (the assigned atoms of the result), ``prior``: the predicted shifts as
    ``{(residue, NEF atom): [(value, sigma)]}`` (``service.side_chain_prior``)."""

    def __init__(self, sites: List[T.Site], r6: np.ndarray, A, prior: dict):
        self.sites, self.R = sites, T.r_eff(r6)
        self.index = {(s.res, s.name): k for k, s in enumerate(sites)}
        self.A, self.prior = A, prior
        built = [self._components(s) for s in sites]
        self.comps = [c for c, _, _ in built]
        self.wts = [w for _, w, _ in built]                  # the weight of every component (sum 1)
        self.src = [x for _, _, x in built]                  # assigned (p >= 0.8) / probable (0.5-0.8) / predicted (docs/SIDECHAIN_V2.md)

    def _predicted(self, s: T.Site) -> List[Tuple[float, float, bool]]:
        key = "H" + s.carbon[1:] if s.carbon != "N" else "H"
        out = []
        for suf in ("", "x", "y", "%"):
            for v, u in self.prior.get((s.res, key + suf), []):
                out.append((float(v), float(np.hypot(max(u, 0.0), SIG_FLOOR)), False))
        if s.name == "H" and not out:
            out = [(8.3, 0.7, False)]
        return out

    def _components(self, s: T.Site):
        """([(shift, sigma, assigned)], weights, source) of the shifts the proton group can show. An assigned shift with probability p is a mixture: weight p on the
        assigned shift (sharp), 1 - p on the predicted one (wide), since the assignment may be wrong; source = assigned (p >= 0.8), probable (0.5-0.8) or predicted."""
        A = self.A
        got: List[Tuple[float, float]] = []
        if s.name == "H":
            r = A.N.get(s.res)
            hv = [(rt[2], rt[3]) for rt in A.roots if rt[0] == s.res]
            if r is not None and hv:
                got = [(float(hv[0][0]), float(hv[0][1]))]
        elif s.name == "HA" and s.carbon == "CA":
            got = [(float(h), float(p)) for name, car, tag, h, p in A.protons.get(s.res, []) if car == "CA"]
        else:
            got = [(float(h), float(p)) for name, car, tag, h, p in A.protons.get(s.res, []) if car == s.carbon]
        pred = self._predicted(s)
        if not got:
            n = len(pred)
            return pred, [1.0 / n] * n if n else [], "predicted"
        pbar = float(np.clip(np.mean([p for _, p in got]), 0.0, 1.0))
        comps = [(h, SIG_ASSIGNED, True) for h, _ in got]
        wts = [pbar / len(got)] * len(got)
        if pbar < 1.0 and pred:
            comps += pred
            wts += [(1.0 - pbar) / len(pred)] * len(pred)
        else:
            wts = [1.0 / len(got)] * len(got)
        return comps, wts, "assigned" if pbar >= 0.8 else "probable"

    def heavy_of(self, k: int):
        """(shift, sigma) of the heavy atom that carries proton site k (the amide N, or its carbon): assigned, else predicted, else None (the 4D NOESY)"""
        s = self.sites[k]
        if s.name == "H" or s.carbon == "N":
            v = self.A.N.get(s.res)
            return (float(v[0]), 0.25) if v else None
        v = self.A.carbon.get((s.res, s.carbon))
        if v:
            return (float(v[0]), 0.3)
        for v, u in self.prior.get((s.res, s.carbon), []):
            return (float(v), float(np.hypot(max(u, 0.0), 1.0)))
        return None

    def label(self, k: int) -> str:
        """The atom name of a site for a label: H, HA, HB* (the protons of a CH2 / methyl as a group), HD1 (one aromatic proton)."""
        s = self.sites[k]
        return s.name + ("*" if s.xyz.shape[1] > 1 else "")

    def shift_of(self, k: int) -> Optional[float]:
        c = self.comps[k]
        return c[0][0] if c else None


def _noise_level(M, kk: int, strips: Dict[int, List[float]], r_cut: float, cache: Dict[int, float]) -> float:
    """the mean sum of candidate likelihoods (shift x detection x reciprocity) of strip kk for a peak at a random position (-0.5 ... 10.5 ppm): what noise gets by chance"""
    if kk in cache:
        return cache[kk]
    grid = np.linspace(-0.5, 10.5, 221)
    tot = np.zeros(len(grid))
    mu_s = M.shift_of(kk)
    for t in np.flatnonzero(M.R[kk] <= r_cut):
        if t == kk or not M.comps[t]:
            continue
        f = _p_det(M.R[kk, t])
        if t in strips:
            hit = mu_s is not None and any(abs(d - mu_s) <= RECIP_TOL for d in strips[t])
            f *= RECIP_YES if hit else RECIP_NO
        for (mu, sg, _), w in zip(M.comps[t], M.wts[t]):
            tot += f * w * np.exp(-0.5 * ((grid - mu) / sg) ** 2) / (sg * np.sqrt(2 * np.pi))
    cache[kk] = float(tot.mean()) + NULL_WEIGHT / SPAN
    return cache[kk]


def assign(model: Model, peaks: List[dict], r_cut: float = R_CUT) -> dict:
    """``peaks``: dicts ``id``, ``job``, ``kind``, ``strip`` = (residue, site name) of the source or None, ``delta`` = the indirect 1H shift (the offsets of the spectrum added), ``own`` = the shift of
    the proton of the strip. Returns the assignment of every peak and the numbers (see the module text)."""
    M = model
    strips: Dict[int, List[float]] = {}                                           # site index -> indirect shifts seen in its strip (all spectra)
    for q in peaks:
        k = M.index.get(q["strip"]) if q["strip"] else None
        q["_k"] = k
        if k is not None and abs(q["delta"] - q["own"]) > DIAG_TOL:
            strips.setdefault(k, []).append(q["delta"])
    out, counts = [], dict(peaks=len(peaks), diagonal=0, no_strip=0, tested=0, assigned=0, success=0, unexplained=0)
    cache: Dict[int, float] = {}
    for q in peaks:
        k = q["_k"]
        rec = dict(id=q["id"], job=q["job"], kind=q["kind"], strip=q["strip"], delta=round(q["delta"], 4), height=q.get("height"), overlap=q.get("overlap") or [])
        if k is None:
            counts["no_strip"] += 1
            rec.update(state="no strip")
            out.append(rec)
            continue
        if abs(q["delta"] - q["own"]) <= DIAG_TOL and (q.get("dheavy") is None or q.get("own_heavy") is None or abs(q["dheavy"] - q["own_heavy"]) <= HEAVY_DIAG_TOL):
            counts["diagonal"] += 1
            rec.update(state="diagonal")
            out.append(rec)
            continue
        counts["tested"] += 1
        # the strips this peak can belong to: its own and, when its amide / CH group overlaps others at its position, theirs (one volume, more than one strip): the candidates of all
        # of them compete; the peak goes to the strip with most of the probability (``strip_p``), or stays ambiguous between the two best strips
        keys = [(tuple(q["strip"]), k)] + [(tuple(o), M.index.get(tuple(o))) for o in (q.get("overlap") or [])]
        keys = [(sk, kk) for sk, kk in keys if kk is not None]
        cands = []
        for si, (sk, kk) in enumerate(keys):
            for t in np.flatnonzero(M.R[kk] <= r_cut):
                if t == kk or any(t == x for _, x in keys):
                    continue
                comps = M.comps[t]
                if not comps:
                    continue
                dsg = q.get("delta_sig") or 0.0                                        # the precision of the indirect 1H of the spectrum (a 4D: coarse grid) widens the match
                like = sum(w * _gauss(q["delta"], mu, float(np.hypot(sg, dsg)) if dsg else sg) for (mu, sg, _), w in zip(comps, M.wts[t]))
                if like < 1e-6:
                    continue
                if q.get("dheavy") is not None:                                        # a 4D NOESY: the heavy atom of the source proton is measured too
                    amide = M.sites[t].name == "H" or M.sites[t].carbon == "N"
                    if amide != (q.get("hkind") == "N"):
                        continue
                    hv = M.heavy_of(t)
                    if hv is None:
                        like *= HEAVY_UNKNOWN
                    else:
                        sg_h = float(np.hypot(hv[1], q.get("heavy_tol") or 0.3))
                        z = (q["dheavy"] - hv[0]) / sg_h
                        if abs(z) > 4:
                            continue
                        like *= float(np.exp(-0.5 * z * z))
                L = like * _p_det(M.R[kk, t])
                if t in strips:                                                        # the strip of t exists: is there a peak at the shift of the source?
                    mu_s = M.shift_of(kk)
                    hit = mu_s is not None and any(abs(d - mu_s) <= RECIP_TOL for d in strips[t])
                    L *= RECIP_YES if hit else RECIP_NO
                cands.append((float(L), int(t), si))
        L0 = NULL_WEIGHT / SPAN
        tot = L0 + sum(c[0] for c in cands)
        pr = None
        if q.get("p_real") is not None and USE_P_REAL:                                 # the picker's probability that the peak is real (strippick), with autoNOE's own evidence:
            pr = min(max(float(q["p_real"]), P_REAL_CLIP[0]), P_REAL_CLIP[1])           # P(real, t) = p L_t / (p sum L + (1 - p) L_noise), L_noise = the candidates' sum at a random position
            Ln = sum(_noise_level(M, kk_, strips, r_cut, cache) for _, kk_ in keys) / max(len(keys), 1)
            L0 = (1.0 - pr) * Ln
            cands = [(pr * L, t, si) for L, t, si in cands]
            tot = L0 + sum(c[0] for c in cands)
        pnull = L0 / tot
        ps = np.zeros(len(keys))
        for L, t, si in cands:
            ps[si] += L / tot
        bs = int(np.argmax(ps)) if len(keys) else 0
        kk = keys[bs][1]
        post = sorted(((L / tot, t) for L, t, si in cands if si == bs), reverse=True)
        top = [dict(res=M.sites[t].res, site=M.sites[t].name, label=M.label(t), p=round(p, 4), r=round(float(M.R[kk, t]), 2), assigned=any(a for _, _, a in M.comps[t]), src=M.src[t]) for p, t in post[:4]]
        best = post[0][0] if post else 0.0
        if len(keys) > 1:
            sp = float(ps[bs] / ps.sum()) if ps.sum() > 0 else 1.0 / len(keys)
            rec.update(strip=list(keys[bs][0]), strip_p=round(sp, 3), strips=[dict(strip=list(sk), p=round(float(ps[i] / ps.sum()) if ps.sum() > 0 else 0.0, 3)) for i, (sk, _) in enumerate(keys)])
            if sp < STRIP_SURE:                                                         # not decided: the best candidate of the second strip goes with it (an ambiguous restraint)
                s2 = max((i for i in range(len(keys)) if i != bs), key=lambda i: ps[i])
                post2 = sorted(((L / tot, t) for L, t, si in cands if si == s2), reverse=True)
                if post2:
                    t2 = post2[0][1]
                    rec["alt"] = dict(strip=list(keys[s2][0]), res=M.sites[t2].res, site=M.sites[t2].name, label=M.label(t2), p=round(post2[0][0], 4), r=round(float(M.R[keys[s2][1], t2]), 2))
                    best = best + post2[0][0]                                           # the peak is explained by either: the probability of the pair of choices
        if pr is not None:
            rec.update(p_real=round(pr, 3))
        rec.update(p=round(best, 4), p_null=round(pnull, 4), candidates=top, state="assigned" if best >= 0.1 else "unexplained", strip_src=M.src[kk])
        if best >= 0.1:
            counts["assigned"] += 1
            counts["success"] += best >= 0.8
        else:
            counts["unexplained"] += 1
        out.append(rec)
    n = max(counts["tested"], 1)
    summ = dict(counts, assigned_pct=100.0 * counts["assigned"] / n, success_pct=100.0 * counts["success"] / n, unexplained_pct=100.0 * counts["unexplained"] / n)
    ass = [r for r in out if r["state"] == "assigned"]
    ranges = dict(intra=0, sequential=0, medium=0, long=0)
    for r in ass:
        c = r["candidates"][0]
        d = abs(c["res"] - r["strip"][0])
        ranges["intra" if d == 0 else "sequential" if d == 1 else "medium" if d <= 4 else "long"] += 1
    summ["ranges"] = ranges
    summ["median_distance"] = float(np.median([r["candidates"][0]["r"] for r in ass])) if ass else None
    summ["by_kind"] = {}
    for kind in sorted({r["kind"] for r in out}):
        sel = [r for r in out if r["kind"] == kind]
        a = [r for r in sel if r["state"] == "assigned"]
        summ["by_kind"][kind] = dict(peaks=len(sel), tested=sum(1 for r in sel if r["state"] in ("assigned", "unexplained")), assigned=len(a), success=sum(1 for r in a if r["p"] >= 0.8),
                                      unexplained=sum(1 for r in sel if r["state"] == "unexplained"), no_strip=sum(1 for r in sel if r["state"] == "no strip"), rho=_rho(sel))
    return dict(peaks=out, summary=summ)


def _rho(sel: List[dict]) -> Optional[float]:
    """The self-check of a NOESY: the heights of the assigned peaks (p >= 0.8) against the distances of their assignment, each height relative to the median of its own strip (the Spearman
    coefficient of log height with -log r; an NOE falls with r^-6: clearly positive when the assignments and the heights agree). None when there are too few peaks or no heights."""
    from scipy.stats import spearmanr
    by: Dict[tuple, list] = {}
    for r in sel:
        if r["state"] in ("assigned", "unexplained") and r.get("height"):
            by.setdefault(tuple(r["strip"]), []).append(np.log10(abs(r["height"])))
    med = {k: float(np.median(v)) for k, v in by.items() if len(v) >= 4}
    x = [(np.log10(abs(r["height"])) - med[tuple(r["strip"])], -np.log(r["candidates"][0]["r"])) for r in sel if r["state"] == "assigned" and r["p"] >= 0.8 and r.get("height") and tuple(r["strip"]) in med]
    if len(x) < 20:
        return None
    return float(spearmanr([a for a, _ in x], [b for _, b in x])[0])


def missing_contacts(model: Model, peaks_out: List[dict], r_max: float = 3.5, limit: int = 30) -> List[dict]:
    """Close contacts (``r_max`` A) of the amide protons with an assigned strip that no peak shows: a check of the template (or a contact that exchange or overlap hides)."""
    M = model
    seen: Dict[Tuple[int, str], List[float]] = {}
    for r in peaks_out:
        if r.get("strip") and r.get("state") in ("assigned", "unexplained", "diagonal"):
            seen.setdefault(tuple(r["strip"]), []).append(r["delta"])
    out = []
    for key, deltas in seen.items():
        k = M.index.get(key)
        if k is None or key[1] != "H":
            continue
        for t in np.flatnonzero(M.R[k] <= r_max):
            mu = M.shift_of(int(t))
            if mu is None or not M.comps[t] or not any(a for _, _, a in M.comps[t]):
                continue
            if not any(abs(d - mu) <= 0.06 for d in deltas):
                out.append(dict(strip=list(key), res=M.sites[t].res, site=M.sites[t].name, r=round(float(M.R[k, t]), 2), shift=round(mu, 3)))
    out.sort(key=lambda x: x["r"])
    return out[:limit]


def peaks_from_table(table: dict, kind: str, job: str, A, offsets: dict, frames, axis_of: dict) -> List[dict]:
    """The NOE peaks of a peak table (kind ``NOESY`` = 15N-NOESY-HSQC or ``NOESY13C``) as the input of ``assign``: the strip each peak belongs to (the assigned HSQC root / CH group on its direct
    dimensions, after the offsets of the spectrum), the proton shift of the strip and the indirect 1H shift."""
    from . import writeback as wb
    axes = [d.get("axis") for d in table.get("dims", [])]
    col = wb.frame_columns(axes, kind, frames, axis_of)
    out = []
    for q in table.get("peaks", []):
        pos = q.get("pos") or []
        if len(pos) != len(axes) or any(x.get("ppm") is None for x in pos):
            continue
        v = {fr: float(pos[col[fr]]["ppm"]) + wb._off(offsets, fr) for fr in frames}
        strip, over = None, []
        if kind == "NOESY":
            r = A.root_near(v["N"], v["H"])
            strip = (r[0], "H") if r else None
            if r:                                                         # other amides that this peak could belong to as well: the volume is shared, the distance is not known
                over = sorted({(x, "H") for x in A.roots_within(v["N"], v["H"]) if x != r[0]})
        else:
            g = A.group_near(v["CALI"], v["H"])
            strip = (g[1], "H" + g[2][1:]) if g else None
            if g:                                                         # other CH groups (not the same carbon) at this position
                over = sorted({(x[0], "H" + x[1][1:]) for x in A.groups_within(v["CALI"], v["H"]) if (x[0], x[1]) != (g[1], g[2])})
        pr = (q.get("origin") or {}).get("p")                              # the probability of a strip-picked peak (strippick.py), None for others
        out.append(dict(id=q.get("id"), job=job, kind=kind, strip=strip, own=v["H"], delta=v["HNOE"], height=q.get("height"), overlap=[list(o) for o in over],
                        root=[round(v["N"] if kind == "NOESY" else v["CALI"], 3), round(v["H"], 4)], p_real=None if pr is None else float(pr)))
    return out


KINDS_4D = {"NOESY4D_CN": ("C", "N"), "NOESY4D_CC": ("C", "C"), "NOESY4D_NN": ("N", "N")}        # (source heavy atom, detected heavy atom)


def peaks_from_table4d(table: dict, kind: str, job: str, A, offsets: dict, heavy_tol: float = 0.3, delta_sig: float = 0.0) -> List[dict]:
    """0.7.5: the peaks of a 4D NOESY peak table (``nus4d.pick_table``: dims F4 detected 1H, F3 detected heavy atom, F2 source 1H, F1 source heavy atom) as the input of ``assign``:
    the strip = the assigned amide (detected N) or CH group (detected C); ``delta`` = the source 1H; ``dheavy`` = the source heavy atom, which ``assign`` matches as well.
    ``offsets``: {Hd, Xd, Hs, Xs} added to the four axes (the 4D frame onto the assignment)."""
    src, det = KINDS_4D[kind]
    out = []
    for q in table.get("peaks", []):
        pos = q.get("pos") or []
        if len(pos) != 4 or any(x.get("ppm") is None for x in pos):
            continue
        hd, xd, hs, xs = (float(pos[i]["ppm"]) + float(offsets.get(k, 0.0)) for i, k in enumerate(("Hd", "Xd", "Hs", "Xs")))
        strip, over, own_x = None, [], None
        if det == "N":
            r = A.root_near(xd, hd)
            strip = (r[0], "H") if r else None
            if r:
                over = sorted({(x, "H") for x in A.roots_within(xd, hd) if x != r[0]})
                own_x = A.N[r[0]][0]
        else:
            g = A.group_near(xd, hd)
            strip = (g[1], "H" + g[2][1:]) if g else None
            if g:
                over = sorted({(x[0], "H" + x[1][1:]) for x in A.groups_within(xd, hd) if (x[0], x[1]) != (g[1], g[2])})
                own_x = g[5]
        pr = (q.get("origin") or {}).get("p")
        out.append(dict(id=q.get("id"), job=job, kind=kind, strip=strip, own=hd, own_heavy=own_x, delta=hs, delta_sig=delta_sig, dheavy=xs, hkind=src, heavy_tol=heavy_tol, height=q.get("height"),
                        overlap=[list(o) for o in over], root=[round(xd, 3), round(hd, 4)], p_real=None if pr is None else float(pr)))
    return out


def offsets4d(table: dict, kind: str, A) -> dict:
    """the offsets {Hd, Xd, Hs, Xs} that bring a 4D NOESY table onto the assignment (calibration first): the detected pair onto the assigned amides / CH groups, the source pair onto the
    assigned CH groups (C source) or amides (N source); a grid of constant offsets with most points on an assigned group, refined by the median"""
    src, det = KINDS_4D[kind]
    P = np.array([[float(q["pos"][i]["ppm"]) for i in range(4)] for q in table.get("peaks", []) if len(q.get("pos") or []) == 4])
    if not len(P):
        return dict(Hd=0.0, Xd=0.0, Hs=0.0, Xs=0.0, matched_det=0, matched_src=0, n=0)
    refN = np.array([(n, h) for _, n, h, _ in A.roots]) if A.roots else np.zeros((0, 2))
    refC = np.array([(c, h) for c, h, *_ in A.groups if h is not None]) if A.groups else np.zeros((0, 2))

    def fit(X, H, ref, tx, th, rx):
        if not len(ref) or not len(X):
            return 0.0, 0.0, 0
        best = (0.0, 0.0, -1)
        for dx in np.arange(-rx, rx + 1e-9, tx / 2):
            for dh in np.arange(-0.08, 0.0801, th / 2):
                d = np.min(((X[:, None] + dx - ref[None, :, 0]) / tx) ** 2 + ((H[:, None] + dh - ref[None, :, 1]) / th) ** 2, axis=1)
                n = int((d <= 1).sum())
                if n > best[2]:
                    best = (dx, dh, n)
        dx, dh = best[0], best[1]
        for _ in range(3):
            dd = ((X[:, None] + dx - ref[None, :, 0]) / tx) ** 2 + ((H[:, None] + dh - ref[None, :, 1]) / th) ** 2
            k = np.argmin(dd, axis=1); ok = dd[np.arange(len(X)), k] <= 1
            if ok.sum() < 5:
                break
            dx += float(np.median(ref[k[ok], 0] - (X[ok] + dx))); dh += float(np.median(ref[k[ok], 1] - (H[ok] + dh)))
        return dx, dh, best[2]
    sub = P[np.random.default_rng(0).choice(len(P), min(len(P), 1500), replace=False)]
    xd, hd, nd = fit(sub[:, 1], sub[:, 0], refN if det == "N" else refC, 0.3 if det == "N" else 0.4, 0.03, 4.0)
    xs, hs, ns = fit(sub[:, 3], sub[:, 2], refN if src == "N" else refC, 0.3 if src == "N" else 0.4, 0.03, 4.0)
    return dict(Hd=hd, Xd=xd, Hs=hs, Xs=xs, matched_det=nd, matched_src=ns, n=int(len(sub)))
