"""autoProcess of a 3D: finds the phases of all three dimensions on the full cube (without LP / POLY); the caller then processes the final cube with LP and POLY.

Start: the 1H phase from the first FID (p0), F2 and F1 at 0 / 0. Three stages follow: the detected 1H, then F2, then F1. A round of a stage compares the cube at the
current phases with the cube at that dimension's p0 + 90 and takes the phase with the smallest L1 score (core.l1_best: sum of |real| over the signal points, sign-free,
water excluded), coarse grid then fine; round 1 of F2 / F1 also searches around both Bruker cases (0 / 0 and -90 / 180). A stage is settled when its correction moves the
signal by less than 1.5 deg (rounds 1-3) or 3 deg (rounds 4-5); after 5 rounds the best phase is used with a warning. The 1H (F3) stage keeps the total p1 within
core.P1_SMALL of the 3D's indirect nucleus (HN 3D: 15N, 10 deg; 13C-edited: 13C, 20 deg, scored on 1H <= twod.C13_H_MAX). It gives up (reason reported) without signal or
with fewer than 3 peaks.

The overall sign follows the experiment (core.sign_rule): HNCACB CA positive / CB negative, HN(CA)NNH diagonal negative when its F3-F2 projection mixes signs, otherwise
the major peaks positive. Temperature-dependent water referencing is always applied (TE from acqus; a warning without it). The 1H region is the given set (f3 ext), else
for an HN 3D the downfield half starting 0.3 ppm left of the carrier, else the whole width. Every cube is a full reconstruction (NUS: IST).
"""
from __future__ import annotations

import copy
import os
from typing import Callable, Optional

import numpy as np

from . import core as K


def _uniform(expdir: str) -> bool:
    try:
        from ..phaser import _is_uniform_3d
        return bool(_is_uniform_3d(expdir))
    except Exception:
        return False


def _cube(expdir: str, p: dict, ist=None, cancel=None, workers=None, progress=None):
    from .. import nus as NU
    from .. import threed as T3
    if NU.is_nus_3d(expdir) and not _uniform(expdir):
        return NU.process_nus_3d(expdir, p, ist=ist, cancel=cancel, workers=workers, progress=progress)
    return T3.process_3d(T3.read_bruker_3d(expdir), p, cancel=cancel, workers=workers, progress=progress)


# the progress bar of autoProcess 3D: the first cube 0-10 %, then 10 % per round (20, 30, 40, ...) up to 70 %, the final cube with LP and
# POLY (the caller) 70-100 %
PROG_FIRST, PROG_ROUND, PROG_SEARCH_END = 0.10, 0.10, 0.70


def _kd(ax, pos: float) -> float:
    pp = ax.ppm_scale()
    sw = ax.sw_hz / ax.obs_mhz
    return (ax.car_ppm + sw / 2.0 - float(np.interp(pos, np.arange(len(pp)), pp))) / sw


def _ki(n: int, pos: float, rev: bool) -> float:
    """fraction of an indirect dimension as the phase correction counts it (the phase is applied before REV)"""
    return ((n - 1 - pos) if rev else pos) / n


def _first_fid_p0(expdir: str, p: dict) -> float:
    from .. import nus as NU, threed as T3, pipeline as PL, funcs as f
    from ..core import Spectrum
    cube = NU.read_sparse_cube(expdir) if (NU.is_nus_3d(expdir) and not _uniform(expdir)) else T3.read_bruker_3d(expdir)
    pl = T3.plane_spectrum(cube, "f2f3")
    rows = [i for i in range(pl.data.shape[0]) if np.abs(pl.data[i, 0]).max() > 0][:4]
    s = Spectrum(np.ascontiguousarray(pl.data[rows]), [a.copy() for a in pl.axes], pl.meta)
    q = PL.merged(dict(sp=dict(p["f3"]["sp"]), zf=dict(direct=p["f3"]["zf"], indirect=2), p0=0.0, p1=0.0, ext=None))
    q["sol"] = dict(q["sol"], on=False)
    ft = PL.direct_ft(s, q)
    return float(f.autophase0(Spectrum(ft.data[:1, 0, :], [ft.axes[-1]])))


def default_region(expdir: str, p: dict):
    """(hi, lo) of the 1H region: the one set, else the HN half (an indirect dimension is 15N), else None"""
    if p["f3"].get("ext"):
        return tuple(p["f3"]["ext"])
    from ..bruker import read_jcamp
    a1 = read_jcamp(os.path.join(expdir, "acqus"))
    a2 = read_jcamp(os.path.join(expdir, "acqu2s"))
    a3 = read_jcamp(os.path.join(expdir, "acqu3s")) if os.path.isfile(os.path.join(expdir, "acqu3s")) else {}
    if "15N" in (str(a2.get("NUC1", "")).strip("<>"), str(a3.get("NUC1", "")).strip("<>")):      # 15N in F2 or in F1 (a 15N-NOESY-HSQC has the NOE 1H in acqu2s)
        sfo = float(a1["SFO1"])
        sw = float(a1["SW_h"]) / sfo
        car = float(a1["O1"]) / sfo
        return (round(car + sw / 2.0, 2), round(car + 0.3, 2))                          # the left half, 0.3 ppm from the carrier
    return None


def auto3d(expdir: str, p3: dict, ist=None, progress: Optional[Callable] = None, cancel=None, workers=None, het: Optional[list] = None) -> dict:
    """``p3``: the 3D parameters (threed.merged3d) the job would be processed with. Returns dict(ok, phases=dict(f3=(p0, p1), f2=(p0, p1), f1=(p0, p1)), ext, rev,
    rounds, warnings, reason (when not ok), sign_rule, temperature)."""
    from ..bruker import read_jcamp
    from ..exptype import program_name
    from ..reference import water_ppm
    say = progress or (lambda *a, **k: None)
    p = copy.deepcopy(p3)
    p["ref"] = dict(on=True, temp=None, water_obs=None, water_ref=None)
    a1 = read_jcamp(os.path.join(expdir, "acqus"))
    te = float(a1["TE"]) if a1.get("TE") else None
    warnings = [] if te else ["no temperature (TE) in acqus: the water referencing assumes 298 K"]
    water = water_ppm(te) if te else water_ppm(298.0)
    reg = default_region(expdir, p)
    p["f3"]["ext"] = list(reg) if reg else None
    for d in ("f1", "f2"):
        p[d]["lp"] = dict(p[d].get("lp") or {}, on=False)
        p[d]["poly"] = False
    het = list(het) if het else [str(read_jcamp(os.path.join(expdir, fn)).get("NUC1", "")).strip("<>") for fn in ("acqu2s", "acqu3s") if os.path.isfile(os.path.join(expdir, fn))]   # ``het``: the nuclei the rules follow (the 15N pass of an SM-NOESY, smnoesy.py)
    name = program_name(str(a1.get("PULPROG", "")).strip("<>"), "13C" if "13C" in het else ("15N" if "15N" in het else ""))
    rule = K.sign_rule(name)
    hbha_kind = (name or "").upper() in ("HBHANH", "HBHA(CO)NH")
    hbha_from_data = False
    if hbha_kind:                                                            # HA / HB of opposite sign or not, from the pulse program (K.hbha_rule)
        rule = K.hbha_rule(expdir)
        if rule == "unknown":                                                # no pulse program text: decided from the data below (both signs -> try HA positive / HB negative)
            rule = "positive"
            hbha_from_data = True
    out = dict(ok=False, ext=p["f3"]["ext"], rounds=[], warnings=warnings, temperature=te, water_ppm=round(water, 3), experiment=name, sign_rule=rule)
    if hbha_from_data:
        out["hbha_from_data"] = True
    ph = [_first_fid_p0(expdir, p), 0.0, 0.0, 0.0, 0.0, 0.0]
    state = dict(rev=None, n=0)
    rounds = out["rounds"]
    converged = {}

    def run(phx, half=0):
        """one cube; ``half`` 0 / 1: the first / second cube of a round (the +90 one, then the corrected one) for the progress bar"""
        q = copy.deepcopy(p)
        q["f3"]["p0"], q["f3"]["p1"], q["f2"]["p0"], q["f2"]["p1"], q["f1"]["p0"], q["f1"]["p1"] = [float(x) for x in phx]
        if state["rev"] is not None:
            q["f2"]["rev"] = bool(state["rev"])
        state["n"] += 1
        if state["n"] == 1:
            lo, hi, what = 0.0, PROG_FIRST, "pre-processing (the first cube)"
        else:
            k = len(rounds) - half                                           # the round this cube belongs to (the corrected cube comes after its round is logged)
            lo = min(PROG_SEARCH_END, PROG_FIRST + PROG_ROUND * k)
            hi = min(PROG_SEARCH_END, PROG_FIRST + PROG_ROUND * (k + 1))
            lo, hi = lo + (hi - lo) * 0.5 * half, lo + (hi - lo) * 0.5 * (half + 1)
            what = "phase check %d (%s)" % (k + 1, state.get("stage", ""))
        say(what, lo)
        sub = (lambda m, fr: say(what, lo + (hi - lo) * min(max(float(fr or 0.0), 0.0), 1.0))) if progress else None
        return _cube(expdir, q, ist, cancel, workers, progress=sub)

    C0 = run(ph)
    state["rev"] = bool(C0.meta.get("rev15n", False))
    out["rev"] = state["rev"]
    axx = C0.axes[2]
    hx = axx.ppm_scale()
    keep = np.abs(hx - water) > 0.3                                          # the water left out of every score
    # the 1H rule: an HN 3D (a 15N dimension) like the 15N-HSQC, total |p1| <= P1_SMALL 15N; a 13C 3D (13C-NOESY, HCCH / CCH-TOCSY) like the
    # 13C-HSQC, total |p1| <= P1_SMALL 13C, scored on the aliphatic 1H (<= twod.C13_H_MAX; the HA region given up)
    from .twod import C13_H_MAX
    nuc_h = "15N" if "15N" in het else "13C"
    small = K.P1_SMALL[nuc_h]
    keep_h = keep & (hx <= C13_H_MAX) if (nuc_h == "13C" and (keep & (hx <= C13_H_MAX)).sum() >= 16) else keep
    out["f3_rule"] = dict(nucleus=nuc_h, p1_window=small, h_max=C13_H_MAX if keep_h is not keep else None)
    late = [0.0] * 6                                                         # the last (settled, < tolerance) correction of a stage, added at the end
    # the stages: the common 1H (F3) first, then F2, then F1, each by the L1 score on two cubes, until its correction is settled
    for dim, i0, i1, ax in (("1H", 0, 1, 2), ("F2", 2, 3, 1), ("F1", 4, 5, 0)):
        state["stage"] = dim
        done = False
        for rnd in range(K.MAX_ROUNDS):
            dph = list(ph)
            dph[i0] += 90.0
            X = run(dph)
            A, B = C0.data, X.data
            if dim == "1H":                                                  # the L1 of the 1H on high-passed cubes (0.4 ppm running mean out, linear: it commutes with the
                A, B = _highpass(A, axx), _highpass(B, axx)                  # phase): the dispersion tail of a huge line (R4 in 8 M urea) or a rolling baseline no longer pulls the F3 phase
            idx = K.l1_points(A, B, keep_h if dim == "1H" else keep, axis=ax)
            if len(idx) < 50:
                out["reason"] = "no signal above %g x noise in the spectrum: the phases cannot be found automatically; phase it by hand" % K.L1_SNR
                return out
            n = A.shape[ax]
            kfull = np.array([_kd(axx, t) for t in range(n)]) if dim == "1H" else np.array([_ki(n, t, state["rev"] if dim == "F2" else False) for t in range(n)])
            a, b, kv = A[tuple(idx.T)], B[tuple(idx.T)], kfull[idx[:, ax]]
            if dim == "1H":                                                  # the 1H p1 rule of the 2D (core.P1_SMALL): p0 first, the total p1 within the small window
                g1 = np.arange(-small, small + 0.1, 2.0) - ph[1]
            else:
                g1 = K.L1_D1 if rnd > 0 else np.concatenate([K.L1_D1, 180.0 + K.L1_D1])    # round 1 of F2 / F1: the Bruker cases 0 / 0 and -90 / 180 both
            d0, d1, sc, base = K.l1_best(a, b, kv, d1_grid=g1)
            d0 = K.wrap(d0)
            q1, q99 = np.quantile(kv, [0.01, 0.99])
            ch = K.peak_change(d0, d1, np.array([q1, q99]))
            rounds.append(dict(stage=dim, round=rnd + 1, correction=[round(d0, 2), round(d1, 2)], change=round(ch, 2), l1_ratio=round(sc / base, 4) if base else None,
                               points=int(len(idx)), phases=[round(float(x), 2) for x in ph]))
            plateau = bool(base) and (1.0 - sc / base) < K.PLATEAU_GAIN and ch < K.PLATEAU_MAX_CHANGE
            if ch < K.tolerance(rnd) or plateau:
                late[i0], late[i1] = d0, d1
                rounds[-1]["settled"] = "plateau" if (plateau and ch >= K.tolerance(rnd)) else "tolerance"
                done = True
                break
            ph[i0] += d0
            ph[i1] += d1
            C0 = run(ph, half=1)
        converged[dim] = done
        if not done:
            warnings.append("autoProcess could not optimise the %s phase: after %d rounds the last correction still moves the signal by %.1f deg (more than %g); "
                            "the best phase found is used - check it by hand" % (dim, K.MAX_ROUNDS, rounds[-1]["change"], K.TOL_LOOSE))
    out["converged"] = all(converged.values())
    noise = 1.4826 * float(np.median(np.abs(C0.data - np.median(C0.data))))
    pk = _pick(np.abs(C0.data), noise, hx, water)
    if len(pk) < K.GIVE_UP_PEAKS:
        out["reason"] = "fewer than %d usable peaks (%d): the phases cannot be found automatically; phase it by hand" % (K.GIVE_UP_PEAKS, len(pk))
        return out
    ph = [x + y for x, y in zip(ph, late)]
    Cf = C0                                                                  # the last cube (its phases differ from the final ones by less than the tolerance)
    if rule == "hnn":                                                        # the diagonal-negative rule only when the F3-F2 projection mixes the two signs
        share = K.projection_share(Cf.data)
        out["hnn_projection_share"] = round(share, 3)
        if share < K.HNN_MIXED:
            rule = "positive"
        out["sign_rule"] = rule
    if _flip(Cf, pk, rule):
        ph[0] += 180.0
        Cf.data = -Cf.data
    if rule == "hahb":                                                       # the data must agree: the HB side mostly negative once HA is positive, else one sign (and the usual check)
        hv = Cf.axes[0].ppm_scale()[pk[:, 0]]
        vv = Cf.data[tuple(pk.T)]
        hb = vv[hv < K.HB_MAX]
        neg = float(-hb[hb < 0].sum()) / max(1e-12, float(np.abs(hb).sum())) if len(hb) else 0.0
        out["hb_negative_share"] = round(neg, 3)
        if neg < 0.6:
            out["warnings"].append("the pulse program says HA and HB of opposite sign, but only %.0f %% of the HB peaks are negative: treated as one sign" % (100 * neg))
            rule = "positive"
            out["sign_rule"] = rule
            if _flip(Cf, pk, rule):
                ph[0] += 180.0
                Cf.data = -Cf.data
    if rule == "positive" and hbha_kind and out.get("hbha_from_data"):       # HA / HB experiment without a readable pulse program: the HA / HB pattern from the data
        hv = Cf.axes[0].ppm_scale()[pk[:, 0]]
        vv = Cf.data[tuple(pk.T)] * (-1.0 if _flip(Cf, pk, "hahb") else 1.0)
        hb = vv[hv < K.HB_MAX]
        neg = float(-hb[hb < 0].sum()) / max(1e-12, float(np.abs(hb).sum())) if len(hb) else 0.0
        if neg >= 0.6:
            rule = "hahb"
            out.update(sign_rule=rule, hb_negative_share=round(neg, 3))
            out["warnings"].append("no pulse program text: HA and HB of opposite sign read from the data (%.0f %% of the HB side negative with HA positive)" % (100 * neg))
            if _flip(Cf, pk, rule):
                ph[0] += 180.0
                Cf.data = -Cf.data
    if rule == "positive":                                                   # no rule for this experiment: positive and negative peaks -> the remembered choice, else ask
        wat = np.abs(Cf.axes[2].ppm_scale() - water) <= 0.3
        share = K.minority_share(K.major_values(Cf.data, exclude=wat))
        out["minority_share"] = round(share, 3)
        if share >= K.QUARTER_SHARE:                                         # about half of each sign = dispersive lines, the detected phase off by 90 deg
            best, share0 = None, share                                       # (a phase found 136 deg away from the right one is wrong by 90 deg): try +-90 before asking
            for dd in (90.0, -90.0):
                phx = list(ph)
                phx[0] += dd
                Ct = run(phx)
                st_ = K.minority_share(K.major_values(Ct.data, exclude=wat))
                if best is None or st_ < best[0]:
                    best = (st_, dd, phx, Ct)
            if best[0] < K.QUARTER_FIXED:
                ph, Cf, share = best[2], best[3], best[0]
                if _flip(Cf, pk, rule):
                    ph[0] += 180.0
                    Cf.data = -Cf.data
                out.update(minority_share=round(share, 3), f3_quarter=best[1])
                out["warnings"].append("the detected phase was off by 90 deg (about half of the strong peaks of each sign): turned by %+.0f deg, minority sign %.1f %% -> %.1f %%" % (
                    best[1], 100 * share0, 100 * share))
        if share >= K.ASK_SHARE:
            from ..settings import sign_choice
            ch = sign_choice(str(a1.get("PULPROG", "")).strip("<>"))
            out["sign_choice"] = ch
            if ch == "B":
                ph[0] += 180.0
            elif ch is None:
                out["choose"] = True
                a0, a1_, ax_ = Cf.axes                                        # previews for the A / B choice in autoPilot: the signed projections, as the 3D page shows
                D_ = np.asarray(Cf.data)
                sproj = lambda ax: np.where(D_.max(axis=ax) >= -D_.min(axis=ax), D_.max(axis=ax), D_.min(axis=ax)).T
                out["preview"] = dict(labels=[str(ax_.label), str(a1_.label), str(a0.label)], maps=[K.preview_map(sproj(0), ax_.ppm_scale(), a1_.ppm_scale()),
                                                                                                  K.preview_map(sproj(1), ax_.ppm_scale(), a0.ppm_scale())])
    out.update(ok=True, phases=dict(f3=[round(K.wrap(ph[0]), 1), round(ph[1], 1)], f2=[round(K.wrap(ph[2]), 1), round(ph[3], 1)], f1=[round(K.wrap(ph[4]), 1), round(ph[5], 1)]),
               cubes=state["n"])
    return out


HIGHPASS_PPM = 0.4


def _highpass(D: np.ndarray, ax, ppm: float = HIGHPASS_PPM) -> np.ndarray:
    """D minus its running mean along the 1H (last) axis over ``ppm``: broad tails and baselines out, lines (a few points wide) kept"""
    from scipy.ndimage import uniform_filter1d
    n = max(5, int(round(ppm / max(ax.dppm, 1e-6))) | 1)
    D = np.asarray(D, np.float32)
    return D - uniform_filter1d(D, size=n, axis=-1, mode="nearest")


def _flip(C, pk, rule: str) -> bool:
    """True when the 1H phase must turn by 180 deg for the sign rule of the experiment"""
    A = C.data
    h1, h2 = C.axes[0].ppm_scale(), C.axes[1].ppm_scale()
    v = A[tuple(pk.T)]
    if rule == "hncacb":                                                    # CA positive: the peaks at 13C 46-70 ppm (CA; Gly CA ~45 left out) carry the sign
        sel = (h1[pk[:, 0]] > 46.0) & (h1[pk[:, 0]] < 70.0)
        return bool(v[sel].sum() < 0) if sel.any() else bool(v.sum() < 0)
    if rule == "hahb":                                                      # HA positive: the peaks at indirect 1H above 3.7 ppm carry the sign (HB opposite)
        sel = h1[pk[:, 0]] > K.HA_MIN
        return bool(v[sel].sum() < 0) if sel.any() else bool(v.sum() < 0)
    if rule == "hnn":                                                       # the diagonal (F1 15N = F2 15N) negative (the author's convention)
        sel = np.abs(h1[pk[:, 0]] - h2[pk[:, 1]]) < 0.5
        return bool(v[sel].sum() > 0) if sel.any() else bool(v.sum() < 0)
    return bool(v.sum() < 0)


def _pick(M: np.ndarray, noise: float, hx: np.ndarray, water: float) -> np.ndarray:
    """the major isolated 3D peaks over the whole 1H range, not on the water"""
    c = M[1:-1, 1:-1, 1:-1]
    loc = np.ones(c.shape, bool)
    for ax in range(3):
        for sh in (-1, 1):
            loc &= c >= np.roll(M, sh, axis=ax)[1:-1, 1:-1, 1:-1]
    idx = np.argwhere(loc) + 1
    if not len(idx):
        return idx
    v0 = M[tuple(idx.T)]
    vtop = np.sort(v0)[-20] if len(v0) >= 20 else v0.max()
    idx0 = idx
    for snr in K.PICK_SNR:                                                   # a weak spectrum: lower the threshold until enough isolated peaks
        keep = (v0 > max(snr * noise, 0.05 * vtop)) & (np.abs(hx[idx0[:, 2]] - water) > 0.3)
        idx, v = idx0[keep], v0[keep]
        o = np.argsort(-v)[:3000]
        idx, v = idx[o], v[o]
        iso = [t for t in range(len(idx)) if not ((np.abs(idx[:, 0] - idx[t, 0]) <= 3) & (np.abs(idx[:, 1] - idx[t, 1]) <= 3) & (np.abs(idx[:, 2] - idx[t, 2]) <= 8)
                                                   & (np.arange(len(idx)) != t) & (v > 0.30 * v[t])).any()]
        if len(iso) >= K.ENOUGH_ISOLATED:
            break
    if len(iso) < 3:
        return idx[np.array(iso, dtype=int)] if iso else idx[:0]
    hval = hx[idx[:, 2]]
    edges = np.linspace(np.quantile(hval, 0.01), np.quantile(hval, 0.99) + 1e-9, K.NBIN + 1)
    return idx[np.array(K.bins_pick(iso, hval, edges))]
