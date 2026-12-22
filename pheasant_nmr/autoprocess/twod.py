"""autoProcess of a 2D spectrum: the phases of both dimensions are found by iteration on the processed 2D without LP / POLY; the caller then processes it with LP and POLY.

Start: the 1H phase of the first FID (p0), indirect phase 0 / 0. Each round processes three spectra (current phases; 1H + 90; indirect + 90), takes the major isolated peaks
(5-20 over the whole 1H range), and fits the phase of each at its line centre along both axes with robust sign-free fits. Round 1 first decides the indirect case (0 / 0 or
-90 / 180; when the peaks agree with neither, the indirect phase stays 0 / 0 and the report says so). Iteration stops when every correction is < 1 deg (p0) / 2 deg (p1), after
at most 5 rounds (``core.MAX_ROUNDS``; tolerance 1.5 deg in the first three rounds, 3 deg in rounds four and five). It gives up (no phases, the reason reported) when fewer than 3
usable peaks are found, when there is no convergence in 5 rounds, or when the median residual is above 15 deg. Then the overall sign is set by the rule of the experiment
(core.sign_rule). The temperature-dependent water referencing is always on (TE of acqus; a warning without it).
The 1H region used is the one set on the page, else for an HN-detected 2D the downfield half from 0.3 ppm left of the carrier to the edge, else the whole width.
"""
from __future__ import annotations

from typing import Callable, Optional

import re

import numpy as np

from . import core as K


def _ref_on(q: dict) -> None:
    q["ref"] = dict(on=True, temp=None, water_obs=None, water_ref=None)


def default_region(spec, params: dict):
    """(hi, lo) ppm of the 1H region: the page's, else the HN half for a 15N 2D, else None (the whole width)"""
    if params.get("ext"):
        return tuple(params["ext"])
    ax_h, ax_x = spec.axes[-1], spec.axes[0]
    if str(ax_x.label) == "15N":
        sw = ax_h.sw_hz / ax_h.obs_mhz
        return (round(ax_h.car_ppm + sw / 2.0, 2), round(ax_h.car_ppm + 0.3, 2))          # author: the left half, 0.3 ppm from the carrier (4.7 -> 5.0)
    if re.match(r"^(b_)?(trosyar|hsqcar|hbcbcgcd)", str(spec.meta.get("pulprog", "")).strip("<> ").lower()):
        return AROMATIC_H                                                    # the aromatic ring 2D, the ring 1H only (the water and the aliphatic residue set the pick otherwise)
    return None


def _first_fid_p0(spec, q) -> float:
    from .. import pipeline as PL
    from .. import funcs as f
    from ..core import Spectrum
    m = dict(spec.meta)
    m.pop("nus2d", None)
    s1 = Spectrum(np.ascontiguousarray(spec.data[:4]), [a.copy() for a in spec.axes], m)
    ft = PL.direct_ft(s1, dict(q, p0=0.0, p1=0.0))
    return float(f.autophase0(Spectrum(ft.data[:1, 0, :], [ft.axes[-1]])))


def auto2d(expdir: str, params: Optional[dict] = None, spec=None, progress: Optional[Callable] = None) -> dict:
    """Returns dict(ok, phases=dict(p0, p1, p0_2, p1_2), ext, rounds, warnings, reason (when not ok), sign_rule, temperature)."""
    from .. import pipeline as PL
    from ..bruker import read_bruker
    from ..exptype import program_name
    from ..reference import water_ppm
    say = progress or (lambda *a: None)
    spec = spec if spec is not None else read_bruker(expdir)
    q = PL.merged(params)
    _ref_on(q)
    warnings = []
    te = spec.meta.get("te")
    if not te:
        warnings.append("no temperature (TE) in acqus: the water referencing assumes 298 K")
    elif str(spec.axes[-1].label) != "1H":
        warnings.append("the direct dimension is not 1H: no water referencing")
    reg = default_region(spec, q)
    q["ext"] = list(reg) if reg else None
    q["lp"] = dict(q["lp"], on=False)
    q["poly"] = dict(q["poly"], direct=False, indirect=False)
    q["sol"] = dict(q["sol"], on=False)
    water = water_ppm(te) if te else water_ppm(298.0)
    name = program_name(str(spec.meta.get("pulprog", "")))
    out = dict(ok=False, ext=q["ext"], rounds=[], warnings=warnings, temperature=te, water_ppm=round(water, 3), experiment=name, sign_rule=K.sign_rule(name))

    def run(ph):
        s = PL.process_spec(spec, dict(q, p0=ph[0], p1=ph[1], p0_2=ph[2], p1_2=ph[3]))
        return s.data, s.axes[0], s.axes[1]

    ph = [_first_fid_p0(spec, q), 0.0, 0.0, 0.0]
    pp_ = str(spec.meta.get("pulprog", "")).lower()
    ct = "CT" in str(name or "").upper().split() or "hsqcct" in pp_ or "ct-hsqc" in str(name or "").lower()     # constant-time 13C-HSQC (see _ct_refs)
    out["constant_time"] = bool(ct)
    few_ok = bool(re.match(r"^(b_)?hbcbcgcd", pp_))                          # (HB)CB(CGCD)HD / HE: 1 - 10 peaks in a small protein
    FEW_MAX = 5                                                              # 1-5 peaks: only the major peak is fixed, and the report says that only that many peaks were found
    ind_frozen = False
    case_ph = (0.0, 0.0)                                                     # the indirect case chosen in round 1
    pk = None
    converged = False
    for rnd in range(K.MAX_ROUNDS):
        say("round %d of at most %d: three spectra" % (rnd + 1, K.MAX_ROUNDS))
        R0, axx, axy = run(ph)
        Rd, _, _ = run([ph[0] + 90.0] + ph[1:])
        Ri, _, _ = run(ph[:2] + [ph[2] + 90.0, ph[3]])
        hx, hy = axx.ppm_scale(), axy.ppm_scale()
        M = np.sqrt(R0 ** 2 + Rd ** 2 + Ri ** 2)
        noise = 1.4826 * np.median(np.abs(M - np.median(M)))
        pk = _pick(M, noise, hx, water)
        if len(pk) < K.GIVE_UP_PEAKS and not (few_ok and len(pk) >= 1):
            out["reason"] = "fewer than %d usable peaks (%d): the phases cannot be found automatically; phase it by hand" % (K.GIVE_UP_PEAKS, len(pk))
            return out
        few = few_ok and len(pk) <= FEW_MAX
        dph, dw, dk, iph, iw, ik = [], [], [], [], [], []
        for i, j in pk:
            z = R0[:, j] - 1j * Rd[:, j]
            th, mag, cc = K.centre_phase(z, int(i))
            dph.append(th); dw.append(mag); dk.append(_kfrac(axx, cc))
            z = R0[i, :] - 1j * Ri[i, :]
            th, mag, cc = K.centre_phase(z, int(j))
            iph.append(th); iw.append(mag); ik.append(_kfrac(axy, cc))
        dph, dw, dk, iph, iw, ik = map(np.array, (dph, dw, dk, iph, iw, ik))
        big = np.argwhere(M > 0.05 * np.sort(M.ravel())[-20])
        span_i = float(np.ptp(hy[big[:, 1]])) if len(big) > 2 else 0.0
        info = {}
        if rnd == 0:
            case, sc = K.choose_case(iph, iw, ik, len(pk))
            info["indirect_case_scores"] = [round(x, 3) for x in sc]
            if case is None:
                ind_frozen = True
                warnings.append("the indirect phase could not be read from the peaks (they agree with neither 0 / 0 nor -90 / 180): kept 0 / 0")
            elif case != K.CASES[0]:
                ph[2], ph[3] = ph[2] + case[0], ph[3] + case[1]
                iph = iph + np.deg2rad(case[0] + case[1] * ik)
            case_ph = (ph[2], ph[3])
        gi = np.arange(-30.0, 30.1, 0.5) if K.spread_ok(hy[pk[:, 1]], span_i) else np.array([0.0])
        nuc = "13C" if str(axy.label) == "13C" else "15N"
        use = np.ones(len(dph), bool)
        if nuc == "13C" and ct:                                              # constant-time 13C-HSQC: phased on the CA and the methyls, both positive (_ct_refs)
            ref = _ct_refs(hx[pk[:, 0]], hy[pk[:, 1]], water)
            if ref.sum() >= 3:
                use = ref
        elif nuc == "13C":                                                   # 13C-HSQC: phased on the aliphatic side chains (1H <= C13_H_MAX); the HA region is given up
            al = hx[pk[:, 0]] <= C13_H_MAX
            if al.sum() >= K.ENOUGH_ISOLATED:
                use = al
        if few:                                                              # a few peaks: the 1H p0 from the strongest one, p1 kept, the indirect phase the Bruker case
            jm = int(np.argmax(dw))
            c0, c1 = float(np.degrees(np.angle(np.exp(-2j * dph[jm]))) / 2.0), 0.0
            p1i = dict(window="the strongest peak", n=int(len(pk)))
            ind_frozen = True
        else:
            c0, c1, p1i = K.choose_p1(dph[use], dw[use], dk[use], ph[1], nuc)  # 1H: p0 first, p1 only as far as needed
        p1i["peaks_used"] = int(use.sum())
        resd = np.degrees(np.angle(np.exp(2j * (dph + np.deg2rad(c0 + c1 * dk))))) / 2.0
        if ct:
            resd = resd[use]                                                 # the agreement of the reference peaks (the CH2 lines of a constant-time HSQC are often distorted)
        elif few:
            resd = resd[[jm]]                                                # phased on the strongest peak only
        nd = int(np.sum(np.abs(resd) > K.SYNC_DEG))
        info["p1_rule"] = p1i
        e0, e1, resi, ni = K.robust(iph, iw, ik, gi)
        if ct:                                                               # the truncated 13C lines of a constant-time dimension cannot be phased: the Bruker case stays
            ind_frozen = True
        if ind_frozen:
            e0 = e1 = 0.0
            resi = np.zeros(1)
        ph = [ph[0] + c0, ph[1] + c1, ph[2] + e0, ph[3] + e1]
        out["rounds"].append(dict(phases=[round(float(x), 2) for x in ph], peaks=int(len(pk)), corrections=[round(float(x), 2) for x in (c0, c1, e0, e1)],
                                  median_residual=[round(float(np.median(np.abs(resd))), 1), round(float(np.median(np.abs(resi))), 1)], left_out=[nd, ni], **info))
        out["rounds"][-1]["change_at_peaks"] = [round(K.peak_change(c0, c1, dk), 2), round(K.peak_change(e0, e1, ik), 2)]
        if max(out["rounds"][-1]["change_at_peaks"]) < K.tolerance(rnd):
            converged = True
            break
    last = out["rounds"][-1]
    out["converged"] = converged
    if few_ok and out["rounds"][-1].get("peaks", 99) <= FEW_MAX:
        out["few_peaks"] = out["rounds"][-1]["peaks"]
        warnings.append("only %d usable peak(s) found: the 1H phase is set on the strongest one (p1 0), the indirect phase is the Bruker case - check it" % out["few_peaks"])
    if not converged:                                                        # processed anyway, with the warning
        warnings.append("autoProcess could not optimise the phases: after %d rounds the last correction still moves the peaks by %s deg (more than %g); "
                        "the best phases found are used - check the phases by hand" % (K.MAX_ROUNDS, last["change_at_peaks"], K.TOL_LOOSE))
    give_up = K.GIVE_UP_RESID_CT if ct else K.GIVE_UP_RESID                 # constant time: only the CA / methyl references count, their sign is checked after
    if last["median_residual"][0] > give_up:                                # the 1H phase cannot be read: give up
        out["reason"] = "the peaks do not agree on one 1H phase (median residual %s deg > %g): phase it by hand" % (last["median_residual"][0], give_up)
        return out
    if ct and last["median_residual"][0] > K.GIVE_UP_RESID:
        warnings.append("constant-time 13C-HSQC: the CA / methyl references agree on the 1H phase within %.1f deg (median): check the phase" % last["median_residual"][0])
    if last["median_residual"][1] > K.GIVE_UP_RESID:                        # the indirect phase cannot be read (e.g. the truncated 13C lines of a constant-time HSQC):
        ph[2], ph[3] = case_ph                                               # the Bruker case of round 1 (0 / 0 or -90 / 180), with a warning
        warnings.append("the indirect phase could not be refined (median residual %.1f deg > %g): the theoretical value %g / %g (from the sampling: 0 / 0, or -90 / 180 with a half-dwell first point) is used - check it by hand" % (
            last["median_residual"][1], K.GIVE_UP_RESID, case_ph[0], case_ph[1]))
        out["indirect_kept"] = True
    elif not ind_frozen and (abs(K.wrap(ph[2] - case_ph[0])) > 0.05 or abs(ph[3] - case_ph[1]) > 0.05):
        # the indirect gate (ICV68 13C-HSQC job 10: the peaks read 4 / -12.5, the person 0 / 0; ridges along 13C at the methyls): the refined indirect phase
        # is kept only when the L1 score of the spectrum (core.l1_best: the sum of |real| over the signal, sign-free) prefers it to the Bruker case by more than
        # core.PLATEAU_GAIN; else the case (0 / 0 or -90 / 180) is used
        R0, axx0, axy0 = run(ph)
        Ri, _, _ = run(ph[:2] + [ph[2] + 90.0, ph[3]])
        A_, X_ = R0.T, Ri.T                                                  # (indirect, direct): the water on the last axis
        keep = np.abs(axx0.ppm_scale() - water) > 0.3
        idx = K.l1_points(A_, X_, keep, axis=0)
        if len(idx) >= 50:
            kf = np.array([_kfrac(axy0, t) for t in range(A_.shape[0])])
            a_, b_, kv = A_[tuple(idx.T)], X_[tuple(idx.T)], kf[idx[:, 0]]
            now = float(K.l1_score(a_, b_, kv, [0.0], 0.0)[0])
            cas = float(K.l1_score(a_, b_, kv, [case_ph[0] - ph[2]], case_ph[1] - ph[3])[0])
            out["indirect_gate"] = dict(refined=[round(ph[2], 1), round(ph[3], 1)], case=list(case_ph), l1_refined=round(now, 4), l1_case=round(cas, 4))
            if now > cas * (1.0 - K.PLATEAU_GAIN):
                ph[2], ph[3] = case_ph
                out["indirect_gate"]["used"] = "case"
            else:
                out["indirect_gate"]["used"] = "refined"
    Rf, _, _ = run(ph)
    if ct:                                                                   # constant time: the CA and the methyls positive, the CH2 then of the opposite sign
        hxp, hyp = axx.ppm_scale()[pk[:, 0]], axy.ppm_scale()[pk[:, 1]]
        ref = _ct_refs(hxp, hyp, water)
        vr = Rf[pk[:, 0], pk[:, 1]]
        if (vr[ref].sum() if ref.sum() >= 3 else vr.sum()) < 0:
            ph[0] += 180.0
            Rf = -Rf
            vr = -vr
        gly = (hyp >= 42.0) & (hyp <= 47.0) & (hxp >= 3.3) & (hxp <= 4.3) & (np.abs(hxp - water) > 0.3)     # Gly CA: no aliphatic neighbour -> the other sign
        out["ct_check"] = dict(ref_peaks=int(ref.sum()), ref_positive=int((vr[ref] > 0).sum()), gly_peaks=int(gly.sum()), gly_negative=int((vr[gly] < 0).sum()))
        if gly.sum() >= 3 and (vr[gly] < 0).mean() < 0.5:
            warnings.append("constant-time 13C-HSQC: with the CA and the methyls positive only %d of %d Gly CA peaks are negative: check the phase (or the constant-time "
                            "period gives every carbon one sign)" % (int((vr[gly] < 0).sum()), int(gly.sum())))
    elif Rf[pk[:, 0], pk[:, 1]].sum() < 0:                                   # 2D: the major peaks positive
        ph[0] += 180.0
        Rf = -Rf
    hx_f = axx.ppm_scale()
    share = K.minority_share(K.major_values(Rf.T, exclude=np.abs(hx_f - water) <= 0.3).ravel()) if Rf.ndim == 2 else 0.0
    out["minority_share"] = round(share, 3)
    one_sign = bool(re.match(r"^(b_)?hbcbcgcd", pp_))                         # (HB)CB(CGCD)HD / (HB)CB(CGCDCE)HE: every peak of one sign: no question
    if share >= K.ASK_SHARE and not ct and not one_sign:                    # a constant-time HSQC has both signs by design: its sign is set by the CA / methyls, no question                                                 # positive and negative peaks: no rule for a 2D -> the person's remembered choice, else ask
        from ..settings import sign_choice
        pp = str(spec.meta.get("pulprog", ""))
        ch = sign_choice(pp)
        out["sign_choice"] = ch
        if ch == "B":
            ph[0] += 180.0
        elif ch is None:
            out["choose"] = True
            out["preview"] = dict(labels=[str(axx.label), str(axy.label)], maps=[K.preview_map(Rf, axx.ppm_scale(), axy.ppm_scale())])     # for the A / B choice in autoPilot
    out.update(ok=True, phases=dict(p0=round(K.wrap(ph[0]), 1), p1=round(ph[1], 1), p0_2=round(K.wrap(ph[2]), 1), p1_2=round(ph[3], 1)), indirect_kept=bool(ind_frozen or out.get("indirect_kept")))
    return out


def _kfrac(ax, pos: float) -> float:
    """fraction of the full width (index 0 = the highest ppm), as the phase correction counts it (the region taken out after the phase)"""
    pp = ax.ppm_scale()
    hpos = float(np.interp(pos, np.arange(len(pp)), pp))
    sw = ax.sw_hz / ax.obs_mhz
    return (ax.car_ppm + sw / 2.0 - hpos) / sw


def _ct_refs(h: np.ndarray, c: np.ndarray, water: float) -> np.ndarray:
    """the reference peaks of a constant-time 13C-HSQC: CA and CH3 (very upfield, isolated peaks) are made positive, then the negatives are tuned, they must be opposite signed: methyls (13C <= 25, 1H <= 1.6 ppm) and CA (13C 50 - 68, 1H 3.6 - 5.2 ppm, off the water); both have an even
    number of carbon neighbours under the constant-time period, the CH2 the other sign"""
    me = (c <= 25.0) & (h <= 1.6) & (h >= -0.5)
    ca = (c >= 50.0) & (c <= 68.0) & (h >= 3.6) & (h <= 5.2) & (np.abs(h - water) > 0.3)
    return me | ca


ISO_PPM, ISO_PTS, ISO_FRAC = 0.15, 3, 0.30         # isolation: no other maximum above ISO_FRAC of the height within +-ISO_PPM 1H / +-ISO_PTS indirect points


NBIN_2D, PER_BIN_2D = 20, 3
AROMATIC_H = (9.0, 5.5)            # ppm: the 1H region of the aromatic ring 2D
C13_H_MAX = 3.2                   # ppm: the 1H of a 13C-HSQC used for its 1H phase


def _pick(M: np.ndarray, noise: float, hx: np.ndarray, water: float) -> np.ndarray:
    """the major isolated peaks over the whole 1H range: 2D maxima above 20 x noise and 5 % of the 20th strongest, not on the water, no maximum above 30 % within
    +-0.15 ppm 1H / +-3 indirect points; the two strongest of each of 10 1H bins"""
    c = M[1:-1, 1:-1]
    loc = (c >= M[:-2, 1:-1]) & (c >= M[2:, 1:-1]) & (c >= M[1:-1, :-2]) & (c >= M[1:-1, 2:])
    idx = np.argwhere(loc) + 1
    if not len(idx):
        return idx
    v0 = M[idx[:, 0], idx[:, 1]]
    vtop = np.sort(v0)[-20] if len(v0) >= 20 else v0.max()
    dH = max(2, int(round(ISO_PPM / abs(hx[1] - hx[0]))))
    idx0 = idx
    for snr in K.PICK_SNR:                                                   # a weak spectrum: lower the threshold
        keep = (v0 > max(snr * noise, 0.05 * vtop)) & (np.abs(hx[idx0[:, 0]] - water) > 0.3)
        idx, v = idx0[keep], v0[keep]
        o = np.argsort(-v)[:3000]
        idx, v = idx[o], v[o]
        iso = [t for t in range(len(idx)) if not ((np.abs(idx[:, 0] - idx[t, 0]) <= dH) & (np.abs(idx[:, 1] - idx[t, 1]) <= ISO_PTS) & (np.arange(len(idx)) != t) & (v > ISO_FRAC * v[t])).any()]
        if len(iso) >= K.ENOUGH_ISOLATED:
            break
    if not len(idx):
        return idx
    if len(iso) < 3:
        return idx[:max(len(iso), 0)] if len(iso) else idx[:0]
    hval = hx[idx[:, 0]]
    edges = np.linspace(np.quantile(hval, 0.01), np.quantile(hval, 0.99) + 1e-9, NBIN_2D + 1)      # many peaks over the whole region ("search a wide range")
    sel = []
    for b in range(NBIN_2D):
        sel += [t for t in iso if edges[b] <= hval[t] < edges[b + 1]][:PER_BIN_2D]
    for t in iso:
        if len(sel) >= K.MIN_PEAKS:
            break
        if t not in sel:
            sel.append(t)
    return idx[np.array(sel)]
