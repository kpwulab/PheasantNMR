"""Automatic peak picking with the contrast chosen by target-decoy.

The CLIP picking (picking.pick) keeps a local maximum above ``mult`` x noise (threshold 6 x noise) whose contrast (height over the median of its own lines) is at least ``contrast``.
Here the contrast is the lowest one whose false discovery rate (FDR), measured on the spectrum itself, is at most a target:

* root decoys (a 3D with an HSQC peak table in the project): every real peak of a 3D sits on an HSQC peak by (heavy atom, the 1H attached to it): an HN 3D on the 15N-HSQC by
  (15N, detected 1H), a 13C 3D on the 13C-HSQC by (13C, detected 1H); the HCCH-TOCSY instead uses the indirect (starting) 1H. The HSQC is calibrated onto the 3D first.
  Maxima on no HSQC peak are the decoys: FDR(c) = n_off(c) x (area on / area off) / n_on(c); the diagonal is left out of the statistics. Target 1 % for triple-resonance spectra,
  10 % for TOCSY / NOESY. Each kept peak gets p = 1 - the local FDR of its contrast.
* sign decoys (a 2D, or a 3D without an HSQC table): where all real peaks have one sign, maxima of the other sign are noise: FDR(c) = n_other(c) / n_major(c).
  Not used when the strong peaks have both signs (HNCACB, constant-time HSQC, HN(CA)NNH).
* otherwise the flat part of the peak count against the contrast, else contrast 10.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

MULT = 6.0
FDR_FEW, FDR_MID, FDR_MANY = 0.01, 0.05, 0.10
MANY = ("TOCSY", "NOESY", "NOESY13C", "HCCHTOCSY", "CCHTOCSY", "HCCHCOSY")      # many weak peaks per strip: relay / NOE
HN_RELAY = ("CcoNH", "HcoNH", "TOCSY")                              # HN-detected relay spectra; their weak distal side-chain peaks: autoPilot's side-chain retry tries 5 / 10 %
# The defaults stay; the other targets (5 / 10 %) are tried only when the side chains are below the gate: a looser target helps a spectrum with weak relay peaks but costs the others.


# the target FDR of the root decoys by picking level and kind of spectrum.
# standard = the defaults above (unchanged); weak: the HN relay spectra at 5 %, TOCSY / NOESY at 20 % (the structure page's "weak signals included"), the 13C-HSQC by
# the evidence of the spectra that exist (tocsy_pick.roots_13c); the triple-resonance backbone spectra stay at 1 % in every level but strict.
PICK_LEVELS = {"strict": dict(few=0.005, relay=0.005, many=0.05, label="strict peaks"),
               "standard": dict(few=FDR_FEW, relay=FDR_FEW, many=FDR_MANY, label="standard signals"),
               "weak": dict(few=FDR_FEW, relay=FDR_MID, many=0.20, label="weak signals")}
RELAY = ("CcoNH", "HcoNH", "HBHAcoNH", "HBHANH")                                 # HN-detected relay spectra with few peaks per strip (15N-TOCSY is in MANY)


def fdr_for(kind: Optional[str], level: str = "standard") -> float:
    """the target FDR of the root decoys for a kind of spectrum at a picking level (strict / standard / weak)"""
    L = PICK_LEVELS[level or "standard"]
    return L["many"] if kind in MANY else L["relay"] if kind in RELAY else L["few"]
C13_KINDS = ("HSQC13C", "HCCHTOCSY", "CCHTOCSY", "NOESY13C", "HCCHCOSY")
TOL_H = 0.03
GRID = np.exp(np.linspace(np.log(3.0), np.log(3000.0), 120))
MAX_CAND = 200000


def candidates(data, axes, sign: int = 0, max_peaks: int = MAX_CAND) -> dict:
    """every maximum >= MULT x noise with its position (ppm, the order of ``axes``), height, signal-to-noise and contrast"""
    from . import picking
    res = picking.pick(data, axes, mult=MULT, contrast=0.0, sign=sign, drop=0.8, max_peaks=max_peaks)
    pk = res["peaks"]
    nd = np.asarray(data).ndim
    return dict(pos=np.array([q["pos"] for q in pk], float).reshape(-1, nd), height=np.array([q["height"] for q in pk], float),
                snr=np.array([q["snr"] for q in pk], float), con=np.array([q["contrast"] for q in pk], float), noise=res["noise"], peaks=pk)


def flat_contrast(snr: np.ndarray, con: np.ndarray, mult: float = MULT) -> Optional[float]:
    """the page's Suggest: the lowest contrast before the count of peaks starts to climb (None: no flat part)"""
    idx = snr >= mult
    n = lambda c: int(np.sum(idx & (con >= c)))
    found, c = None, 3000.0
    while c >= 3:
        n2 = n(c * 2)
        if n2 >= 10:
            slope = np.log(n2 / max(n(c), 1)) / np.log(2)
            if slope > -0.5:
                found = c
            elif found:
                break
        c /= 2 ** 0.5
    return float(found) if found else None


def sign_decoy(height: np.ndarray, con: np.ndarray, target: float = FDR_FEW, top: int = 60, one_sign: float = 0.9) -> Optional[dict]:
    """contrast by sign decoys; None when the strongest ``top`` maxima are not >= ``one_sign`` of one sign"""
    if len(height) < 20:
        return None
    o = np.argsort(-np.abs(height))[:top]
    share = float(np.mean(height[o] > 0))
    if max(share, 1 - share) < one_sign:
        return None
    major = height > 0 if share >= 0.5 else height < 0
    for c in GRID:
        k = con >= c
        nm = int((major & k).sum())
        if nm and (~major & k).sum() / nm <= target:
            return dict(method="sign decoys", contrast=float(c), fdr=target, n=nm, sign=1 if share >= 0.5 else -1)
    return None


def root_axes(kind: str) -> tuple:
    """(heavy-atom axis, attached-1H axis) of a 3D cube (axes in file order: F1, F2, F3 = detected 1H)"""
    return (1, 0) if kind in ("HCCHTOCSY", "HCCHCOSY") else (1, 2)


def diagonal(kind: str, axes, pos: np.ndarray) -> np.ndarray:
    if kind == "CCHTOCSY":
        return np.abs(pos[:, 0] - pos[:, 1]) <= max(axes[0].dppm, axes[1].dppm)
    if axes[0].label == "1H" and axes[2].label == "1H":
        return np.abs(pos[:, 0] - pos[:, 2]) <= 2.0 * max(axes[0].dppm, axes[2].dppm)
    return np.zeros(len(pos), bool)


def root_decoy(cand: dict, roots: np.ndarray, kind: str, axes, target: Optional[float] = None) -> Optional[dict]:
    """contrast by HSQC-root decoys for a 3D (see the module text). ``roots``: (heavy, 1H) of the HSQC table. Returns dict(method, contrast, strict, fdr, keep (mask),
    p (per candidate), on (mask), offset, n, n_on) or None (too few roots / maxima)"""
    from .autoassign.sidechain13c import align_offset
    P, con = cand["pos"], cand["con"]
    if len(P) < 20 or roots is None or len(roots) < 5:
        return None
    target = target if target is not None else fdr_for(kind)
    ih, iH = root_axes(kind)
    X = np.c_[P[:, ih], P[:, iH]]
    tol = (max(0.3, 0.6 * axes[ih].dppm), TOL_H)
    dg = diagonal(kind, axes, P)
    strong = X[(con >= np.quantile(con, 0.95)) & ~dg]
    dc, dh, nm, _ = align_offset(np.asarray(roots, float), strong, tol=tol, span=(3.0 if kind in C13_KINDS else 1.5, 0.1), step=(0.05, 0.005))
    rs = np.asarray(roots, float) + [dc, dh]
    on = np.zeros(len(X), bool)
    for a, b in rs:
        on |= (np.abs(X[:, 0] - a) <= tol[0]) & (np.abs(X[:, 1] - b) <= tol[1])
    lo0, hi0, lo1, hi1 = rs[:, 0].min() - 1, rs[:, 0].max() + 1, rs[:, 1].min() - 0.1, rs[:, 1].max() + 0.1
    g0, g1 = np.meshgrid(np.linspace(lo0, hi0, 500), np.linspace(lo1, hi1, 500), indexing="ij")
    gon = np.zeros(g0.shape, bool)
    for a, b in rs:
        gon |= (np.abs(g0 - a) <= tol[0]) & (np.abs(g1 - b) <= tol[1])
    ratio = gon.mean() / max(1e-9, 1 - gon.mean())
    box = (X[:, 0] >= lo0) & (X[:, 0] <= hi0) & (X[:, 1] >= lo1) & (X[:, 1] <= hi1) & ~dg
    on_s = on & ~dg

    def fdr(c):
        k = con >= c
        return (box & ~on_s & k).sum() * ratio / max(1, (on_s & k).sum())
    c_ok = next((c for c in GRID if fdr(c) <= target), None)
    c_strict = next((c for c in GRID if fdr(c) <= min(FDR_FEW, target)), None)        # a peak on no HSQC peak: at 1 % (or the target when it is stricter)
    if c_ok is None:
        return None
    c_strict = c_strict or GRID[-1]
    edges = np.r_[GRID, np.inf]
    lf = np.ones(len(GRID))
    for b in range(len(GRID)):
        k = (con >= edges[b]) & (con < edges[b + 1])
        lf[b] = min(1.0, (box & ~on_s & k).sum() * ratio / max(1, (on_s & k).sum()))
    lf = np.minimum.accumulate(lf[::-1])[::-1]                              # the local FDR falls with the contrast
    p = 1.0 - lf[np.clip(np.searchsorted(GRID, con) - 1, 0, len(GRID) - 1)]
    keep = ((con >= c_ok) & (on | dg)) | (con >= max(c_ok, c_strict))
    return dict(method="HSQC-root decoys", contrast=float(c_ok), strict=float(c_strict), fdr=target, keep=keep, p=p, on=on, offset=(float(dc), float(dh)),
                n=int(keep.sum()), n_on=int((keep & on).sum()), roots=len(rs))


def choose(cand: dict, kind: Optional[str] = None, axes=None, roots: Optional[np.ndarray] = None, target: Optional[float] = None) -> dict:
    """the settings for a spectrum: dict(method, contrast, fdr, ...) and, for root decoys, the keep mask and p; always a contrast. ``target``: the FDR of the root decoys
    (None = FDR_FEW / FDR_MANY by kind; the structure page's "weak signals included" uses 0.20)"""
    if roots is not None and axes is not None and len(axes) == 3 and kind:
        r = root_decoy(cand, roots, kind, axes, target)
        if r:
            return r
    s = sign_decoy(cand["height"], cand["con"], target if target is not None else fdr_for(kind))
    if s:
        return s
    f = flat_contrast(cand["snr"], cand["con"])
    if f:
        return dict(method="flat part of the count against the contrast", contrast=f, fdr=None)
    return dict(method="default (no decoys, no flat part)", contrast=10.0, fdr=None)


def pick3d(cube, kind: Optional[str], roots: Optional[np.ndarray], target: Optional[float] = None) -> tuple:
    """(peaks [(pos (file order), height, p)], info) of a 3D cube"""
    cand = candidates(cube.data, cube.axes)
    ch = choose(cand, kind, cube.axes, roots, target)
    if "keep" in ch:
        idx = np.flatnonzero(ch["keep"])
        peaks = [(cand["pos"][i], cand["height"][i], float(ch["p"][i])) for i in idx]
    else:
        ok = cand["con"] >= ch["contrast"]
        if ch.get("sign"):                                               # sign decoys: the maxima of the other sign were the decoys (noise, artefacts), not peaks
            ok &= np.sign(cand["height"]) == ch["sign"]
        idx = np.flatnonzero(ok)
        peaks = [(cand["pos"][i], cand["height"][i], None) for i in idx]
    info = {k: v for k, v in ch.items() if k not in ("keep", "p", "on")}
    info["candidates"] = len(cand["con"])
    return peaks, info


def hsqc_roots_of(project: str, kind: str) -> Optional[np.ndarray]:
    """the project's 15N-HSQC (an HN 3D) or 13C-HSQC (a 13C 3D) peak table as (heavy, 1H), or None"""
    from . import strippick
    try:
        job = strippick.find_hsqc(project, "13C" if kind in C13_KINDS else "15N")
        if not job:
            return None
        r, _ = strippick._hsqc_table(project, job)
        return r if len(r) >= 5 else None
    except Exception:
        return None


def main(argv=None) -> int:
    """python -m pheasant_nmr.autopick CUBE.ucsf KIND ROOTS.npy OUT.json [FDR]: one 3D picked in its own process (autoPilot picks several at a time this way; a thread of the
    server would share the Python lock); OUT.json = dict(pos (table order), height, p, axes [(label, sf)], info)"""
    import json
    import os
    import sys
    from .ucsf import read_ucsf
    a = list(sys.argv[1:] if argv is None else argv)
    path, kind, rf, out = a[0], a[1], a[2], a[3]
    roots = np.load(rf) if rf and rf != "-" and os.path.isfile(rf) else None
    cube = read_ucsf(path)
    peaks, info = pick3d(cube, kind if kind != "-" else None, roots, float(a[4]) if len(a) > 4 else None)
    doc = dict(pos=[list(map(float, pos[::-1])) for pos, h, p in peaks], height=[float(h) for pos, h, p in peaks],
               p=[1.0 if p is None else float(p) for pos, h, p in peaks], axes=[(ax.label, round(float(getattr(ax, "obs_mhz", 0) or 0), 4)) for ax in cube.axes],
               info={k: (list(v) if isinstance(v, tuple) else v) for k, v in info.items()})
    with open(out + ".tmp", "w") as fh:
        json.dump(doc, fh)
    os.replace(out + ".tmp", out)
    return 0


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(main())
