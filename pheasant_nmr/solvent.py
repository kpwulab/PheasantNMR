"""Solvent of an experiment: what the acquisition says (``SOLVENT`` in acqus) and what the spectrum shows.

The spectrum is checked for the residual solvent signal at its known shift (Gottlieb, Kotlyar, Nudelman,
J. Org. Chem. 1997, 62, 7512, Table 1: CDCl3 7.26, acetone-d6 2.05, DMSO-d6 2.50, CD3OD 3.31, D2O 4.79 ppm;
water 1.56 ppm in CDCl3 and 3.33 ppm in DMSO-d6, temperature and sample dependent). Water in H2O/D2O samples is
at 7.83 - T/96.9 ppm (see reference.py).

The declared solvent is the primary information: the spectrum only supports it (or contradicts it when the
evidence is strong), because a sample peak can sit where a residual signal is expected (a real CDCl3 sample of
tetrabutylammonium salt has peaks near 2.45 ppm, where DMSO-d5 would be) and highly deuterated solvents have
residual signals that are weak.
"""
from __future__ import annotations

import numpy as np

from . import funcs as f
from .core import Spectrum

# family -> residual signals (ppm, name, search half-width in ppm). A family counts as present only when all its signals are.
FAMILIES = {
    "CDCl3": [(7.26, "CHCl3", 0.15)],
    "DMSO": [(2.50, "DMSO-d5", 0.15)],
    "MeOD": [(3.31, "CHD2OD", 0.15), (4.87, "HOD", 0.12)],
    "acetone": [(2.05, "acetone-d5", 0.15)],
    "D2O": [(4.79, "HDO", 0.10)],
    "water": [(4.75, "H2O/HDO", 0.10)],       # H2O + D2O: the shift follows the temperature (centre replaced by the formula)
}
STRONG = 40.0        # signal-to-baseline ratio that counts as clear evidence against the declared solvent
PRESENT = 8.0        # ... and as a signal that is there
GUESS = 30.0         # a guess without a declared solvent needs a clearer signal


def family_of(declared: str) -> str | None:
    """Map the SOLVENT string of Bruker ("<DMSO>", "<H2O+D2O_salt>", ...) to a family above (None if unknown)."""
    s = (declared or "").lower().replace("-", "").replace("_", "")
    if "h2o" in s:
        return "water"
    if "d2o" in s:
        return "D2O"
    if "dmso" in s:
        return "DMSO"
    if "cdcl3" in s or "chloroform" in s:
        return "CDCl3"
    if "meod" in s or "methanol" in s or "cd3od" in s:
        return "MeOD"
    if "acet" in s:
        return "acetone"
    return None


def first_fid_spectrum(spec: Spectrum) -> Spectrum:
    """Magnitude-able spectrum of the first FID (the 1D itself, or the first increment of a 2D)."""
    ax = spec.axes[-1]
    fid = spec.data.reshape(-1, spec.data.shape[-1])[0]
    s = Spectrum(np.asarray(fid, complex).copy(), [ax.copy()], dict(spec.meta))
    return f.ft(f.zf(f.sp(s, off=0.5, end=1.0, pow=2.0)))


def _peak_near(mag, ppm, center, half):
    """Strongest point within ``half`` ppm of ``center`` (parabola-refined) and its height over the median level around it."""
    sel = np.where(abs(ppm - center) <= half)[0]
    if len(sel) < 3:
        return None
    k = sel[np.argmax(mag[sel])]
    if 0 < k < len(mag) - 1:
        y0, y1, y2 = mag[k - 1], mag[k], mag[k + 1]
        d = y0 - 2 * y1 + y2
        sub = 0.5 * (y0 - y2) / d if d else 0.0
    else:
        sub = 0.0
    base = float(np.median(mag[np.where(abs(ppm - center) <= 1.0)[0]])) or 1e-30
    return dict(ppm=float(ppm[k] + sub * (ppm[1] - ppm[0])), snr=float(mag[k] / base))


def detect(spec: Spectrum, declared: str = "", temp_k: float | None = None) -> dict:
    """Compare the declared solvent with the spectrum; with nothing declared, guess it.

    Returns dict(declared, family, detected, consistent, observed_ppm, expected_ppm, offset_ppm, tms, evidence, note):
    ``family`` the family of the declared solvent, ``detected`` the best-supported family (None if no residual signal is
    clear), ``consistent`` False only when the declared signal is missing and another solvent is strongly present.
    """
    s = first_fid_spectrum(spec)
    mag, ppm = np.abs(s.data), s.x.ppm_scale()
    fam = family_of(declared)
    found = {}
    for name, sigs in FAMILIES.items():
        rows = []
        for exp, sig, half in sigs:
            if name == "water" and temp_k:
                from .reference import water_ppm
                exp = water_ppm(temp_k)
            p = _peak_near(mag, ppm, exp, half)
            if p is None:
                break
            rows.append(dict(signal=sig, expected_ppm=exp, ppm=p["ppm"], snr=p["snr"]))
        else:
            found[name] = dict(family=name, score=min(r["snr"] for r in rows), signals=rows)
    # CD3OD shows CHD2OD at 3.31 ppm besides HOD at 4.87: when both are there it is methanol, not D2O / water
    if found.get("MeOD", {}).get("score", 0) >= GUESS:
        found.pop("D2O", None)
        found.pop("water", None)
    # water and D2O live in the same place and cannot be told apart from the spectrum: keep the declared one
    if fam == "D2O" or (fam != "water" and found.get("D2O", {}).get("score", 0) >= found.get("water", {}).get("score", 0)):
        found.pop("water", None)
    else:
        found.pop("D2O", None)
    ranked = sorted(found.values(), key=lambda e: -e["score"])
    detected = ranked[0]["family"] if ranked and ranked[0]["score"] >= (PRESENT if fam else GUESS) else None
    if fam is None and detected in ("water", "D2O"):
        detected = "water"                      # H2O or D2O: the same region, not distinguishable
    mine = found.get(fam)
    out = dict(declared=(declared or "").strip("<>"), family=fam, detected=detected,
               evidence=[dict(family=e["family"], score=e["score"], signals=e["signals"]) for e in ranked[:4]])
    out["observed_ppm"] = mine["signals"][0]["ppm"] if mine else None
    out["expected_ppm"] = mine["signals"][0]["expected_ppm"] if mine else None
    out["offset_ppm"] = out["observed_ppm"] - out["expected_ppm"] if mine else None
    t = _peak_near(mag, ppm, 0.0, 0.08)
    out["tms"] = bool(t and t["snr"] >= 100 and abs(t["ppm"]) < 0.08)      # a strong signal at 0 ppm: an organic solvent referenced to TMS
    out["consistent"] = True
    out["note"] = ""
    if fam is None:
        out["consistent"] = detected is not None
        out["note"] = (f"no solvent declared; the spectrum looks like {'H2O or D2O' if detected == 'water' else detected}" if detected
                       else "no solvent declared and no clear residual signal")
    elif not mine or mine["score"] < PRESENT:
        strong = [e for e in ranked if e["family"] != fam and e["score"] >= STRONG and e["score"] >= 3 * (mine["score"] if mine else 1)]
        if strong:
            out["consistent"] = False
            out["note"] = f"declared {fam}, but the residual signal of {strong[0]['family']} is clear ({strong[0]['signals'][0]['ppm']:.2f} ppm) and that of {fam} is not found"
        else:
            out["note"] = f"declared {fam}; its residual signal is weak or hidden, which is normal for a highly deuterated solvent. The declared solvent is kept."
    return out
