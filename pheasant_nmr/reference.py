"""ppm referencing from the water signal and the temperature, with indirect 15N / 13C.

The nominal axes come straight from the Bruker carrier offsets. Here the 1H zero is placed so the
water peak sits at its temperature-dependent shift (relative to DSS), and 15N / 13C zeros follow from it
through the IUPAC frequency ratios (Xi, DSS scale; values from the BMRB "indirect referencing" table).
The water is taken at the carrier (the centre of the spectrum) unless the user gives where it is seen; no peak is searched for. Other references
(another solvent, an internal standard) are entered by the user as "seen at" / "should be".
"""
from __future__ import annotations

import numpy as np

# IUPAC unified scale, nucleus frequency / 1H(DSS) frequency (BMRB; Markley et al. 1998)
XI = {"15N": 0.101329118, "13C": 0.251449530}
# water 1H shift vs DSS, empirical linear fit: delta = A - T/B (T in K): 4.76 ppm at 298 K.
# Not from a primary source: two independent published linear fits (slope about -1/97 ppm per K) agree
# with it, so treat it as a default and give the observed water shift directly when it is known.
WATER_A, WATER_B = 7.83, 96.9


def water_ppm(temp_k: float) -> float:
    return WATER_A - float(temp_k) / WATER_B


def settings(spec, ref):
    """Resolve the referencing inputs: temperature (K), where the water sits on the nominal axis, where it
    should sit, and the resulting reference-zero frequency of 1H (MHz). None if the data are not 1H-detected."""
    ax = spec.axes[-1]
    if ax.label != "1H":
        return None
    temp = ref.get("temp") or spec.meta.get("te") or 298.0
    w_obs = ref.get("water_obs")
    w_obs = ax.car_ppm if w_obs is None else float(w_obs)
    w_ref = ref.get("water_ref")
    w_ref = water_ppm(temp) if w_ref is None else float(w_ref)
    nu_water = ax.obs_mhz * (1.0 + (w_obs - ax.car_ppm) * 1e-6)       # MHz, from the nominal axis
    nu0 = nu_water / (1.0 + w_ref * 1e-6)                             # MHz of 1H at 0 ppm (DSS)
    return dict(temp=float(temp), water_obs=w_obs, water_ref=w_ref, nu0=nu0)


def new_carriers(spec, ref):
    """[(label, old carrier ppm, new carrier ppm)] for each axis of ``spec``."""
    s = settings(spec, ref)
    if s is None:
        return []
    out = []
    direct = spec.axes[-1]
    d_new = (direct.obs_mhz - s["nu0"]) * 1e6 / direct.obs_mhz                # the carrier of the direct 1H axis, referenced
    for k, a in enumerate(spec.axes):
        if a.label == "1H" and a is not direct:
            # another 1H axis (the 1H of an HCCH or an HBHA(CO)NH): the zero of 1H moves by the same ppm for every 1H axis. Its own SFO1 in the acquisition file is that of the direct dimension
            # (not the frequency at its own carrier), so it cannot be used to find the zero: the carrier moves by what the direct axis moves.
            out.append((a.label, a.car_ppm, a.car_ppm + (d_new - direct.car_ppm)))
            continue
        if a.label == "1H":
            nu0 = s["nu0"]
        elif a.label in XI:
            nu0 = XI[a.label] * s["nu0"]
        else:
            out.append((a.label, a.car_ppm, a.car_ppm))
            continue
        out.append((a.label, a.car_ppm, (a.obs_mhz - nu0) * 1e6 / a.obs_mhz))
    return out


def apply_ref(spec, params):
    """Copy of ``spec`` with the carrier ppm of every axis re-referenced (unchanged when referencing is off)."""
    from .pipeline import merged
    ref = merged(params)["ref"]
    if not ref["on"]:
        return spec
    new = new_carriers(spec, ref)
    if not new:
        return spec
    out = spec.copy()
    for a, (_, _, car) in zip(out.axes, new):
        a.car_ppm = car
    return out


def apply_ref_dict(spec, ref):
    """Copy of ``spec`` with the carrier ppm of every axis re-referenced by the settings ``ref`` (dict on / temp / water_obs / water_ref); unchanged when it is off or the data are not 1H-detected.
    For a 3D: the same rule as the 2D, 15N and 13C follow the 1H zero."""
    if not ref or not ref.get("on"):
        return spec
    new = new_carriers(spec, ref)
    if not new:
        return spec
    from .core import Spectrum
    axes = [a.copy() for a in spec.axes]                  # the axes only: the data (a raw 3D is large) are shared, not copied
    for a, (_, _, car) in zip(axes, new):
        a.car_ppm = car
    return Spectrum(spec.data, axes, dict(spec.meta))
