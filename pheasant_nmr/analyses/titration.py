"""CSP and Kd (peaks traced through a titration): the CSP, the Kd of every peak and the Kd of the global fit, to the analysis table."""
from __future__ import annotations

from . import register


def suggest(req: dict):
    return {"csp": ("CSP", "the largest chemical shift perturbation of the peak (ppm)"), "kd": ("Kd", "the Kd of the fit of this peak alone (uM)"),
            "kd_global": ("Kd global", "one Kd for all peaks together (uM): the same value on every peak")}.get(req.get("output"), ("CSP", ""))


register(dict(
    id="titration", title="CSP / Kd", group="2d",
    needs=dict(spectra=">=3 with a ligand concentration each", peaks="traced"),
    outputs=[dict(key="csp", label="CSP max (ppm)", unit="ppm"), dict(key="kd", err="kd_err", label="Kd per peak (uM)", unit="uM"),
             dict(key="kd_global", err="kd_global_err", label="Kd global fit (uM)", unit="uM")],
    suggest=suggest,
))
