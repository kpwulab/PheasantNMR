"""IPAP-HSQC: the splitting J (Hz) of every peak, from the position of the peak in the up and in the down spectrum (two lists made by the user; nothing is searched).
The name proposed for the analysis table is J."""
from __future__ import annotations

from . import register


def suggest(req: dict):
    return ("J", "splitting in the indirect dimension, in Hz")


register(dict(
    id="ipap", title="IPAP J", group="2d",
    needs=dict(spectra=2, roles=("up", "down"), peaks="two lists"),
    outputs=[dict(key="J", err=None, label="J (Hz)", unit="Hz")],
    suggest=suggest,
))
