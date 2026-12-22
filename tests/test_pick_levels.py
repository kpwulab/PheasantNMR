"""Picking levels strict / standard / weak: the FDR targets by kind and the 13C-HSQC roots by level."""
import numpy as np

from pheasant_nmr import autopick as AK
from pheasant_nmr.autoassign import tocsy_pick as TP
from test_tocsy_pick import _cube


def test_fdr_targets_by_level():
    assert AK.fdr_for("HNCA") == AK.fdr_for("HNCA", "standard") == AK.FDR_FEW            # standard = the old defaults
    assert AK.fdr_for("NOESY13C") == AK.FDR_MANY and AK.fdr_for("CcoNH") == AK.FDR_FEW
    assert AK.fdr_for("HNCA", "weak") == AK.FDR_FEW                                      # the backbone spectra are not loosened
    assert AK.fdr_for("CcoNH", "weak") == 0.05 and AK.fdr_for("NOESY", "weak") == 0.20 and AK.fdr_for("TOCSY", "weak") == 0.20
    for k in ("HNCA", "CcoNH", "HCCHTOCSY", "NOESY"):
        assert AK.fdr_for(k, "strict") <= AK.fdr_for(k, "standard") <= AK.fdr_for(k, "weak")


def test_roots_13c_levels_are_ordered():
    from pheasant_nmr.core import Axis, Spectrum
    S, hsqc = _cube(0.0, 0.0)
    bC = Axis(label="13C", n=512, hi_ppm=80.0, dppm=0.15, domain="freq", obs_mhz=213.0)
    bH = Axis(label="1H", n=800, hi_ppm=6.0, dppm=0.0075, domain="freq", obs_mhz=850.0)
    E = np.random.default_rng(2).normal(0, 1.0, (512, 800))
    for c, h in list(hsqc) + [(70.0, 2.5)]:
        i, j = int(round((80.0 - c) / 0.15)), int(round((6.0 - h) / 0.0075))
        E[i - 3:i + 4, j - 3:j + 4] += 500.0 * np.exp(-((np.arange(-3, 4)[:, None] / 1.5) ** 2) - (np.arange(-3, 4)[None, :] / 1.5) ** 2)
    sp = Spectrum(data=E, axes=[bC, bH])
    n = {lv: len(TP.roots_13c(sp, None, S, level=lv)[0]) for lv in ("strict", "standard", "weak")}
    assert n["strict"] <= n["standard"] <= n["weak"]
    roots = TP.roots_13c(sp, None, S, level="weak")[0]
    assert not ((np.abs(roots[:, 0] - 70.0) <= 0.3) & (np.abs(roots[:, 1] - 2.5) <= 0.02)).any()     # still no root without TOCSY evidence
