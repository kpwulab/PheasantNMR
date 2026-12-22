"""hsqccheck: a processed 3D cube against the 2D HSQC of its project. Synthetic: a 15N-HSQC peak table in a project folder and an H-N-H cube
with the same peaks, as is and mirrored in 15N; and the REV-auto correction of the page helper."""
import os, tempfile
import numpy as np
from pheasant_nmr import peaktable, hsqccheck
from pheasant_nmr.core import Axis, Spectrum


def _cube(peaks, mirrored=False):
    ah = Axis(label="1H", n=64, hi_ppm=10.0, dppm=10.0 / 63, domain="freq", obs_mhz=850.0)
    an = Axis(label="15N", n=64, hi_ppm=131.0, dppm=30.0 / 63, domain="freq", obs_mhz=86.0)
    ad = Axis(label="1H", n=128, hi_ppm=10.0, dppm=4.0 / 127, domain="freq", obs_mhz=850.0)
    c = np.zeros((64, 64, 128), np.float32)
    lo = 131.0 - 30.0
    for h, n in peaks:
        n_ = (131.0 + lo - n) if mirrored else n
        i, j = int(round((131.0 - n_) / an.dppm)), int(round((10.0 - h) / ad.dppm))
        c[20, i, j] = 100.0; c[21, i, j] = 60.0
    c += np.random.default_rng(1).normal(0, 0.5, c.shape).astype(np.float32)
    return Spectrum(c, [ah, an, ad], {})


def test_hsqc_check_and_rev_auto():
    rng = np.random.default_rng(3)
    peaks = [(float(rng.uniform(6.6, 9.6)), float(rng.uniform(104, 128))) for _ in range(40)]
    with tempfile.TemporaryDirectory() as proj:
        os.makedirs(os.path.join(proj, "11")); os.makedirs(os.path.join(proj, "36"))
        open(os.path.join(proj, "11", "acqus"), "w").write("##$PULPROG= <hsqcetfpf3gpsi>\n")
        t = peaktable.new_table("11", [dict(axis="1H"), dict(axis="15N")])
        t["peaks"] = [peaktable.new_peak(k + 1, [h, n]) for k, (h, n) in enumerate(peaks)]
        peaktable.save(os.path.join(proj, "11"), t)
        ok = hsqccheck.check(_cube(peaks), proj, "36")
        mi = hsqccheck.check(_cube(peaks, mirrored=True), proj, "36")
        assert ok["level"] == "ok" and ok["reference"] == "11" and ok["matched_as_is"] >= 30, ok
        assert mi["level"] == "mirrored" and mi["matched_mirrored"] >= 30, mi
        back = hsqccheck.check(hsqccheck.flip_axis(_cube(peaks, mirrored=True), mi["axis"]), proj, "36")
        assert back["level"] == "ok", back
        from pheasant_nmr.phaser import _hsqc_check_3d
        fixed = _hsqc_check_3d(_cube(peaks, mirrored=True), os.path.join(proj, "36"), "auto")      # REV auto: reversed here
        assert fixed.meta["hsqc_check"]["fixed"] and hsqccheck.check(fixed, proj, "36")["level"] == "ok"
        kept = _hsqc_check_3d(_cube(peaks, mirrored=True), os.path.join(proj, "36"), True)         # REV chosen by hand: only a warning
        assert kept.meta["hsqc_check"]["level"] == "mirrored" and not kept.meta["hsqc_check"].get("fixed")
        none = hsqccheck.check(_cube(peaks), tempfile.gettempdir() + "/no-such-project-x", "36")
        assert none["level"] == "unknown"
