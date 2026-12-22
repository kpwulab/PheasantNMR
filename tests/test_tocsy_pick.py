"""13C TOCSY read at the 13C-HSQC peaks (autoassign/tocsy_pick.py): calibration first from the spectrum's own diagonal (the referencing difference found), strip peaks with a
probability; a synthetic HCCH-TOCSY cube."""
import numpy as np
from pheasant_nmr.core import Axis, Spectrum
from pheasant_nmr.autoassign import tocsy_pick as TP


def _cube(shift_c=2.70, shift_h=0.035):
    rng = np.random.default_rng(1)
    A0 = Axis(label="1H", n=200, hi_ppm=6.0, dppm=0.03, domain="freq", obs_mhz=850.0)
    A1 = Axis(label="13C", n=128, hi_ppm=80.0, dppm=0.6, domain="freq", obs_mhz=213.0)
    A2 = Axis(label="1H", n=400, hi_ppm=6.0, dppm=0.015, domain="freq", obs_mhz=850.0)
    D = rng.normal(0, 1.0, (200, 128, 400)).astype(np.float32)
    systems = [[(56.0, 4.30), (33.0, 1.80), (25.0, 1.40)], [(55.0, 4.10), (42.0, 1.65), (26.5, 1.55)], [(60.0, 4.00), (38.0, 1.90), (17.0, 0.90)]]
    hsqc = []
    def put(h0, c, h, amp):
        i0, i1, i2 = [int(round((a.hi_ppm - x) / a.dppm)) for a, x in ((A0, h0), (A1, c), (A2, h))]
        f1 = (A1.hi_ppm - c) / A1.dppm - i1                            # the sub-point place of the carbon: a line width over the planes
        for d0 in range(-2, 3):
            for d1 in range(-2, 3):
                for d2 in range(-3, 4):
                    D[i0 + d0, i1 + d1, i2 + d2] += amp * np.exp(-(d0 ** 2) / 1.5 - ((d1 - f1) ** 2) / 0.8 - (d2 ** 2) / 3.0)
    for sysm in systems:
        for c, h in sysm:
            hsqc.append((c, h))
            for c2, h2 in sysm:                                   # the strip of (c, h): every proton of the spin system (the diagonal strongest)
                put(h2 + shift_h, c + shift_c, h + shift_h, 400.0 if h2 == h else 60.0)
    return Spectrum(data=D, axes=[A0, A1, A2]), np.array(hsqc)


def test_calibration_first_finds_the_referencing_difference():
    S, hsqc = _cube()
    dc, dh, n = TP.calibrate(S, "HCCH", hsqc)
    assert abs(dc - 2.70) < 0.15 and abs(dh - 0.035) < 0.01 and n >= 8


def test_strip_partners_are_found_with_a_probability():
    S, hsqc = _cube(0.0, 0.0)
    cand, _ = TP.candidates(S, "HCCH", hsqc)
    pr = TP.probability(cand, "HCCH")
    off = cand["diag"] > 0.1
    real = np.array([any(abs(x - h) < 0.04 for _, h in hsqc) for x in cand["x"]])
    assert (off & real).sum() >= 15                              # 9 roots x 2 partners, most found
    assert pr[off & real].mean() > pr[off & ~real].mean() if (off & ~real).any() else True


def test_noesy_pick_reads_the_same_geometry_with_its_own_model():
    from pheasant_nmr.autoassign import noesy_pick as NP
    S, hsqc = _cube(0.0, 0.0)
    cand, _ = TP.candidates(S, "HCCH", hsqc, partner_ref=hsqc[:, 1])
    pr = NP.probability(cand, "N13")
    assert len(pr) == len(cand["x"]) and np.all((pr >= 0) & (pr <= 1))


def test_autonoe_multiplies_by_the_picker_probability():
    from pheasant_nmr.autoassign import noesy as N
    assert N.USE_P_REAL and 0 < N.P_REAL_CLIP[0] < N.P_REAL_CLIP[1] < 1


def test_a_peak_centred_at_another_root_is_that_roots():
    """the HCCH 13C axis is coarse (0.6 ppm per point): a strip box holds the peaks of a neighbouring spin system; the (C, H) centre attributes them"""
    S, hsqc = _cube(0.0, 0.0)
    extra = np.array([[56.0, 4.30 + 0.06]])                     # a root 0.06 ppm 1H (4 points) from system 1's CA root, same carbon: it has no peaks of its own
    roots = np.r_[hsqc, extra]
    cand, _ = TP.candidates(S, "HCCH", roots)
    assert cand["n_moved"] > 0
    own = cand["root"] == len(roots) - 1
    copied = [x for x in cand["x"][own] if min(abs(x - h) for h in (4.30, 1.80, 1.40)) <= 0.04]
    assert not copied                                            # system 1's peaks stay with their own root, not copied onto the extra one
    assert "dctr" in TP.FEATURES and np.all(cand["dctr"] >= 0)


def test_roots_13c_counts_the_evidence():
    from pheasant_nmr.core import Axis, Spectrum
    S, hsqc = _cube(0.0, 0.0)
    bC = Axis(label="13C", n=512, hi_ppm=80.0, dppm=0.15, domain="freq", obs_mhz=213.0)
    bH = Axis(label="1H", n=800, hi_ppm=6.0, dppm=0.0075, domain="freq", obs_mhz=850.0)
    rng = np.random.default_rng(2)
    E = rng.normal(0, 1.0, (512, 800))
    for c, h in list(hsqc) + [(70.0, 2.5)]:                     # (70.0, 2.5): a peak of the HSQC with no TOCSY signal at all
        i, j = int(round((80.0 - c) / 0.15)), int(round((6.0 - h) / 0.0075))
        E[i - 3:i + 4, j - 3:j + 4] += 500.0 * np.exp(-((np.arange(-3, 4)[:, None] / 1.5) ** 2) - (np.arange(-3, 4)[None, :] / 1.5) ** 2)
    roots, tab, cal = TP.roots_13c(Spectrum(data=E, axes=[bC, bH]), None, S)
    near = lambda c, h: bool(((np.abs(roots[:, 0] - c) <= 0.3) & (np.abs(roots[:, 1] - h) <= 0.02)).any()) if len(roots) else False
    assert not near(70.0, 2.5)                                   # no evidence -> not a root
    assert sum(near(c, h) for c, h in hsqc) >= 6


def test_noesy_decoy_threshold_from_the_negated_cube():
    """the threshold of a spectrum from its own decoys (the negated cube); a clean synthetic cube: a low FDR at P 0.9, no flag"""
    from pheasant_nmr.autoassign import noesy_pick as NP
    S, hsqc = _cube(0.0, 0.0)
    dt = NP.decoy_threshold(S, hsqc, "N13", partner_ref=hsqc[:, 1])
    assert NP.P_FLOOR <= dt["p"] <= 0.99 and not dt["flag"] and dt["n_targets"] > 0
