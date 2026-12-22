"""Calibration first (author's rule): the 1H axis of the 15N-edited side-chain strips is synced to the 13C-HSQC before any pairing (sidechain13c.run).
ICV68: the 13C-HSQC without the water / temperature referencing sat 0.035 ppm low, about the pairing tolerance."""
import numpy as np
from pheasant_nmr.autoassign import sidechain13c as S13


def _case(dh):
    rng = np.random.default_rng(3)
    seq = "KEDLKEDLKEDLKEDLKEDLKEDLK"
    s2cs, hsqc, own, prev, cstrip = {}, [], [], [], []
    res_root = {}
    for i, aa in enumerate(seq[:-1]):
        r = i + 1
        res_root[r] = i
        sites = {"K": [("CA", 56.5, 4.30), ("CB", 33.0, 1.80), ("CG", 24.9, 1.42), ("CD", 29.0, 1.68), ("CE", 42.0, 2.98)], "E": [("CA", 56.8, 4.25), ("CB", 30.2, 2.00), ("CG", 36.2, 2.27)],
                 "D": [("CA", 54.5, 4.60), ("CB", 41.0, 2.70)], "L": [("CA", 55.5, 4.30), ("CB", 42.2, 1.62), ("CG", 27.0, 1.60), ("CD1", 24.8, 0.88), ("CD2", 23.5, 0.84)]}[aa]
        cs, hs = [], []
        for name, c, h in sites:
            c1, h1 = c + rng.normal(0, 0.6), h + rng.normal(0, 0.08)
            s2cs[(r, name)] = [(c, 1.0)]
            s2cs[(r, "H" + name[1:])] = [(h, 0.25)]
            hsqc.append((c1, h1))
            cs.append(c1)
            hs.append(h1 - dh)                                  # the strips: the 1H axis dh lower than the HSQC (HSQC minus strips = +dh)
        prev.append(np.array(hs))
        own.append(np.zeros(0))
        cstrip.append(np.array(cs))
    res_root[len(seq)] = len(seq) - 1
    prev.append(np.zeros(0)); own.append(np.zeros(0)); cstrip.append(np.zeros(0))
    nxt = {r: res_root[r + 1] for r in res_root if r + 1 in res_root}
    col = dict(own=own, prev=[prev[i - 1] if i > 0 else np.zeros(0) for i in range(len(prev))], hbha=None, kinds={"HcoNH", "CcoNH"})
    cst = [cstrip[i - 1] if i > 0 else np.zeros(0) for i in range(len(cstrip))]
    return seq, res_root, col, cst, np.array(hsqc), s2cs


def test_hn_strip_1h_offset_is_measured_and_removed_before_pairing():
    seq, rr, col, cst, hsqc, s2cs = _case(0.035)
    r = S13.run(seq, rr, col, cst, hsqc, s2cs, method="v3")
    assert abs(r.offsets["HSQC vs HN-strip 1H"] - 0.035) < 0.01
    assert any("1H axis of the 13C-HSQC" in w for w in r.warnings)
    seq, rr, col, cst, hsqc, s2cs = _case(0.0)
    r0 = S13.run(seq, rr, col, cst, hsqc, s2cs, method="v3")
    assert r0.offsets["HSQC vs HN-strip 1H"] == 0.0


def test_a_13c_list_off_by_the_referencing_delta_is_corrected_not_skipped():
    # ICV68: 13C-HSQC nominal, HCCH-TOCSY on DSS (+2.70 / +0.035): used after the shift, with a warning; a list 2.0 ppm off (no referencing reason) is still skipped
    seq, rr, col, cst, hsqc, s2cs = _case(0.0)
    diag = np.array([[h, c, h, 1.0] for c, h in hsqc])                      # HCCH-TOCSY diagonal peaks (H other, C, H attached, height)
    for dc, dh, used in ((2.70, 0.035, True), (2.0, 0.0, False)):
        toc = diag.copy()
        toc[:, 1] += dc
        toc[:, [0, 2]] += dh
        r = S13.run(seq, rr, col, cst, hsqc, s2cs, toc=toc, method="v3")
        assert ("HCCH-TOCSY" not in r.skipped) == used
        assert any("water / temperature referencing (2.70" in w for w in r.warnings) == used
