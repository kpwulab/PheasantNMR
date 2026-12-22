import unittest
import numpy as np
from pheasant_nmr.autoassign.calibrate import calibrate, vote, cluster_roots
from pheasant_nmr.autoassign.synth import make_dataset

OFFS = {
    "HNCA":     {"N": 0.35, "H": -0.020, "CALI": 0.60},
    "HNcoCA":   {"N": -0.20, "H": 0.015, "CALI": -0.30},
    "HNCO":     {"N": 0.55, "H": 0.030, "CO": 0.90},
    "HNcaCO":   {"N": 0.10, "H": -0.010, "CO": -0.40},
    "CBCANH":   {"N": -0.45, "H": 0.025, "CALI": 1.10},
    "CBCAcoNH": {"N": 0.25, "H": -0.030, "CALI": -0.70},
}


def recovered_error(cal, offs):
    """max |cal_offset + true_error| over all (list, frame); calibration should cancel the error
    up to one global gauge per frame, so compare differences to the HSQC/pivot."""
    errs = []
    for fr in ("N", "H", "CALI", "CO"):
        names = [n for (n, f) in cal.offsets if f == fr]
        if len(names) < 2:
            continue
        resid = {n: cal.offsets[(n, fr)] + OFFS.get(n, {}).get(fr, 0.0) for n in names}
        # remove common gauge
        g = np.median(list(resid.values()))
        errs += [(fr, n, abs(v - g)) for n, v in resid.items()]
    return errs


class TestVote(unittest.TestCase):
    def test_pure_shift_1d(self):
        rng = np.random.default_rng(1)
        a = rng.uniform(40, 70, 200)
        b = a + 0.37 + rng.normal(0, 0.03, 200)
        v = vote(a[:, None], b[:, None], 0.2, 2.0)
        self.assertAlmostEqual(v.value[0], -0.37, delta=0.02)

    def test_shift_with_outliers(self):
        rng = np.random.default_rng(2)
        a = rng.uniform(40, 70, 100)
        b = np.concatenate([a + 0.5 + rng.normal(0, 0.03, 100), rng.uniform(40, 70, 200)])
        v = vote(a[:, None], b[:, None], 0.2, 3.0)
        self.assertAlmostEqual(v.value[0], -0.5, delta=0.03)
        self.assertGreater(v.contrast, 1.1)
        self.assertGreater(v.z, 5.0)

    def test_no_signal_has_low_contrast(self):
        rng = np.random.default_rng(3)
        a = rng.uniform(40, 70, 150)
        b = rng.uniform(40, 70, 150)
        v = vote(a[:, None], b[:, None], 0.2, 3.0)
        self.assertLess(v.z, 5.0)


class TestCalibrate(unittest.TestCase):
    def test_clean(self):
        lists, _ = make_dataset(seed=1, offsets=OFFS, dropout=0.0, artifacts=0.0)
        cal = calibrate(lists)
        for fr, n, e in recovered_error(cal, OFFS):
            tol = {"H": 0.008, "N": 0.06, "CALI": 0.08, "CO": 0.08}[fr]
            self.assertLess(e, tol, f"{fr} {n}: {e}")

    def test_realistic_defects(self):
        lists, _ = make_dataset(seed=2, offsets=OFFS, dropout=0.2, artifacts=3.0,
                                csp=(0.01, 0.10, 0.05))
        cal = calibrate(lists)
        for fr, n, e in recovered_error(cal, OFFS):
            tol = {"H": 0.012, "N": 0.12, "CALI": 0.15, "CO": 0.15}[fr]
            self.assertLess(e, tol, f"{fr} {n}: {e}\n{cal.report()}")

    def test_apply_aligns_roots(self):
        lists, _ = make_dataset(seed=3, offsets=OFFS, dropout=0.1, artifacts=1.0)
        cal = calibrate(lists)
        new = cal.apply(lists)
        # median N of HNCO vs HSQC roots should now agree closely
        hs = [l for l in new if l.kind == "HSQC"][0].nh()
        for l in new:
            if l.kind == "HSQC":
                continue
            r = cluster_roots(l.nh()).centers
            sc = np.array([0.2, 0.015])
            d = np.array([np.min(np.sqrt((((r - p) / sc) ** 2).sum(1))) for p in hs[:30]])
            self.assertLess(np.median(d), 1.0)

    def test_gauge_free_hsqc_pinned(self):
        lists, _ = make_dataset(seed=4, offsets=OFFS)
        cal = calibrate(lists, ref="HSQC")
        self.assertEqual(cal.offset("HSQC", "N"), 0.0)
        self.assertEqual(cal.offset("HSQC", "H"), 0.0)


if __name__ == "__main__":
    unittest.main()
