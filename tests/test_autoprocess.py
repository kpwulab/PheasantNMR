"""autoProcess: the phase of a peak at its line centre, the sign-free fit, the convergence rule, the sign rules, the 1H region, the record; on the lab data (skipped
without it) the 2D phases of ICV68 15N HSQC and the topspin-split hetNOE."""
import json
import os

import numpy as np
import pytest

from pheasant_nmr.autoprocess import core as K


def _line(n, centre, phase_deg, width=2.5, amp=1.0, sign=1.0):
    """a complex Lorentzian (absorption + i dispersion) turned by -phase: what an unphased spectrum shows"""
    x = np.arange(n) - centre
    L = amp * sign * (width / (x ** 2 + width ** 2) - 1j * x / (x ** 2 + width ** 2))
    return L * np.exp(-1j * np.deg2rad(phase_deg))


def test_centre_phase_off_grid():
    for c in (100.0, 100.37, 100.5):
        for ph in (-60.0, 0.0, 35.0):
            th, mag, cc = K.centre_phase(_line(256, c, ph), int(round(c)))
            assert abs(cc - c) < 0.1
            assert abs(((np.degrees(th) + ph) + 180) % 360 - 180) < 2.0          # the error is read back (the correction is -th)


def test_sign_free_fit_mixed_signs():
    n, p0, p1 = 1024, 40.0, 25.0
    ks, ph, w = [], [], []
    for c, sgn in ((150, 1), (300, -1), (500, 1), (700, -1), (850, 1)):        # positive and negative peaks together (HNCACB-like)
        k = c / n
        th, mag, cc = K.centre_phase(_line(n, c + 0.3, p0 + p1 * k, sign=sgn), c)
        ks.append(cc / n); ph.append(th); w.append(mag)
    c0, c1, res = K.fit_line(np.array(ph), np.array(w), np.array(ks), np.arange(-60.0, 60.1, 0.5))
    assert abs(((c0 - p0) + 90) % 180 - 90) < 2.0 and abs(c1 - p1) < 2.0       # modulo 180: the overall sign is a rule, not a fit
    assert np.abs(res).max() < 2.0


def test_robust_leaves_out_the_odd_peak():
    k = np.linspace(0.1, 0.9, 8)
    ph = np.deg2rad(-(10.0 + 0.0 * k))
    ph[3] += np.deg2rad(60.0)                                                     # one wrong peak
    c0, c1, res, n_out = K.robust(ph, np.ones(8), k, np.array([0.0]))
    assert abs(c0 - 10.0) < 1.0 and n_out == 1


def test_convergence_rule_and_peak_change():
    assert K.tolerance(0) == K.tolerance(2) == 1.5 and K.tolerance(3) == K.tolerance(4) == 3.0 and K.MAX_ROUNDS == 5
    k = np.array([0.15, 0.25, 0.35])                                              # a p1 change over a narrow region moves the peaks little
    assert K.peak_change(0.0, 6.0, k - 0.25) < 1.0
    assert K.peak_change(2.0, 0.0, k) == pytest.approx(2.0)


def test_sign_rules():
    assert K.sign_rule("HNCACB") == "hncacb" and K.sign_rule("CBCANH") == "hncacb"
    assert K.sign_rule("HNCANNH") == "hnn"
    assert K.sign_rule("HNCO") == K.sign_rule("CBCA(CO)NH") == K.sign_rule(None) == "positive"


def test_choose_case():
    k = np.linspace(0.1, 0.9, 9)
    ph = np.deg2rad(-(-90.0 + 180.0 * k))                                        # a half-dwell indirect dimension
    case, sc = K.choose_case(ph, np.ones(9), k, 9)
    assert case == K.CASES[1]
    case, sc = K.choose_case(np.zeros(9), np.ones(9), k, 9)
    assert case == K.CASES[0]
    case, sc = K.choose_case(np.random.default_rng(1).uniform(-np.pi, np.pi, 9), np.ones(9), k, 9)
    assert case is None or max(sc) >= K.CASE_MIN


def test_record_is_separate(tmp_path):
    from pheasant_nmr.autoprocess import records
    d = tmp_path / "11"
    d.mkdir()
    p = records.save(str(d), False, dict(ok=True, phases=dict(p0=1.0)), dict(p0=1.0))
    assert p.endswith("PheasantNMR.autoprocess.json") and json.load(open(p))["result"]["ok"]
    assert records.path(str(d), True).endswith("PheasantNMR-3D.autoprocess.json")


ICV68 = "/path/to/lab-data"
ICV68_BACKUP = "/path/to/lab-data"


@pytest.mark.skipif(not os.path.isdir(ICV68), reason="lab data not here")
def test_icv68_15n_hsqc():
    from pheasant_nmr.autoprocess.twod import auto2d
    from pheasant_nmr.params import read_params
    pf = next((p for p in (ICV68 + "/PheasantNMR/PheasantNMR.params", ICV68_BACKUP) if os.path.isfile(p)), None)       # the person's saved parameters (moved to a backup)
    if pf is None:
        pytest.skip("the saved parameters of ICV68 job 11 are not here")
    r = auto2d(ICV68, read_params(pf))
    assert r["ok"] and r["temperature"] and abs(r["temperature"] - 300.0) < 0.5
    assert abs(((r["phases"]["p0"] - 103.5) + 180) % 360 - 180) < 3.0 and abs(r["phases"]["p0_2"]) < 6.0


UB25 = "/path/to/lab-data"


@pytest.mark.skipif(not os.path.isdir(UB25), reason="lab data not here")
def test_topspin_split_hetnoe_phases():
    from pheasant_nmr.autoprocess.twod import auto2d
    from pheasant_nmr import pipeline as PL
    r = auto2d(UB25, PL.merged({}))
    assert r["ok"], r.get("reason")


def test_hnn_rule_needs_a_mixed_projection():
    C = np.zeros((40, 50, 60))
    for i, (a, b, c) in enumerate(((10, 10, 10), (20, 25, 30), (30, 40, 50))):
        C[a, b, c] = 10.0                                                         # one sign only: the major peaks positive (standard HNN)
        C[(a + 5) % 40, b, c] = 6.0
    assert K.projection_share(C) < K.HNN_MIXED
    for a, b, c in ((10, 10, 10), (20, 25, 30), (30, 40, 50)):
        C[a, b, c] = -10.0                                                        # the diagonal negative, cross peaks positive: mixed (custom HNN)
    assert K.projection_share(C) >= K.HNN_MIXED


def test_l1_score_finds_the_phase_of_one_dimension():
    rng = np.random.default_rng(3)
    n = 256
    k = np.arange(n) / n
    p0, p1 = 35.0, -20.0
    z = np.zeros(n, complex)
    for c, sgn in ((40, 1), (90, -1), (150, 1), (200, -1), (230, 1)):         # positive and negative lines (sign-free)
        z += _line(n, c + 0.4, 0.0, sign=sgn)
    z = z * np.exp(-1j * np.deg2rad(p0 + p1 * k))
    Z = 0.002 * (rng.normal(size=(40, n)) + 1j * rng.normal(size=(40, n)))     # mostly empty rows (noise) and 4 rows with the lines, as in a cube
    Z[10:14] += z
    R, X = Z.real, (Z * 1j).real                                               # the current spectrum and the one with p0 + 90 (funcs.ps multiplies by exp(+i p))
    idx = K.l1_points(R, X, axis=1)
    d0, d1, sc, base = K.l1_best(R[tuple(idx.T)], X[tuple(idx.T)], k[idx[:, 1]])
    kl = np.array([40, 90, 150, 200, 230]) / n                                 # the phase error left at the lines (p0 and p1 trade off a little)
    left = (d0 - p0) + (d1 - p1) * kl
    assert np.abs((left + 90) % 180 - 90).max() < 6.0 and sc < base
