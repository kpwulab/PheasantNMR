"""POLY baseline correction: the row fit (funcs.poly_rows), its use as the last step of the 3D (threed._poly_final) and on the finished 2D spectrum (pipeline.finish)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pheasant_nmr import funcs as f                         # noqa: E402
from pheasant_nmr import threed                             # noqa: E402
from pheasant_nmr.core import Axis, Spectrum                # noqa: E402


def rows_with_baseline(n=128, rows=60, seed=0, order=2, amp=30.0, peaks=4, noise=1.0):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, n)
    base = np.array([np.polynomial.legendre.legval(x, rng.normal(size=order + 1) * amp * np.array([1, .7, .5][:order + 1])) for _ in range(rows)])
    sig = np.zeros((rows, n))
    for r in range(rows):
        for _ in range(peaks):
            sig[r] += 10 ** rng.uniform(0.5, 2.0) * np.exp(-0.5 * ((np.arange(n) - rng.uniform(5, n - 5)) / rng.uniform(1.0, 2.5)) ** 2)
    return sig + base + rng.normal(size=(rows, n)) * noise, sig, base


@pytest.mark.parametrize("n,order", [(64, 2), (128, 2), (633, 4), (2048, 4)])
def test_poly_rows_removes_a_smooth_baseline(n, order):
    y, sig, base = rows_with_baseline(n=n, order=2)
    out, used = f.poly_rows(y, order)
    err = np.sqrt(np.mean((out - sig) ** 2))
    assert err < 0.2 * np.sqrt(np.mean(base ** 2)), (err, np.sqrt(np.mean(base ** 2)))
    assert 0.3 <= used.min() and used.mean() <= 1.0                      # at least the minimum fraction of every row is baseline
    # the peaks keep their height (within a few percent of the largest)
    assert np.abs(out.max(axis=1) - sig.max(axis=1)).max() < 0.1 * sig.max()


def test_poly_rows_does_not_run_away_at_a_signal_on_the_edge():
    rng = np.random.default_rng(1)
    n = 128
    y = rng.normal(size=(20, n))
    y[:, :20] += 5000.0 * np.exp(-0.5 * (np.arange(20) / 8.0) ** 2)              # a tall peak at the left edge of every row
    for order in (1, 2, 4):
        out, _ = f.poly_rows(y, order)
        assert out.min() > -0.02 * out.max(), (order, out.min(), out.max())      # no deep negative lobes


def test_poly_rows_quiet_and_empty_rows():
    out, used = f.poly_rows(np.zeros((3, 64)), 2)
    assert np.allclose(out, 0) and np.isfinite(used).all()
    out, _ = f.poly_rows(np.full((2, 40), 7.0), 1)
    assert np.allclose(out, 0, atol=1e-6)


def test_poly_on_a_spectrum_matches_poly_rows_and_refuses_complex_data():
    y, *_ = rows_with_baseline(n=96, rows=7)
    ax = Axis(label="x", n=96, td=96, sw_hz=1000.0, obs_mhz=500.0, car_ppm=0.0, domain="freq")
    ay = Axis(label="r", n=7, td=1, sw_hz=1.0, obs_mhz=1.0, car_ppm=0.0, domain="freq")
    s = f.poly(Spectrum(y.copy(), [ay, ax]), 2)
    assert np.allclose(s.data, f.poly_rows(y, 2)[0])
    with pytest.raises(ValueError):
        f.poly(Spectrum(y.astype(complex), [ay, ax]), 2)


def test_3d_poly_order_is_checked_and_defaults_to_1():
    assert threed.merged3d()["poly_order"] == 1
    assert threed.merged3d(dict(poly_order=4))["poly_order"] == 4
    with pytest.raises(ValueError):
        threed.merged3d(dict(poly_order=3))
    assert threed.params_from_planes({}, None, poly=True, poly_order=2)["poly_order"] == 2
    assert threed.params_from_planes({}, None, poly=True, poly_order=9)["poly_order"] == 1


def test_3d_poly_is_the_last_step_on_the_finished_cube():
    from test_features import _write_synthetic_3d
    import tempfile
    base = dict(sol=dict(on=False), f3=dict(ext=None), f2=dict(rev=False))
    with tempfile.TemporaryDirectory() as d:
        _write_synthetic_3d(d, [(8.2, 118.0, 174.0)])
        spec = threed.read_bruker_3d(d)
        plain = threed.process_3d(spec, dict(base), workers=1, precision="double").data
        for order in (1, 2):
            P = dict(base, poly_order=order, f2=dict(rev=False, poly=True), f1=dict(poly=True))
            got = threed.process_3d(spec, P, workers=1, precision="double").data
            want = plain.astype(np.float64)
            for axis in (2, 1, 0):                                               # 1H, 15N, 13C of the finished cube, as in threed._poly_final
                m = np.moveaxis(want, axis, -1)
                want = np.moveaxis(f.poly_rows(m.reshape(-1, m.shape[-1]), order)[0].reshape(m.shape), -1, axis)
            assert np.allclose(got, want.astype(got.dtype), rtol=1e-4, atol=1e-4 * np.abs(want).max()), order


def test_2d_direct_poly_is_done_on_the_finished_spectrum():
    from pheasant_nmr import pipeline
    rng = np.random.default_rng(3)
    n1, n2 = 96, 64
    raw = (rng.normal(size=(n1, n2)) + 1j * rng.normal(size=(n1, n2)))
    ax_d = Axis(label="1H", n=n2, td=n2, sw_hz=8000.0, obs_mhz=800.0, car_ppm=4.7, domain="freq")
    ax_i = Axis(label="15N", n=n1, td=n1, sw_hz=2000.0, obs_mhz=80.0, car_ppm=118.0, domain="time")
    s = Spectrum(raw.copy(), [ax_i, ax_d])
    P = dict(poly=dict(direct=True, indirect=False, order=2))
    q = dict(poly=dict(direct=False, indirect=False, order=2))
    # the indirect FT does not depend on the POLY setting any more (the baseline comes after it)
    assert np.allclose(pipeline.indirect_ft(s, P).data, pipeline.indirect_ft(s, q).data)
    fin_p, fin_q = pipeline.finish(pipeline.indirect_ft(s, P), P), pipeline.finish(pipeline.indirect_ft(s, q), q)
    assert not np.allclose(fin_p.data, fin_q.data) and fin_p.data.shape == fin_q.data.shape
