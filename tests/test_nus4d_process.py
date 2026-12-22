"""4D NUS stage 3: the IST of nus4d/process.py on synthetic data (CPU) and the 4D UCSF round trip."""
import itertools, os, tempfile
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from pheasant_nmr.nus4d import hypercomplex as H, metrics, schedule, synthetic as S, process as PR
from pheasant_nmr.ucsf import write_ucsf, read_ucsf
from pheasant_nmr.core import Spectrum, Axis


def test_ist_recovers_the_peaks_and_removes_the_artefacts_of_the_zero_filled_spectrum():
    grid, nx, zf, modes = (10, 12, 10), 8, (1, 2, 2, 2), (6, 5, 5)          # the modes of the real data set (echo-antiecho, States-TPPI, States-TPPI)
    peaks = S.random_peaks(8, seed=0, dynamic_range=200.0, wmax=2.6)
    ref = S.reference_spectrum(peaks, grid, nx, zf, modes=modes)
    pos = S.peak_positions(peaks, ref.shape)
    heights = np.array([max(ref[tuple(np.mod(np.rint(p).astype(int) + o, ref.shape))] for o in itertools.product(range(-1, 2), repeat=4)) for p in pos])
    sched = schedule.poisson_gap(grid, 0.2, seed=0)
    z = H.to_complex_tensors(S.direct_real(H.rows_to_components(S.make_rows(peaks, sched, nx, modes), sched, modes)))
    r0 = metrics.evaluate(S.zero_filled_spectrum(z, sched, grid, zf[1:]), pos, heights, threshold=0.3 * heights.min(), ref_spec=ref)
    G, M = H.scatter_to_grid(z, sched, grid)
    N = tuple(2 * g for g in grid)
    X = PR.ist(np.moveaxis(G, -1, 0), M, N, 300, 1e-4 ** (1 / 300), window_pow=0.0, device="cpu", first_half=False).real * np.sqrt(np.prod(N))
    r1 = metrics.evaluate(X, pos, heights, threshold=0.3 * heights.min(), ref_spec=ref)
    assert r1.recovered >= r1.n_true - 1 and r1.false_peaks < 0.3 * r0.false_peaks and 0.8 < r1.strong_ratio_median < 1.1, (r0, r1)


def test_ucsf_4d_round_trip():
    d = np.random.default_rng(1).normal(size=(6, 7, 5, 33)).astype(np.float32)
    ax = [Axis(label=l, n=n, sw_hz=1000.0, obs_mhz=600.0, car_ppm=4.7, domain="freq", hi_ppm=10.0, dppm=0.01) for l, n in zip(("15N", "1H", "15N", "1H"), d.shape)]
    with tempfile.TemporaryDirectory() as t:
        f = os.path.join(t, "x.ucsf")
        write_ucsf(f, Spectrum(d, ax), order=[0, 1, 2, 3])
        r = read_ucsf(f)
        assert r.data.shape == d.shape and np.allclose(r.data, d) and [a.label for a in r.axes] == ["15N", "1H", "15N", "1H"]


def test_a_longer_time_domain_narrows_the_peaks():
    """the ext option (the time domain of an indirect dimension made longer, the new points left to IST): narrower peaks in that dimension"""
    grid, nx, modes = (8, 8, 8), 4, (6, 5, 5)
    peaks = S.random_peaks(1, seed=3, dynamic_range=1.0, wmax=0.3)
    sched = np.array(list(itertools.product(range(grid[0]), range(grid[1]), range(grid[2]))))
    z = H.to_complex_tensors(S.direct_real(H.rows_to_components(S.make_rows(peaks, sched, nx, modes), sched, modes)))
    G, M = H.scatter_to_grid(z, sched, grid)

    def width(G, M, N):
        X = PR.ist(np.moveaxis(G, -1, 0), M, N, 200, 1e-4 ** (1 / 200), device="cpu").real
        X = np.abs(X).max(axis=0)
        k = np.unravel_index(np.argmax(X), X.shape)
        prof = np.roll(X[:, k[1], k[2]], N[0] // 2 - k[0])
        return (prof > prof.max() / 2).sum() / N[0]                           # FWHM as a fraction of the spectral width
    w1 = width(G, M, tuple(2 * g for g in grid))
    Gp = np.pad(G, [(0, 0), (0, 0), (0, grid[0]), (0, 0), (0, 0), (0, 0)])
    Mp = np.pad(M, [(0, grid[0]), (0, 0), (0, 0)])
    w2 = width(Gp, Mp, (4 * grid[0], 2 * grid[1], 2 * grid[2]))
    assert w2 < 0.8 * w1, (w1, w2)


def test_referencing_moves_13c_with_the_1h_zero():
    """ref on: the 1H axes move together, 15N / 13C follow the 1H zero through the IUPAC ratios (reference.py), as the 2D / 3D"""
    from pheasant_nmr.core import Axis, Spectrum
    from pheasant_nmr.reference import apply_ref_dict, XI, water_ppm
    h = Axis(label="1H", n=10, td=10, sw_hz=6000.0, obs_mhz=600.13, car_ppm=4.70, domain="freq")
    c = Axis(label="13C", n=10, td=10, sw_hz=12000.0, obs_mhz=150.91, car_ppm=43.0, domain="freq")
    h2 = Axis(label="1H", n=10, td=10, sw_hz=4800.0, obs_mhz=600.13, car_ppm=3.0, domain="freq")
    n = Axis(label="15N", n=10, td=10, sw_hz=2400.0, obs_mhz=60.82, car_ppm=117.0, domain="freq")
    sp = Spectrum(None, [c, h2, n, h], dict(te=300.0))
    out = apply_ref_dict(sp, dict(on=True))
    dh = out.axes[3].car_ppm - h.car_ppm
    assert abs(out.axes[3].car_ppm - water_ppm(300.0)) < 1e-3          # water at the carrier -> its shift at 300 K
    assert abs((out.axes[1].car_ppm - h2.car_ppm) - dh) < 1e-9          # the other 1H axis moves by the same ppm
    nu0 = h.obs_mhz * 1.0 / (1 + water_ppm(300.0) * 1e-6)
    assert abs(out.axes[0].car_ppm - (c.obs_mhz - XI["13C"] * nu0) * 1e6 / c.obs_mhz) < 1e-6
