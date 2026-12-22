"""Stage 2 of the 4D NUS reconstruction: hypercomplex conversion, schedules, synthetic data, metrics (pheasant_nmr/nus4d).

What these tests can and cannot show: they check the algebra (8 real rows -> 4 complex tensors), the bookkeeping (schedule alignment, signs, row order as DECLARED) and
the metrics. The generator and the reader share one declared convention (States-TPPI sign, echo-antiecho, the quadrature order), so they cannot prove that convention for a real
Bruker 4D NUS ``ser``: that needs a real experiment (design document, questions 2 and 3)."""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr.nus4d import hypercomplex as H                       # noqa: E402
from pheasant_nmr.nus4d import metrics, schedule, synthetic as S       # noqa: E402

MODES = [(4, 4, 4), (5, 5, 5), (6, 5, 5), (6, 4, 4), (4, 5, 4)]
ORDERS = [(0, 1, 2), (2, 1, 0), (1, 0, 2), (0, 2, 1)]


# --------------------------------------------------------------------------------------------------------- hypercomplex
@pytest.mark.parametrize("modes", MODES)
@pytest.mark.parametrize("order", ORDERS)
def test_rows_and_components_are_inverse(modes, order):
    rng = np.random.default_rng(0)
    n = 7
    idx = np.stack([rng.integers(0, 9, n), rng.integers(0, 9, n), rng.integers(0, 9, n)], axis=1)
    c = rng.normal(size=(n, 2, 2, 2, 5)) + 1j * rng.normal(size=(n, 2, 2, 2, 5))
    rows = H.components_to_rows(c, idx, modes, order)
    assert rows.shape == (8 * n, 5)
    assert np.allclose(H.rows_to_components(rows, idx, modes, order), c)


def test_the_quadrature_order_decides_which_row_is_which():
    """with a distinguishable component per row the order parameter is not a no-op: the fastest dimension changes between neighbouring rows"""
    n = 1
    idx = np.zeros((n, 3), int)
    rows = np.arange(8, dtype=float).reshape(8, 1) + 0j
    c = H.rows_to_components(rows, idx, (4, 4, 4), (0, 1, 2))                 # dimension 0 fastest: row r = 4 qc + 2 qb + qa
    for qa, qb, qc in itertools.product((0, 1), repeat=3):
        assert c[0, qa, qb, qc, 0].real == 4 * qc + 2 * qb + qa
    c2 = H.rows_to_components(rows, idx, (4, 4, 4), (2, 1, 0))                # dimension 2 fastest: row r = 4 qa + 2 qb + qc
    for qa, qb, qc in itertools.product((0, 1), repeat=3):
        assert c2[0, qa, qb, qc, 0].real == 4 * qa + 2 * qb + qc


def test_states_tppi_negates_the_odd_points_and_echo_antiecho_is_cos_sin():
    idx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])
    rows = np.ones((32, 1), complex)
    c = H.rows_to_components(rows, idx, (5, 5, 5))
    assert np.allclose(c[:, 0, 0, 0, 0].real, [1, -1, -1, -1])                # one sign per odd index of a States-TPPI dimension
    c = H.rows_to_components(rows, idx, (4, 4, 4))
    assert np.allclose(c, 1)
    # echo-antiecho in dimension 0: E = 1, A = 1 -> cos = 2, sin = 0 ; E = 1, A = 0 -> cos = 1, sin = i
    r = np.zeros((8, 1), complex)
    r[0::2] = 1                                                                # the fastest dimension (0): row pairs (echo, antiecho)
    r[1::2] = 1
    c = H.rows_to_components(r, np.zeros((1, 3), int), (6, 4, 4))
    assert np.allclose(c[0, 0, :, :, 0], 2) and np.allclose(c[0, 1, :, :, 0], 0)
    r[1::2] = 0
    c = H.rows_to_components(r, np.zeros((1, 3), int), (6, 4, 4))
    assert np.allclose(c[0, 0, :, :, 0], 1) and np.allclose(c[0, 1, :, :, 0], 1j)


def test_unsupported_modes_are_refused_not_guessed():
    idx = np.zeros((1, 3), int)
    rows = np.zeros((8, 1))
    with pytest.raises(NotImplementedError):
        H.rows_to_components(rows, idx, (3, 4, 4))                              # TPPI (FnMODE 3): not supported
    with pytest.raises(NotImplementedError):
        H.rows_to_components(rows, idx, (4, 6, 4))                              # echo-antiecho in dimension 1: convention not verified there
    assert H.rows_to_components(rows, idx, (4, 6, 4), ea_dims=(0, 1)).shape == (1, 2, 2, 2, 1)
    with pytest.raises(ValueError):
        H.rows_to_components(rows, idx, (4, 4, 4), (0, 0, 1))
    with pytest.raises(ValueError):
        H.rows_to_components(np.zeros((9, 1)), idx, (4, 4, 4))                  # not 8 rows per point


def test_complex_tensors_need_real_components_and_invert():
    rng = np.random.default_rng(1)
    c = rng.normal(size=(4, 2, 2, 2, 6))
    z = H.to_complex_tensors(c)
    assert z.shape == (4, 2, 2, 6)
    assert np.allclose(H.from_complex_tensors(z), c)
    with pytest.raises(ValueError):
        H.to_complex_tensors(c + 1j)


def expected_z(peak, index, nx):
    """Z[s3, s4] of one peak written directly from exp(i (w2 t2 + s3 w3 t3 + s4 w4 t4)) (no cos / sin products): the independent description of the signal"""
    w1, w2, w3, w4 = peak.freq
    r1, r2, r3, r4 = peak.decay
    p1, p2, p3, p4 = peak.phase
    t1 = np.arange(nx)
    d = np.fft.fft(peak.amp * np.exp(1j * p1) * np.exp((1j * w1 - r1) * t1)).real                   # the direct dimension after FT, phase 0, imaginary part deleted
    out = np.zeros((len(index), 2, 2, nx), complex)
    for i, (a, b, c) in enumerate(index):
        env = np.exp(-(r2 * a + r3 * b + r4 * c))
        for i3, s3 in enumerate((1, -1)):
            for i4, s4 in enumerate((1, -1)):
                out[i, i3, i4] = env * np.exp(1j * (w2 * a + p2 + s3 * (w3 * b + p3) + s4 * (w4 * c + p4))) * d
    return out


@pytest.mark.parametrize("modes", MODES)
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0)])
def test_the_four_tensors_are_the_exponentials(modes, order):
    nx = 16
    peak = S.Peak4D((2 * np.pi * 3 / nx, 0.9, -1.3, 2.1), (0.04, 0.05, 0.03, 0.06), 3.0, (0.3, -0.5, 0.8, 1.1))
    idx = S.full_grid_index((5, 6, 4))
    rows = S.make_rows([peak], idx, nx, modes, order)
    c = H.rows_to_components(rows, idx, modes, order)
    z = H.to_complex_tensors(S.direct_real(c))
    assert np.allclose(z, expected_z(peak, idx, nx), atol=1e-9)


def test_the_sign_of_a_frequency_is_where_the_fft_puts_it():
    """a peak at (w2, w3, w4): the FFT of Z[s3, s4] has it at (w2, s3 w3, s4 w4), for positive and negative frequencies"""
    grid, zf = (8, 10, 6), 2
    N = (grid[0] * zf, grid[1] * zf, grid[2] * zf)
    ks = (3, -4, 2)                                                            # integer points of the zero-filled grid: exact bins
    freq = (2 * np.pi * 4 / 16,) + tuple(2 * np.pi * k / n for k, n in zip(ks, N))
    peak = S.Peak4D(freq, (0.01, 0.0, 0.0, 0.0), 1.0)
    idx = S.full_grid_index(grid)
    for modes in ((4, 4, 4), (5, 5, 5), (6, 5, 5)):
        rows = S.make_rows([peak], idx, 16, modes)
        z = H.to_complex_tensors(S.direct_real(H.rows_to_components(rows, idx, modes)))
        col = int(np.argmax(np.abs(z[:, 0, 0, :]).sum(axis=0)))
        for i3, s3 in enumerate((1, -1)):
            for i4, s4 in enumerate((1, -1)):
                spec = np.abs(np.fft.fftn(_grid_of(z[:, i3, i4, col], idx, grid), s=N, axes=(0, 1, 2)))
                pk = np.unravel_index(np.argmax(spec), N)
                want = tuple(int(np.mod(v, n)) for v, n in zip((ks[0], s3 * ks[1], s4 * ks[2]), N))
                assert pk == want, (modes, s3, s4, pk, want)


def _grid_of(vals, idx, grid):
    g = np.zeros(grid, complex)
    g[idx[:, 0], idx[:, 1], idx[:, 2]] = vals
    return g


# --------------------------------------------------------------------------------------------------------- schedules
def test_schedule_alignment_scatter_and_mask():
    grid = (8, 10, 8)
    nx = 12
    peaks = S.random_peaks(3, seed=3, dynamic_range=10)
    full = S.full_grid_index(grid)
    sched = schedule.poisson_gap(grid, 0.25, seed=2)
    modes = (6, 5, 5)
    zf = H.to_complex_tensors(S.direct_real(H.rows_to_components(S.make_rows(peaks, full, nx, modes), full, modes)))
    zs = H.to_complex_tensors(S.direct_real(H.rows_to_components(S.make_rows(peaks, sched, nx, modes), sched, modes)))
    gfull, _ = H.scatter_to_grid(zf, full, grid)
    g, m = H.scatter_to_grid(zs, sched, grid)
    assert m.sum() == len(sched) and m[0, 0, 0]
    assert np.allclose(g[:, :, m], gfull[:, :, m])                             # the measured points are the points of the full experiment (the order of the rows follows the schedule)
    assert np.all(g[:, :, ~m] == 0)                                            # nothing elsewhere
    with pytest.raises(ValueError):
        H.scatter_to_grid(zs, np.vstack([sched[:-1], sched[:1]]), grid)         # a point twice
    bad = sched.copy()
    bad[-1, 1] = grid[1]
    with pytest.raises(ValueError):
        H.scatter_to_grid(zs, bad, grid)                                       # outside the grid


def test_poisson_gap_fractions_seeds_and_hash():
    grid = (12, 14, 12)
    total = np.prod(grid)
    for f in (0.05, 0.10, 0.15, 0.25):
        s = schedule.poisson_gap(grid, f, seed=1)
        assert abs(len(s) - f * total) <= 0.012 * f * total + 1
        assert tuple(s[0]) == (0, 0, 0) and len({tuple(r) for r in s}) == len(s)
        assert (s >= 0).all() and (s[:, 0] < grid[0]).all() and (s[:, 1] < grid[1]).all() and (s[:, 2] < grid[2]).all()
    a, b, c = (schedule.poisson_gap(grid, 0.15, seed=k) for k in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert schedule.schedule_hash(a, grid) == schedule.schedule_hash(b, grid) != schedule.schedule_hash(c, grid)
    assert schedule.schedule_hash(a, grid) != schedule.schedule_hash(a, (12, 14, 13))
    assert len(schedule.poisson_gap(grid, 1.0)) == total
    dense = np.array([(x, y, z) for z in range(grid[2]) for y in range(grid[1]) for x in range(grid[0])])
    # the density falls with the radius (sine-weighted gaps): more points near the origin than near the far corner
    near = (a.sum(axis=1) < 12).sum() / max(1, (dense.sum(axis=1) < 12).sum())
    far = (a.sum(axis=1) >= 24).sum() / max(1, (dense.sum(axis=1) >= 24).sum())
    assert near > far


def test_read_nuslist(tmp_path):
    p = tmp_path / "nuslist"
    p.write_text("0 0 0\n1 2 3\n\n4 5 6\n")
    assert np.array_equal(schedule.read_nuslist(str(p)), [[0, 0, 0], [1, 2, 3], [4, 5, 6]])
    (tmp_path / "bad").write_text("0 1\n")
    with pytest.raises(ValueError):
        schedule.read_nuslist(str(tmp_path / "bad"))


# --------------------------------------------------------------------------------------------------------- synthetic data and metrics
def test_random_peaks_span_three_orders_and_a_weak_peak_can_sit_next_to_a_strong_one():
    pk = S.random_peaks(8, seed=1)
    amps = np.array([p.amp for p in pk])
    assert amps.max() / amps.min() >= 1000 - 1e-6
    weak = S.weak_next_to_strong(pk[1], (2, 0, 1, 0), (32, 32, 32, 32))
    assert weak.amp == pytest.approx(pk[1].amp / 300)
    assert np.allclose(np.array(weak.freq) - np.array(pk[1].freq), 2 * np.pi * np.array([2, 0, 1, 0]) / 32)


def _small_reference(k=5, seed=4, dyn=20.0):
    grid, nx, zf = (8, 10, 8), 24, (1, 2, 2, 2)
    peaks = S.random_peaks(k, seed=seed, dynamic_range=dyn, wmax=2.6)
    ref = S.reference_spectrum(peaks, grid, nx, zf)
    pos = S.peak_positions(peaks, ref.shape)
    heights = []
    for p in pos:                                                                 # the reference height of each peak: the maximum within 1.5 points
        c = np.rint(p).astype(int)
        sub = [ref[tuple(np.mod(c + o, ref.shape))] for o in itertools.product(range(-1, 2), repeat=4)]
        heights.append(max(sub))
    return ref, pos, np.array(heights), peaks


def test_the_reference_spectrum_has_its_peaks_where_the_peak_list_says():
    ref, pos, heights, peaks = _small_reference()
    assert ref.shape == (24, 16, 20, 16)
    assert (heights > 0).all()
    r = metrics.evaluate(ref, pos, heights, threshold=0.3 * heights.min(), ref_spec=ref)
    assert r.recovered == len(peaks) and r.recovery_rate == 1.0
    assert r.false_peaks == 0
    assert np.allclose(r.ratio, 1.0) and (r.position_error_points <= 1.0).all()


def test_metrics_see_a_lost_weak_peak_a_false_peak_a_shift_and_a_nonlinearity():
    ref, pos, heights, peaks = _small_reference()
    thr = 0.3 * heights.min()
    weakest = int(np.argmin(heights))
    lost = ref.copy()
    c = np.rint(pos[weakest]).astype(int)
    sl = tuple(slice(max(0, ci - 3), ci + 4) for ci in c)
    lost[sl] = 0.0
    r = metrics.evaluate(lost, pos, heights, threshold=thr, ref_spec=ref)
    assert r.recovered == len(peaks) - 1 and not r.found[weakest] and r.ratio[weakest] < 0.5
    # a false peak: a spike far from every peak
    spiked = ref.copy()
    far = None
    for cand in itertools.product(range(0, 24, 5), range(0, 16, 5), range(0, 20, 5), range(0, 16, 5)):
        d = metrics._wrap_dist(np.array(cand, float)[None, :], pos, ref.shape).max(axis=1)
        if d.min() > 5:
            far = cand
            break
    spiked[far] = heights.max()
    assert metrics.evaluate(spiked, pos, heights, threshold=thr, ref_spec=ref).false_peaks == 1
    # a one-point shift of the whole spectrum is a position error of one point (still found within the tolerance)
    r = metrics.evaluate(np.roll(ref, 1, axis=1), pos, heights, threshold=thr, ref_spec=ref)
    assert r.recovered == len(peaks) and 0.5 <= np.median(r.position_error_points) <= 1.5 and r.false_peaks == 0
    # the weak peaks 2 x too low, the strong ones right: the slopes tell it
    order = np.argsort(heights)
    third = max(1, len(heights) // 3)
    scaled = ref.copy()
    for k in order[:third]:
        c = np.rint(pos[k]).astype(int)
        sl = tuple(slice(max(0, ci - 1), ci + 2) for ci in c)
        scaled[sl] = scaled[sl] * 0.6
    r = metrics.evaluate(scaled, pos, heights, threshold=thr, frac=0.3)
    assert r.weak_slope < 0.75 and r.strong_slope > 0.95
    assert "recovered" in r.summary()


@pytest.mark.parametrize("modes", [(4, 4, 4), (5, 5, 5), (6, 5, 5)])
def test_the_back_projection_of_the_full_grid_is_the_plain_fft_reference(modes):
    """two independent routes to the same spectrum: (a) the standard sequential processing (dimension by dimension: cos + i sin, FT, real part), (b) the real part of 1/4 of the
    four back-projections of the four-tensor model that the IST uses. They agree to rounding: this validates the hypercomplex conversion and the model, not only its algebra."""
    grid, nx = (6, 8, 6), 16
    peaks = S.random_peaks(4, seed=7, dynamic_range=10, wmax=2.5)
    full = S.full_grid_index(grid)
    rows = S.make_rows(peaks, full, nx, modes)
    z = H.to_complex_tensors(S.direct_real(H.rows_to_components(rows, full, modes)))
    x = S.back_projection(z, full, grid, (2, 2, 2))
    ref = S.reference_spectrum(peaks, grid, nx, (1, 2, 2, 2), modes)
    assert x.shape == ref.shape == (16, 12, 16, 12)
    assert np.allclose(x.real, ref, rtol=1e-9, atol=1e-9 * np.abs(ref).max())
    assert np.abs(x.imag).max() > 0.05 * np.abs(ref).max()                  # the imaginary part is the dispersion mode: not zero, not the reference


def test_a_sparse_back_projection_keeps_the_strong_peaks_and_loses_weak_ones():
    """the baseline of stage 3 (no reconstruction): the strong peaks are found at 25 % sampling, the recovery of the weak ones is not 100 % -- the metrics must show the loss"""
    grid, nx, zf = (10, 12, 10), 24, (1, 2, 2, 2)
    peaks = S.random_peaks(8, seed=11, dynamic_range=200, wmax=2.5)
    ref = S.reference_spectrum(peaks, grid, nx, zf)
    pos = S.peak_positions(peaks, ref.shape)
    heights = np.array([max(ref[tuple(np.mod(np.rint(p).astype(int) + o, ref.shape))] for o in itertools.product(range(-1, 2), repeat=4)) for p in pos])
    sched = schedule.poisson_gap(grid, 0.25, seed=5)
    z = H.to_complex_tensors(S.direct_real(H.rows_to_components(S.make_rows(peaks, sched, nx, (4, 4, 4)), sched, (4, 4, 4))))
    zfs = S.zero_filled_spectrum(z, sched, grid, (2, 2, 2))
    rep = metrics.evaluate(zfs, pos, heights, threshold=0.3 * heights.min(), ref_spec=ref)
    strong = np.argsort(heights)[-3:]
    assert rep.found[strong].all()
    assert rep.ratio[np.argsort(heights)[:3]].min() < 1.0 or rep.false_peaks > 0         # the sparse adjoint is not the reference: something is lost or something is added
    assert np.isfinite(rep.ratio).all()
