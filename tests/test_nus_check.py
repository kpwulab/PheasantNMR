"""nus.sampling_check: the number of sampled points per peak of a plane of the indirect dimensions, and the level that follows."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr import nus                                  # noqa: E402


def cube_with_peaks(k, n1=64, n2=48, nx=120, lines=40, seed=0):
    """k Gaussian peaks in every plane of the 'lines' strongest 1H points (the planes are equal copies with different heights), a little noise"""
    rng = np.random.default_rng(seed)
    c = rng.normal(0, 0.01, (n1, n2, nx)).astype(np.float32)
    ii, jj = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    pos = np.column_stack([rng.integers(4, n1 - 4, 4 * k), rng.integers(4, n2 - 4, 4 * k)])
    keep = []
    for p in pos:                                   # peaks at least 6 points apart
        if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) > 6 for q in keep):
            keep.append(p)
        if len(keep) == k:
            break
    plane = sum(10 ** rng.uniform(1.5, 2.5) * np.exp(-0.5 * (((ii - a) / 1.2) ** 2 + ((jj - b) / 1.2) ** 2)) for a, b in keep)
    for j in range(lines):
        c[:, :, 20 + j] += (plane * (0.5 + j / lines)).astype(np.float32)
    return c, len(keep)


def test_peaks_are_counted_and_the_levels_follow():
    c, k = cube_with_peaks(10)
    r = nus.sampling_check(c, 120)
    assert r["peaks_per_plane"] == k == 10 and r["level"] == "ok" and r["text"] == "" and abs(r["points_per_peak"] - 12.0) < 0.1
    r = nus.sampling_check(c, 45)                   # 4.5 points per peak
    assert r["level"] == "marginal" and "weaker peaks" in r["text"]
    r = nus.sampling_check(c, 20)                   # 2 points per peak
    assert r["level"] == "poor" and "20 sampled points" in r["text"]


def test_many_peaks_make_the_same_schedule_poor_and_no_signal_is_unknown():
    c, k = cube_with_peaks(30)
    assert nus.sampling_check(c, 105)["level"] == "marginal"                   # 3.5 points per peak
    assert nus.sampling_check(c, 60)["level"] == "poor"                        # 2 points per peak
    assert nus.sampling_check(c, 400)["level"] == "ok"
    noise = np.random.default_rng(1).normal(0, 1.0, (32, 32, 60)).astype(np.float32)
    assert nus.sampling_check(noise, 100)["level"] == "unknown"
    assert nus.sampling_check(noise[0], 100)["level"] == "unknown"             # not a cube


def test_sparse_cube_carries_the_temperature(tmp_path):
    """0.7.9: the sparse cube of a NUS 3D (the planes for phasing) carries TE, so the water referencing uses the acquisition temperature, not 298 K"""
    import os
    import pytest
    from pheasant_nmr import nus
    d = "/path/to/lab-data"
    if not os.path.isdir(d):
        pytest.skip("lab data not here")
    s = nus.read_sparse_cube(d)
    assert s.meta.get("te") and abs(s.meta["te"] - 300.0) < 0.5


def test_topspin_split_hetnoe_is_not_interleaved():
    """0.8.0: a class written by TopSpin's split (audit trail "created by split") is an ordinary 2D, not an interleaved hetNOE (Ub job 25 of job 23)"""
    import os
    import pytest
    from pheasant_nmr.bruker import is_hetnoe, is_topspin_split
    base = "/path/to/lab-data"
    if not os.path.isdir(base + "/25"):
        pytest.skip("lab data not here")
    assert is_topspin_split(base + "/25") and not is_hetnoe(base + "/25")
    assert not is_topspin_split(base + "/23") and is_hetnoe(base + "/23")
