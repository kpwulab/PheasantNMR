"""IST extension of the time domain (nus.ist_batch ``crop``, option ``extend``): the first block is the old result, the extension continues the signals."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr import nus                                  # noqa: E402


def plane(g2=24, g3=32, seed=0):
    """three decaying signals (hypercomplex, States) on a g2 x g3 grid, 40 % of the points sampled; the truth on twice the grid"""
    rng = np.random.default_rng(seed)
    pk = [(0.7, -1.1, 0.03, 0.03, 10.0), (-1.9, 0.4, 0.02, 0.04, 6.0), (2.3, 2.0, 0.04, 0.02, 4.0)]

    def make(n2, n3):
        a, b = np.arange(n2)[:, None], np.arange(n3)[None, :]
        Zp, Zm = np.zeros((n2, n3), complex), np.zeros((n2, n3), complex)
        for w2, w3, r2, r3, A in pk:
            d = A * np.exp(-a * r2 - b * r3) * np.exp(1j * w2 * a)
            Zp += d * np.exp(1j * w3 * b)
            Zm += d * np.exp(-1j * w3 * b)
        return 0.5 * (Zp + Zm), (Zp - Zm) / 2j
    Zc, Zs = make(g2, g3)
    mask = rng.random((g2, g3)) < 0.4
    mask[0, 0] = True
    return Zc, Zs, mask, make(2 * g2, 2 * g3)


def test_extension_keeps_the_acquired_block_and_continues_the_signals():
    g2, g3 = 24, 32
    Zc, Zs, mask, (Tc, Ts) = plane(g2, g3)
    N = (64, 128)
    base = nus.ist_batch(Zc[None] * mask, Zs[None] * mask, mask, N, 300, 0.98, single=False)
    ext = nus.ist_batch(Zc[None] * mask, Zs[None] * mask, mask, N, 300, 0.98, single=False, crop=(2 * g2, 2 * g3))
    assert base[0].shape == (1, g2, g3) and ext[0].shape == (1, 2 * g2, 2 * g3)
    assert np.allclose(ext[0][:, :g2, :g3], base[0]) and np.allclose(ext[1][:, :g2, :g3], base[1])         # the block of the data is the same
    # beyond the data the extension follows the true signals only in part (zeros would give an error of 1.0), a clear improvement, not a perfect one
    beyond = np.ones((2 * g2, 2 * g3), bool)
    beyond[:g2, :g3] = False
    err = np.linalg.norm((ext[0][0] - Tc)[beyond]) / np.linalg.norm(Tc[beyond])
    assert err < 0.7, err


def test_crop_smaller_than_the_grid_is_the_grid_and_larger_than_the_frequency_grid_is_cut():
    Zc, Zs, mask, _ = plane(16, 16)
    a = nus.ist_batch(Zc[None] * mask, Zs[None] * mask, mask, (32, 32), 50, 0.98, single=False, crop=None)
    b = nus.ist_batch(Zc[None] * mask, Zs[None] * mask, mask, (32, 32), 50, 0.98, single=False, crop=(100, 100))
    assert a[0].shape == (1, 16, 16) and b[0].shape == (1, 32, 32)                                          # cut at the frequency grid


def test_extend_option_is_checked():
    from pheasant_nmr.phaser import State
    s = State.__new__(State)
    with pytest.raises(ValueError):
        State._opts3d(s, dict(ist=dict(itr=100, gamma=0.98, extend=5)))
    assert State._opts3d(s, dict(ist=dict(itr=100, gamma=0.98, extend=2)))["ist"]["extend"] == 2.0
    assert State._opts3d(s, {})["ist"]["extend"] == 1.0
