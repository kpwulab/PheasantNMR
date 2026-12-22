"""Acquisition order 312: the acqu3s dimension is the inner loop of ser; the readers must give the same cube."""
import numpy as np

from pheasant_nmr.nus import read_sparse_cube
from pheasant_nmr.threed import read_bruker_3d
from test_nus_echo_antiecho import write_exp


def _aqseq(path):
    a = path / "acqus"
    a.write_text(a.read_text() + "##$AQSEQ= 1\n")


def test_uniform_312_equals_321(tmp_path):
    rng = np.random.default_rng(5)
    raw = rng.normal(size=(16, 12, 128)) + 1j * rng.normal(size=(16, 12, 128))      # (td3, td2, nx): order 321, row = i3 * td2 + i2
    write_exp(tmp_path / "a", raw.reshape(-1, 128), (5, 5))
    write_exp(tmp_path / "b", raw.transpose(1, 0, 2).reshape(-1, 128), (5, 5))      # the same data recorded in order 312: row = i2 * td3 + i3
    _aqseq(tmp_path / "b")
    np.testing.assert_allclose(read_bruker_3d(str(tmp_path / "b")).data, read_bruker_3d(str(tmp_path / "a")).data, rtol=0, atol=0)


def test_nus_312_equals_uniform(tmp_path):
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(16, 12, 128)) + 1j * rng.normal(size=(16, 12, 128))
    points = [(5, 7), (0, 0), (2, 3), (1, 6), (4, 2)]
    sampled = np.concatenate([raw[2 * b:2 * b + 2, 2 * a:2 * a + 2].transpose(1, 0, 2).reshape(4, 128) for a, b in points])   # 312: the 3-component fastest
    write_exp(tmp_path / "u", raw.reshape(-1, 128), (5, 5))
    write_exp(tmp_path / "n", sampled, (5, 5), points)
    _aqseq(tmp_path / "n")
    full, sparse = read_bruker_3d(str(tmp_path / "u")).data, read_sparse_cube(str(tmp_path / "n")).data
    expected = np.zeros_like(full)
    for a, b in points:
        expected[b, :, a] = full[b, :, a]
    np.testing.assert_allclose(sparse, expected, rtol=0, atol=0)
