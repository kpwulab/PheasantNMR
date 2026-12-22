"""spinsys._same_sign: a CBCA(CO)NH whose CA and CB peaks have the same sign is not split by sign (the CB group was empty and the CB of the residue before was lost);
an HNCACB-type list with opposite signs is still split"""
import numpy as np

from pheasant_nmr.autoassign import spinsys as SS
from pheasant_nmr.autoassign.model import EXPERIMENTS, PeakList


def _list(kind, ca_sign, cb_sign, n=30):
    cols = EXPERIMENTS[kind]
    rng = np.random.default_rng(0)
    xyz = np.zeros((2 * n, len(cols)))
    xyz[:, cols.index("CALI")] = np.r_[rng.uniform(51, 59, n), rng.uniform(26, 44, n)]
    h = np.r_[np.full(n, ca_sign, float), np.full(n, cb_sign, float)] * rng.uniform(1, 2, 2 * n)
    return PeakList("x", kind, xyz, h)


def test_same_sign_list_is_not_split():
    assert SS._same_sign(_list("CBCAcoNH", 1, 1))
    assert SS._same_sign(_list("CBCAcoNH", -1, -1))


def test_opposite_sign_list_is_split():
    assert not SS._same_sign(_list("CBCANH", 1, -1))
    assert not SS._same_sign(_list("CBCAcoNH", -1, 1))


def test_no_heights_or_few_peaks_is_not_called_same_sign():
    pl = _list("CBCAcoNH", 1, 1)
    pl.height = None
    assert not SS._same_sign(pl)
    few = _list("CBCAcoNH", 1, 1, n=4)
    assert not SS._same_sign(few)
