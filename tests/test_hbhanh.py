"""HBHANH: the kind from the pulse program, and the HA / HB of residue r from the strips of r and r + 1."""
import numpy as np

from pheasant_nmr.autoassign import service as aas, sidechain13c as S13


def test_hbhanh_kind():
    assert aas.kind_from_pulprog("hbhanhgp3d", ["15N", "1H"]) == "HBHANH"
    assert aas.kind_from_pulprog("hbhaconhgp3d", ["15N", "1H"]) == "HBHAcoNH"
    assert "HBHANH" in aas.SIDE_CHAIN and "HBHANH" in aas.ONLY_ONCE
    assert aas.guess_kind("3D HBHANH", 3) == "HBHANH"


def test_hbhanh_own_takes_values_on_both_strips():
    # strips (roots) 0, 1, 2 for residues 10, 11, 12: residue 10's HA 4.31 / HB 1.85 are on strip 0 (as i) and strip 1 (as i - 1), residue 11's 4.62 / 2.05 on strips 1 and 2
    hbn = [np.array([4.10, 4.31, 1.85]), np.array([4.31, 1.85, 4.62, 2.05]), np.array([4.62, 2.05, 3.90])]
    own = S13.hbhanh_own(dict(hbn=hbn), {10: 0, 11: 1, 12: 2})
    assert sorted(own[11].round(2)) == [2.05, 4.62]                                                        # strip 1 values also on strip 2: residue 11's own
    assert sorted(own[10].round(2)) == [1.85, 4.31]                                                        # strip 0 values also on strip 1
    assert 12 not in own                                                                                   # no strip for residue 13
    assert S13.hbhanh_own(dict(hbn=None), {10: 0}) == {}
