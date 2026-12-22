"""The stereospecific swap of 3D structure (structure/calc3d/stereo.py) and autoNOE's name-free partners of Val / Leu methyls (autoassign/template.prochiral_union):
the union matrix, the restraint mapping, the decision from the conformers (the data favour the other name -> swapped), and the update of the side-chain rows that the user confirms."""
import collections

import numpy as np

from pheasant_nmr.autoassign import template as T
from pheasant_nmr.structure.calc3d import noe as N, stereo as STEREO


def _site(res, aa, name, xyz):
    return T.Site(res, aa, name, "C" + name[1:], np.array(xyz, float)[None, :, :])


def test_prochiral_union_name_free():
    s = [_site(1, "V", "HG1", [[0, 0, 0]]), _site(1, "V", "HG2", [[10, 0, 0]]), _site(2, "A", "HB", [[3, 0, 0]]), _site(3, "L", "HD1", [[13, 0, 0]]), _site(3, "L", "HD2", [[0, 3, 0]])]
    r6 = T.r6_matrix(s)
    u, pairs = T.prochiral_union(s, r6)
    assert sorted(pairs) == [(0, 1), (3, 4)]
    assert np.allclose(u, u.T)
    assert np.isclose(u[2, 0], r6[2, 0] + r6[2, 1]) and np.isclose(u[2, 0], u[2, 1])           # Ala HB sees both Val methyls alike
    four = r6[0, 3] + r6[0, 4] + r6[1, 3] + r6[1, 4]
    assert np.isclose(u[0, 3], four) and np.isclose(u[1, 4], four)                               # pair to pair: all four
    assert np.isclose(u[0, 1], r6[0, 1]) and u[0, 0] == 0                                        # within a pair: kept


class _M:
    pass


def _stereo():
    """Val 5 with methyl 1 = atoms 0-2, methyl 2 = atoms 3-5; partner proton atom 6; a CH2 (HB2 atom 7, HB3 atom 8, shifts 1.0 / 2.0)"""
    st = object.__new__(STEREO.Stereo)
    M = _M()
    M.resname = {5: "VAL", 6: "SER"}
    st.M, st.log = M, (lambda *a: None)
    st.pairs = {(5, "CG"): dict(kind="methyl", members=[[0, 1, 2], [3, 4, 5]], names=["HG1*", "HG2*"], carbons=["CG1", "CG2"], shifts=[None, None]),
                (6, "CB"): dict(kind="CH2", members=[[7], [8]], names=["HB2", "HB3"], carbons=["CB", "CB"], shifts=[1.0, 2.0])}
    st.state = {k: "union" for k in st.pairs}
    st.fixed, st.history, st.peaks, st.rows = False, collections.defaultdict(list), {}, []
    return st


def test_mapping_union_named_swapped():
    st = _stereo()
    r = N.Restraint("j:1", [6], [0, 1, 2], 5.0)
    sp = st.specs(r)
    assert sp == [("b", (5, "CG"), 0)]
    assert st.apply([r])[0].b == [0, 1, 2, 3, 4, 5]                                              # T1-T2: both members
    st.state[(5, "CG")] = "swapped"
    assert st.apply([r])[0].b == [3, 4, 5] and r.b == [0, 1, 2]                                   # a copy; the original kept
    st.peaks = {"j:2": dict(delta=2.01)}
    q = N.Restraint("j:2", [6], [7, 8], 5.0)                                                      # CH2 on the partner side: the proton whose shift matches
    assert st.specs(q) == [("b", (6, "CB"), 1)]


def test_decide_follows_the_conformers_and_fix_in_place(tmp_path):
    st = _stereo()
    X = np.zeros((10, 9, 3))
    X[:, 0:3] = [20.0, 0, 0]                                                                       # methyl named 1 far from the partner
    X[:, 3:6] = [3.0, 0, 0]                                                                        # methyl named 2 near it: the data say "swapped"
    X += np.random.default_rng(0).normal(0, 0.05, X.shape)
    rs = [N.Restraint("j:%d" % k, [6], [0, 1, 2], 5.0) for k in range(3)]
    rows = st.decide(rs, X, "T3")
    assert st.state[(5, "CG")] == "swapped" and st.state[(6, "CB")] == "union"                    # the CH2 has no restraint: stays both members
    assert [r_["decision"] for r_ in rows if r_["kind"] == "methyl"] == ["swapped"]
    st.fix(rs, X, str(tmp_path))
    assert st.fixed and all(r.b == [3, 4, 5] for r in rs)
    assert (tmp_path / "stereo_decisions.json").exists() and (tmp_path / "stereo_decisions.csv").exists()


def test_apply_to_result_swaps_values_and_marks_stereo():
    res = dict(sidechain=dict(rows=[dict(residue=5, carbon="CG1", C=21.0, H=0.80), dict(residue=5, carbon="CG2", C=22.5, H=0.95),
                                    dict(residue=6, carbon="CB", C=63.0, H=3.80, name="HB2"), dict(residue=6, carbon="CB", C=63.0, H=3.90, name="HB3"),
                                    dict(residue=9, carbon="CD1", C=24.0, H=0.70), dict(residue=9, carbon="CD2", C=25.0, H=0.85)]))
    rows = [dict(residue=5, aa="VAL", kind="methyl", carbon="CG", decision="swapped"), dict(residue=6, aa="SER", kind="CH2", carbon="CB", decision="named"),
            dict(residue=9, aa="LEU", kind="methyl", carbon="CD", decision="union")]
    n = STEREO.apply_to_result(res, rows)
    r = res["sidechain"]["rows"]
    assert (r[0]["C"], r[0]["H"], r[1]["C"], r[1]["H"]) == (22.5, 0.95, 21.0, 0.80)
    assert (r[2]["H"], r[3]["H"]) == (3.80, 3.90)
    assert [x["stereo"] for x in r] == [1, 1, 1, 1, 2, 2]
    assert n == dict(swapped=1, stereospecific=2, ambiguous=1)
