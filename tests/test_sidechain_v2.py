"""Side-chain v2 (autoassign/sidechain_v2.py, docs/SIDECHAIN_V2.md): balancing with overlaps, CH2 on one carbon, strip values explained once, Pf from residue-specific evidence."""
import numpy as np
from pheasant_nmr.autoassign import sidechain_v2 as V2


def _atom(res, heavy, tag, muC, muH, rn="LYS"):
    return dict(res=res, resname=rn, heavy=heavy, tag=tag, muC=muC, sC=1.0, muH=muH, sH=0.25)


def test_balance_shares_a_group_only_with_residue_specific_evidence():
    atoms = [_atom(1, "CE", "", 42.0, 2.9), _atom(2, "CE", "", 42.0, 2.9)]
    S = np.array([[3.0, -5.0], [3.0, -5.0]])                          # both want group 0
    weak = V2.balance(S, atoms, np.zeros((2, 2), int))
    shared = V2.balance(S, atoms, np.array([[2, 0], [2, 0]]))          # each has two residue-specific hits on group 0 (an overlapped Lys CE)
    assert weak[0, 0] < 0.6 and weak[1, 0] < 0.6                        # competition: split
    assert shared[0, 0] > 0.9 and shared[1, 0] > 0.9                    # overlap: both keep it


def test_ch2_protons_count_once_on_a_group():
    atoms = [_atom(1, "CB", "x", 30.0, 1.8), _atom(1, "CB", "y", 30.0, 1.8)]
    M = V2.balance(np.array([[4.0], [4.0]]), atoms, np.zeros((2, 1), int))
    assert M[0, 0] > 0.9 and M[1, 0] > 0.9                              # a degenerate CH2: one peak, two protons


def test_a_strip_value_is_explained_once_in_a_residue():
    # Ile 19: HB at 1.73 on the H(CCO)NH strip; a CG2 methyl must not take a group at 1.73 because of it
    atoms = [_atom(19, "CB", "", 38.0, 1.80, "ILE"), _atom(19, "CG2", "", 17.5, 0.80, "ILE")]
    G = np.array([[38.1, 1.73, 1.0], [17.45, 0.82, 1.0], [17.5, 1.725, 1.0]])
    D = V2.Data(atoms, G, {19: np.zeros(0)}, {19: np.zeros(0)}, {19: np.array([1.73, 4.48])}, True, [np.zeros(0)] * 3, [np.zeros(0)] * 3, {})
    S0, _ = V2.score(D, {})
    D.set_owners({0: 0, 1: 2})                                          # the HB group and the (wrong) methyl group both sit on 1.73: the HB fits it better and owns it
    S1, _ = V2.score(D, {})
    assert S1[1, 2] < S0[1, 2] - 1.0                                    # the methyl lost the reward of the strip value 1.73
    assert S1[0, 0] == S0[0, 0]                                         # the HB keeps it


def test_pf_rises_with_residue_specific_evidence():
    atoms = [_atom(5, "CG", "", 36.0, 2.2, "GLU")]
    G = np.array([[36.1, 2.21, 1.0]])
    seen = V2.Data(atoms, G, {5: np.array([36.1, 30.0])}, {5: np.array([2.21])}, {5: np.array([2.21, 1.9])}, True, [np.zeros(0)], [np.zeros(0)], {})
    unseen = V2.Data(atoms, G, {5: np.array([30.0])}, {5: np.array([1.5])}, {5: np.array([1.9])}, True, [np.zeros(0)], [np.zeros(0)], {})
    pf1, ev1 = V2.pf_of(seen, 0, 0, {}, 0.5)
    pf0, ev0 = V2.pf_of(unseen, 0, 0, {}, 0.5)
    assert pf1 > 0.95 and set(ev1) == {"cconh", "hown", "hprev"} and pf0 < 0.2 and not ev0


def test_cconh_values_of_fixed_carbons_are_not_matched_again():
    """Ile 21 (ICV68): the strip holds CA, CB, CG1 and one methyl value (17.12); CA / CB are fixed by the backbone; the methyl value fits CG2 (17.4) better than CD1 (14.0)"""
    from pheasant_nmr.autoassign.sidechain13c import match_cconh
    at = lambda mu, s: [dict(muC=mu, sC=s)]
    carbs = dict(CA=at(59.72, 0.3), CB=at(42.20, 0.3), CG1=at(27.0, 1.3), CG2=at(17.41, 1.3), CD1=at(14.0, 1.2))
    match_cconh(carbs, np.array([17.12, 27.65, 42.2, 59.65]))
    assert abs(carbs["CG2"][0]["muC"] - 17.12) < 1e-9 and carbs["CD1"][0]["sC"] > 0.3          # CD1 stays free (it used to get 17.12)
    assert abs(carbs["CG1"][0]["muC"] - 27.65) < 1e-9


def test_prior_only_atoms_are_never_confident():
    assert V2.PRIOR_CAP <= 0.5
