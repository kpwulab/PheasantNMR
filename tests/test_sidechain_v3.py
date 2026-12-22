"""Side-chain v3 (autoassign/sidechain_v3.py, docs/SIDECHAIN_V3.md): HN pairs first, a CH2 on two groups when the residue has two, HBHA(CO)NH protons for HA / HB, degenerate
residues share a group, TOCSY links add atoms the HN strips missed."""
import numpy as np
from pheasant_nmr.autoassign import sidechain_v3 as V3


def _atom(res, heavy, tag, muC, muH, rn="GLU", sC=1.0, sH=0.25):
    return dict(res=res, resname=rn, heavy=heavy, tag=tag, muC=muC, sC=sC, muH=muH, sH=sH)


def _run(atoms, G, Cm, Hprev, hbha=None, P=None, PC=None, Hown=None):
    n = len(G)
    P = P if P is not None else [np.zeros(0)] * n
    PC = PC if PC is not None else [np.zeros(0)] * n
    Hown = Hown if Hown is not None else {r: np.zeros(0) for r in Cm}
    notes = []
    asg, ext, _ = V3.run(atoms, np.asarray(G, float), Cm, Hown, Hprev, True, P, PC, {}, n, notes, hbha=hbha)
    return asg, ext, notes


def test_ch2_takes_both_hn_paired_groups_on_its_carbon():
    # Asp CB: HB 2.74 and 2.97 both on the H(CCO)NH / HBHA(CO)NH strip of the next residue, two HSQC peaks at 40.7; the two protons go to the two peaks, not both to one
    atoms = [_atom(34, "CB", "x", 40.7, 2.82, "ASP", 0.3, 0.15), _atom(34, "CB", "y", 40.7, 2.75, "ASP", 0.3, 0.14)]
    G = [[40.72, 2.741, 1], [40.76, 2.966, 1]]
    asg, ext, _ = _run(atoms, G, {34: np.array([40.67])}, {34: np.array([2.77, 2.966])}, hbha={34: np.array([2.77, 2.966])})
    assert {asg[0][0], asg[1][0]} == {0, 1}
    assert ext[0]["status"] == "hn" and ext[0]["pa"] > 0.8                # the partner's group is no rival (x / y are not told apart)


def test_hbha_protons_go_to_ha_hb():
    # Glu: HB 2.05 is on HBHA(CO)NH, HG 2.25 only on H(CCO)NH; with priors that alone would swap them, the HBHA rule keeps HB on the HBHA proton
    atoms = [_atom(5, "CB", "", 30.0, 2.20), _atom(5, "CG", "", 30.4, 2.10)]
    G = [[30.1, 2.05, 1], [30.3, 2.25, 1]]
    asg, ext, _ = _run(atoms, G, {5: np.array([30.1, 30.3])}, {5: np.array([2.05, 2.25])}, hbha={5: np.array([2.05])})
    assert asg[0][0] == 0 and asg[1][0] == 1


def test_degenerate_residues_share_a_group():
    # K-K: the CE of two lysines at the same place; each residue pairs it with its own strips: both keep it (shared), neither is pushed off
    atoms = [_atom(10, "CE", "", 42.0, 2.95, "LYS"), _atom(11, "CE", "", 42.0, 2.95, "LYS")]
    G = [[42.05, 2.96, 1]]
    asg, ext, _ = _run(atoms, G, {10: np.array([42.0]), 11: np.array([42.1])}, {10: np.array([2.96]), 11: np.array([2.97])})
    assert asg[0][0] == 0 and asg[1][0] == 0
    assert ext[0]["status"] == "shared" and ext[1]["status"] == "shared"


def test_tocsy_link_adds_an_atom_the_hn_strip_missed():
    # Leu: CB paired by the HN strips; CD1 not on them but linked to the CB group by the HCCH-TOCSY (a partner 1H at the CD1 proton)
    atoms = [_atom(7, "CB", "", 42.0, 1.60, "LEU"), _atom(7, "CD1", "", 24.5, 0.85, "LEU")]
    G = [[42.1, 1.62, 1], [24.6, 0.86, 1], [24.4, 0.70, 1]]
    P = [np.array([0.86]), np.array([1.62]), np.zeros(0)]
    asg, ext, notes = _run(atoms, G, {7: np.array([42.1])}, {7: np.array([1.62])}, P=P)
    assert asg[0][0] == 0 and ext[0]["stage"] == "A"
    assert asg[1][0] == 1 and ext[1]["stage"] == "B" and ext[1]["status"] == "tocsy"


def test_ch2_on_one_peak_splits_when_the_hcch_tocsy_confirms_the_second_proton():
    # Lys CB: HBHA(CO)NH shows one HB (1.62); the HSQC has a second peak on the CB carbon (1.34) that the HN strips lack; the HCCH-TOCSY strip of 1.62 shows 1.34 (geminal)
    atoms = [_atom(6, "CB", "x", 33.6, 1.75, "LYS", 0.3, 0.2), _atom(6, "CB", "y", 33.6, 1.70, "LYS", 0.3, 0.2)]
    G = [[33.60, 1.626, 1], [33.58, 1.342, 1]]
    P = [np.array([1.342]), np.array([1.626])]
    asg, ext, notes = _run(atoms, G, {6: np.array([33.6])}, {6: np.array([1.62])}, hbha={6: np.array([1.62])}, P=P)
    assert {asg[0][0], asg[1][0]} == {0, 1} and "1 CH2 split" in notes[0]
    asg0, _, _ = _run(atoms, G, {6: np.array([33.6])}, {6: np.array([1.62])}, hbha={6: np.array([1.62])})
    assert asg0[0][0] == asg0[1][0] == 0                                   # without the TOCSY: one peak (degenerate as far as the data show)


def test_stairs_walk_ca_cb_cg_cd():
    # Lys: CA, CB paired by the HN strips; CG / CD only reachable by the TOCSY: CG is on the CB strip (one bond) and the CA strip (two bonds), CD on the CG and CB strips; decoys
    # at the same expected shifts are on no stair
    atoms = [_atom(9, "CA", "", 56.5, 4.30, "LYS", 0.3, 0.2), _atom(9, "CB", "", 33.0, 1.80, "LYS", 0.3, 0.2),
             _atom(9, "CG", "", 25.0, 1.40, "LYS", 1.0, 0.3), _atom(9, "CD", "", 29.0, 1.65, "LYS", 1.0, 0.3)]
    G = [[56.5, 4.30, 1], [33.0, 1.80, 1], [25.1, 1.42, 1], [24.8, 1.38, 1], [29.1, 1.66, 1], [28.9, 1.62, 1]]
    P = [np.array([1.80, 1.42]), np.array([4.30, 1.42, 1.66]), np.array([4.30, 1.80, 1.66]), np.zeros(0), np.array([1.80, 1.42]), np.zeros(0)]
    PC = [np.array([33.0, 25.1]), np.array([56.5, 25.1, 29.1]), np.array([56.5, 33.0, 29.1]), np.zeros(0), np.array([33.0, 25.1]), np.zeros(0)]
    asg, ext, notes = _run(atoms, G, {9: np.array([56.5, 33.0])}, {9: np.array([4.30, 1.80])}, P=P, PC=PC)
    assert asg[2][0] == 2 and asg[3][0] == 4 and ext[2]["stage"] == "B" and ext[3]["stage"] == "B"


def test_swap_test_flags_swapped_names_inside_a_residue():
    """Lys CG (prior 25) placed on the 29 ppm group and CD (prior 29) on the 25 ppm group -> p_swap near 1; stereo pairs not tested"""
    import numpy as np
    from pheasant_nmr.autoassign import sidechain_v3 as V3
    at = lambda h, mc, mh: dict(res=5, resname="LYS", heavy=h, tag="", muC=mc, sC=1.0, muH=mh, sH=0.2)
    atoms = [at("CG", 25.0, 1.40), at("CD", 29.0, 1.65), dict(at("CD1", 24.5, 0.8), res=6, resname="LEU"), dict(at("CD2", 24.0, 0.8), res=6, resname="LEU")]
    G = np.array([[29.0, 1.65], [25.0, 1.40], [24.0, 0.8], [24.5, 0.8]])
    out = V3._swap_test(atoms, G, {0: 0, 1: 1, 2: 2, 3: 3}, {5: [0, 1], 6: [2, 3]})
    assert out[0]["p_swap"] > 0.99 and out[0]["with"] == "CD"
    assert 2 not in out and 3 not in out
