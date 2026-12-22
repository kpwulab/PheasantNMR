"""Side-chain NOE evidence (autoassign/sidechain_noe.py): the group whose NOESY strips fit the structure neighbours of an atom scores higher; partner 1H offsets are measured."""
import numpy as np
from pheasant_nmr.autoassign import sidechain_noe as SN
from pheasant_nmr.autoassign.template import Site


def _site(res, name, carbon, xyz):
    return Site(res=res, aa="A", name=name, carbon=carbon, xyz=np.array(xyz, float).reshape(1, 1, 3))


def _case(shift13=0.0):
    # residue 1 amide H at the origin; residue 5 CB protons 2.5 A away; residue 9 CB 9 A away
    sites = [_site(1, "H", "N", [0, 0, 0]), _site(5, "HB", "CB", [2.5, 0, 0]), _site(9, "HB", "CB", [9.0, 0, 0])]
    R = np.linalg.norm(np.array([s.xyz[0, 0] for s in sites])[:, None] - np.array([s.xyz[0, 0] for s in sites])[None], axis=2)
    atoms = [dict(res=5, heavy="CB", tag=""), dict(res=9, heavy="CB", tag="")]
    G = np.array([[30.0, 1.50, 1.0], [31.0, 1.80, 1.0]])
    # 13C-NOESY: the strip of group 0 shows the amide H 8.20 (partner axis off by shift13); 15N-NOESY: the amide strip shows 1.50
    noe13 = np.array([[8.20 + shift13, 30.0, 1.50], [1.50 + shift13, 30.0, 1.50], [4.0 + shift13, 31.0, 1.80], [1.80 + shift13, 31.0, 1.80]])
    noe15 = np.array([[1.50, 120.0, 8.20], [8.20, 120.0, 8.20]])
    return SN.NoeEvidence(atoms, G, sites, R, noe13, noe15, {1: (120.0, 8.20)})


def test_the_group_seen_by_the_structure_neighbours_wins():
    ne = _case()
    K = ne.known({})
    S = ne.scores(K, np.array([[0.6, 0.3, 0.2, 0.1], [0.6, 0.3, 0.2, 0.1]]))
    assert S[0, 0] > S[0, 1] + 2.0                                      # residue 5 CB (near the amide): group 0, seen both ways
    assert S[1, 0] == 0.0 and S[1, 1] == 0.0                            # residue 9 CB has no known neighbour: no information


def test_partner_offsets_are_measured_and_applied():
    ne = _case(shift13=0.04)                                            # larger than the 1H tolerance
    K = ne.known({})
    rates = np.array([[0.6, 0.3, 0.2, 0.1], [0.6, 0.3, 0.2, 0.1]])
    before = ne.scores(K, rates)[0, 0]
    ne.calibrate_axes({0: dict(g=0, p=0.9)}, d_max=4.0)
    assert ne.axes == dict(noe13=0.0, noe15=0.0, amide=0.0)             # one close pair is fewer than the 10 needed: nothing moves
    ne.axes["noe13"] = -0.04
    ne._apply()
    after = ne.scores(ne.known({}), rates)[0, 0]
    assert after > before


def test_a_4d_cn_peak_places_the_group_next_to_its_amide():
    ne = _case()
    # a CN 4D peak: source = group 0 (C 30.0, H 1.50), detected = the amide of residue 1 (N 120.0, H 8.20); a second, unrelated peak from group 1 to nowhere
    from pheasant_nmr.autoassign import sidechain_noe as SN
    sites = [_site(1, "H", "N", [0, 0, 0]), _site(5, "HB", "CB", [2.5, 0, 0]), _site(9, "HB", "CB", [9.0, 0, 0])]
    R = np.linalg.norm(np.array([s.xyz[0, 0] for s in sites])[:, None] - np.array([s.xyz[0, 0] for s in sites])[None], axis=2)
    atoms = [dict(res=5, heavy="CB", tag=""), dict(res=9, heavy="CB", tag="")]
    G = np.array([[30.0, 1.50, 1.0], [31.0, 1.80, 1.0]])
    ne4 = SN.NoeEvidence(atoms, G, sites, R, None, None, {1: (120.0, 8.20)}, noe4d=dict(cn=[[30.0, 1.50, 120.0, 8.20], [31.0, 1.80, 110.0, 7.00]], cc=None))
    ne4.rates = np.array([[0.6, 0.3, 0.2, 0.1], [0.6, 0.3, 0.2, 0.1]])
    ne4.rates4 = np.array([[0.7, 0.5, 0.2, 0.1], [0.6, 0.2, 0.1, 0.1]])
    S = ne4.scores(ne4.known({}))
    assert S[0, 0] > S[0, 1] + 1.0                                      # residue 5 CB (2.5 A from the amide H): the group whose 4D strip shows that amide
