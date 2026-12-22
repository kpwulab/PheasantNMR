"""aromatic.py: ring HD / HE from the CB of the backbone; ring carbons from an aromatic HSQC; the kinds of the programs."""
from pheasant_nmr.autoassign import aromatic as ARO, service as aas


def _t(peaks):
    return dict(dims=[dict(axis="1H"), dict(axis="13C")], peaks=[dict(pos=[dict(ppm=h), dict(ppm=c)], height=1e6) for h, c in peaks])


def test_kinds_of_the_programs():
    assert aas.kind_from_pulprog("hbcbcgcdhdgp", ["13C"]) == "AROHD"
    assert aas.kind_from_pulprog("hbcbcgcdcehegp", ["13C"]) == "AROHE"
    assert aas.kind_from_pulprog("trosyargpphwg", ["13C"]) == "HSQCARO"
    assert aas.kind_from_pulprog("hsqcctetgpsp", ["13C"]) == "HSQC13C"


def test_hd_he_by_cb_and_ring_carbon():
    seq = "AFAYAW"
    rows = [dict(residue=2, aa="F", CB=39.5, pa=dict(CB=1.0)), dict(residue=4, aa="Y", CB=38.2, pa=dict(CB=1.0)), dict(residue=6, aa="W", CB=29.8, pa=dict(CB=1.0))]
    off = 0.3                                                                     # the 2D's CB frame is 0.3 ppm off the backbone's
    hd = _t([(7.20, 39.5 + off), (7.02, 38.2 + off), (7.25, 29.8 + off)])
    he = _t([(7.31, 39.5 + off), (6.75, 38.2 + off)])
    aro = _t([(7.20, 131.4), (7.02, 133.0), (6.75, 118.2), (7.31, 130.9)])
    r = ARO.assign(rows, dict(AROHD=hd, AROHE=he, HSQCARO=aro), seq, 1)
    got = {(x["residue"], x["carbon"]): (round(x["H"], 2), round(x["C"], 1)) for x in r["rows"]}
    assert got[(2, "CD1")] == got[(2, "CD2")] == (7.20, 131.4)
    assert got[(4, "CE1")] == (6.75, 118.2) and got[(4, "CD1")] == (7.02, 133.0)
    assert got[(6, "CD1")][0] == 7.25 and (6, "CE3") not in got                  # no HE peak for the Trp
    assert abs(r["report"]["positions"]["AROHD"]["cb_offset"] - off) < 0.06
