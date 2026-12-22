"""Table 1 and the deposition files (pheasant_nmr/deposit): the shift naming, the NMR-STAR / NEF writers, and the whole package on the ubiquitin run when it is here."""
import os, tempfile
import pytest
from pheasant_nmr.deposit import shifts as SH, writers as W, package as PK
from pheasant_nmr.autoassign import shifts_io as SI

RUN = "/path/to/lab-data"


def _setup():
    rows = [dict(residue=1, aa="L", p=1.0, N=120.0, H=8.3, CA=55.0, CB=42.0, CO=177.0, pa=dict(N=1, H=1, CA=1, CB=1, CO=1)),
            dict(residue=2, aa="V", p=0.95, N=121.0, H=8.1, CA=62.0, CB=32.0, CO=176.0, pa=dict(N=1, H=1, CA=1, CB=1, CO=1)),
            dict(residue=3, aa="A", p=0.9, N=123.0, H=8.0, CA=52.0, CB=19.0, CO=178.0, pa=dict(N=1, H=1, CA=1, CB=1, CO=1), tentative=True),
            dict(residue=4, aa="G", p=0.5, N=109.0, H=8.4, CA=45.0, CB=None, CO=174.0, pa=dict(N=0.5, H=0.5, CA=0.5, CO=0.5))]
    side = [dict(residue=1, carbon="CB", tag="x", C=42.0, H=1.70, p=0.9), dict(residue=1, carbon="CB", tag="y", C=42.0, H=1.60, p=0.9),
            dict(residue=1, carbon="CD1", tag="", C=24.5, H=0.85, p=0.9), dict(residue=1, carbon="CD2", tag="", C=23.0, H=0.80, p=0.9),
            dict(residue=2, carbon="CB", tag="", C=32.0, H=2.0, p=0.9), dict(residue=2, carbon="CG1", tag="", C=21.0, H=0.9, p=0.5)]
    return dict(sequence="LVAG", first=1, assigned=dict(rows=rows, sidechain=dict(rows=side)))


def test_shift_names_ambiguity_and_what_is_left_out():
    out = SH.collect(_setup())
    by = {(a["res"], a["atom"]): a for a in out["atoms"]}
    assert (1, "HB2") in by and by[(1, "HB2")]["amb"] == 2 and by[(1, "HB2")]["nef"] == "HBx" and by[(1, "HB3")]["nef"] == "HBy"
    assert by[(1, "HD11")]["amb"] == 2 and by[(1, "HD11")]["nef"] == "HDx%" and by[(1, "CD2")]["nef"] == "CDy" and (1, "HD13") in by
    assert by[(2, "HB")]["amb"] == 1 and (2, "CG1") not in by                       # p 0.5 side chain left out
    assert not any(a["res"] == 3 for a in out["atoms"]) and out["left_out"]["tentative"] == ["A3"]       # tentative residue left out
    assert not any(a["res"] == 4 and a["atom"] in ("N", "H") for a in out["atoms"]) and out["left_out"]["below_threshold"] == 1
    star = W.nmrstar_shifts(out["atoms"], 1, "test")
    sh, names, _ = SI.read_shifts(star)
    assert sh[(1, "HB2")] == 1.70 and sh[(2, "CB")] == 32.0
    nef = W.nef_combined("LVAG", 1, "test", out["atoms"], "")
    sh2, _, _ = SI.read_shifts(nef)
    assert len(sh2) > 0 and "_nef_chemical_shift_list" in nef and "_nef_sequence" in nef


@pytest.mark.skipif(not os.path.isdir(RUN), reason="the ubiquitin run is not on this machine")
def test_the_package_of_the_ubiquitin_run():
    with tempfile.TemporaryDirectory() as t:
        r = PK.build(RUN, t)
        assert r["n_models"] == 20 and r["n_shifts"] > 500 and {"table1.txt", "shifts.str", "ensemble.cif", "checks.txt"} <= set(r["files"])
        lv = {c["check"]: c["level"] for c in r["checks"]}
        assert lv["the structure has the residues of the sequence at every number"] == "ok" and lv["every atom of a restraint exists in the structure"] == "ok"
        t1 = dict(r["table1"])
        assert int(t1["Distance restraints (NOE)"]) > 1000


def test_assignment_summary_counts():
    """SpinWeave assignment summary (autoassign/summary.py): expected atoms per type and what is assigned."""
    from pheasant_nmr.autoassign import summary as SUM
    s = _setup()
    comp = {x["atom"]: x for x in SUM.completeness(s["assigned"]["rows"], s["assigned"]["sidechain"]["rows"], [], s["sequence"], 1)}
    assert comp["N (amide)"]["expected"] == 4 and comp["N (amide)"]["assigned"] == 2          # residue 3 tentative, residue 4 p 0.5
    assert comp["CB"]["expected"] == 3 and comp["HB"]["expected"] == 2 + 1 + 1                # Leu CH2, Val CH, Ala methyl; no Gly CB
    assert comp["side-chain C (beyond CB)"]["expected"] == 3 + 2                               # Leu CG CD1 CD2, Val CG1 CG2


def test_restraint_groups_over_several_residues_keep_their_residues():
    """a group of an ambiguous restraint (overlapping strips) can hold protons of several residues; NEF and XPLOR wrote them all with the first atom's residue"""
    from pheasant_nmr.structure.calc3d import export as E
    from pheasant_nmr.deposit import package as P
    A = [(10, "LYS", "HA"), (12, "GLU", "HA")]
    B = [(11, "VAL", "HG11"), (11, "VAL", "HG12"), (11, "VAL", "HG13"), (73, "ILE", "HD11"), (73, "ILE", "HD12"), (73, "ILE", "HD13")]
    assert E._nef_atom(B) == [(11, "VAL", "HG1%"), (73, "ILE", "HD1%")]
    nef = "\n".join(E._nef_distance_frame([(1, A, B, 1.8, 6.0)], "noe", "noe"))
    pairs = {(int(x.split()[4]), x.split()[6], int(x.split()[8]), x.split()[10]) for x in nef.splitlines() if len(x.split()) >= 17 and x.split()[0].isdigit()}
    assert pairs == {(10, "HA", 11, "HG1%"), (10, "HA", 73, "HD1%"), (12, "HA", 11, "HG1%"), (12, "HA", 73, "HD1%")}
    assert "(resid 11 and name HG1*) or (resid 73 and name HD1*)" in E._xplor_sel(B)
    upl = E.write_cyana([(1, A, B, 1.8, 6.0), (2, [(5, "ALA", "H")], [(6, "GLY", "H")], 1.8, 3.0)])
    rows = E.rows_from_upl(upl)
    assert len(rows) == 2 and rows[0][1] == A and rows[0][2] == B and rows[0][4] == 6.0 and rows[1][4] == 3.0
