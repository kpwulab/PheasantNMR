"""Structural quality tab (pheasant_nmr.quality): the text clean-up, the interaction network, the sources of a project and, when gemmi and the ubiquitin file are here, a real analysis."""
import json
import os
import time

import pytest

from pheasant_nmr.quality import service as Q

UBQ = "/path/to/software"


def test_the_text_is_made_readable_for_ifacekit():
    t = ("REMARK x\nMODEL 1\nATOM      1  N   HID A   6      1.0   2.0   3.0  1.00  0.00           N\nATOM      2  SG  CYX A   7      1.0   2.0   3.0  1.00  0.00           S\nENDMDL\nMODEL 2\n"
         "ATOM      1  N   GLH A   6      1.0   2.0   3.0  1.00  0.00           N\nENDMDL\n")
    out = Q.clean_text(t)
    assert "REMARK" not in out and "MODEL        1" in out and "MODEL        2" in out
    assert " HIS A   6" in out and " CYS A   7" in out and " GLU A   6" in out and "HID" not in out and "CYX" not in out


def test_the_network_counts_the_share_of_the_models():
    c = lambda t, a, b, g=True, inter=False: dict(type=t, atom1=a, atom2=b, hbond_geometry=g, inter_unit=inter)
    m1 = dict(contacts=[c("hbond", "A:10:VAL:O", "A:14:ILE:N"), c("salt_bridge", "A:3:ASP:OD1", "A:20:LYS:NZ"), c("hydrophobic", "A:5:LEU:CD1", "A:30:VAL:CG1"), c("hbond", "A:1:MET:O", "A:2:GLN:N", g=False), c("hbond", "A:10:VAL:N", "B:2:X:O", inter=True)])
    m2 = dict(contacts=[c("hbond", "A:14:ILE:N", "A:10:VAL:O"), c("hbond", "A:10:VAL:O", "A:14:ILE:N")])
    net = Q.network([m1, m2])
    e = {(x["i"], x["j"]): x for x in net}
    assert set(e) == {(10, 14), (3, 20), (5, 30)}                                        # no pair without the geometry test, none between chains, atoms of one residue pair are one
    assert e[(10, 14)]["hbond"] == 1.0 and e[(3, 20)]["salt"] == 0.5 and e[(5, 30)]["hydrophobic"] == 0.5 and e[(10, 14)]["sep"] == 4
    assert net[0]["hbond"] == 1.0                                                          # the persistent bonds come first


def test_the_ensembles_of_a_project_are_listed(tmp_path):
    proj = str(tmp_path)
    d = os.path.join(proj, "PheasantNMR", "structure3d", "run-20261113-100000", "downloads")
    os.makedirs(d)
    for n in ("clean-select_ensemble.pdb", "water-select_ensemble.pdb", "anchor-select_ensemble.pdb"):
        open(os.path.join(d, n), "w").write("MODEL        1\nENDMDL\nMODEL        2\nENDMDL\n")
    s = Q.sources(proj)
    assert len(s) == 1 and [f["label"] for f in s[0]["files"]] == ["Water", "Clean", "Anchor"] and s[0]["files"][0]["models"] == 2          # the final ensemble first
    assert Q.result(proj, "../../x") is None and Q.list_results(proj) == []
    with pytest.raises(ValueError):
        Q.file(proj, "q-20261113-100000", "report")


@pytest.mark.skipif(not os.path.isfile(UBQ) or not Q.environment()["ok"], reason="gemmi or the ubiquitin file is not here")
def test_a_real_analysis_of_one_model(tmp_path):
    proj = str(tmp_path)
    r = Q.start(proj, dict(structure=dict(text=open(UBQ).read(), name="1UBQ.pdb"), hydrogens=False))
    for _ in range(200):
        s = Q.status(proj, r["id"])
        if s["state"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert s["state"] == "done", s
    res = Q.result(proj, r["id"])
    assert res["meta"]["models"] == 1 and res["models"][0]["rama_favored_pct"] > 90 and res["network"]
    assert len(res["rama_pts"]) > 50 and res["rama_pts"][0][5] in "fao" and isinstance(res["clashes"], list)
    for kind in ("csv", "json"):
        assert Q.file(proj, r["id"], kind)[0]


def test_the_restraint_helpers(tmp_path):
    import numpy as np
    from pheasant_nmr.quality import restraints as RS
    assert [RS.sep_class(s) for s in (0, 1, 2, 4, 5, 30)] == ["intra", "sequential", "medium", "medium", "long", "long"]
    X = np.array([[[0, 0, 0], [3, 0, 0], [0, 4, 0]], [[0, 0, 0], [6, 0, 0], [0, 4, 0]]], float)           # two models, three atoms
    d = RS.eff(X, [0], [1])
    assert np.allclose(d, [3.0, 6.0])
    d2 = RS.eff(X, [0], [1, 2])                                                                             # a group: (sum r^-6)^(-1/6) is shorter than the nearest
    assert d2[0] < 3.0 and d2[0] > 3.0 * 2 ** (-1 / 6) - 1e-9
    assert np.allclose(RS.eff(X, [0, 1], [1]), RS.eff(X, [0], [1]))                                       # an atom is not a partner of itself
    h = tmp_path / "hbond.upl"
    h.write_text("# x\n   8 ILE H      20 LEU O       2.40\n   8 ILE N      20 LEU O       3.40\n")
    assert RS.parse_hbonds(str(h)) == [(20, 8, 2.4, 3.4)]
    t = tmp_path / "torsion.aco"
    t.write_text("# x\n   6 MET PSI     115.0    195.0\n")
    assert RS.parse_torsions(str(t)) == [(6, "PSI", 115.0, 195.0)]
    p = np.array([[[1, 0, 0], [0, 0, 0], [0, 1, 0], [-1, 1, 0]], [[1, 0, 0], [0, 0, 0], [0, 1, 0], [-1, 1, 0.0001]]], float)
    assert abs(abs(RS._dih(p)[0]) - 180.0) < 1.0


def test_an_ensemble_of_a_run_is_checked_against_its_restraints(tmp_path):
    run = "/path/to/lab-data"
    if not os.path.isfile(run + "/downloads/clean-select_ensemble.pdb"):
        pytest.skip("the ubiquitin run is not here")
    from pheasant_nmr.quality import restraints as RS
    r = RS.analyze(run, "downloads/clean-select_ensemble.pdb", Q.clean_text(open(run + "/downloads/clean-select_ensemble.pdb").read()))
    used = [n for n in r["noes"] if n["used"]]
    assert r["n_models"] == 20 and len(used) == 1538 and r["n_removed"] == 366 and len(r["hbonds"]) == 47 and len(r["torsions"]) == 139
    left = [n for n in r["noes"] if not n["used"]]
    assert sum(n["frac"] >= 0.3 for n in left) > 0.9 * len(left) and sum(n["frac"] >= 0.3 for n in used) < 0.05 * len(used)         # the NOEs that Screen took out are the violated ones


def test_the_page_has_the_exports_and_the_restraint_rows():
    html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pheasant_nmr", "phaser.html"), encoding="utf-8").read()
    for token in ("sqPngDpi", "sqPdf", "0x70,0x48,0x59,0x73", "hydrogen bonds (backbone", "torsion angle restraints (phi / psi windows)", "data-sqexp", "'all restraints'", "sqRama", "Clashes of all models", "Ramachandran outliers", "sqMolShow", "sqMolPanel", "setPointerCapture", "sqRamaM", "range of the models", "sqMapInfo"):
        assert token in html
    assert "sqNet" not in html                                                              # the circle of the interaction network is gone


def test_the_spread_band_of_the_models(tmp_path):
    import numpy as np
    def model(k, odev):
        L = []
        n = 1
        for r in (1, 2, 3):
            for a, (x, y, z) in zip(("N", "CA", "C", "O"), ((0, 0, 0), (1.5, 0, 0), (2.2, 1.2, 0), (2.0, 2.3, 0.2))):
                zz = z + (odev if (r == 2 and a == "O") else 0.0)
                L.append("ATOM  %5d  %-3s ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s" % (n, a, r, x + 4 * r, y, zz, a[0]))
                n += 1
        return "MODEL %8d\n" % k + "\n".join(L) + "\nENDMDL\n"
    f = tmp_path / "e.pdb"
    f.write_text(model(1, 0.0) + model(2, 1.0))
    sp = Q.spread(str(f), "A")
    assert sp["res"] == [1, 2, 3] and abs(sp["mean"][1] - 0.25) < 0.02 and sp["mean"][0] < 0.05 and sp["max"][1] >= sp["mean"][1] >= sp["min"][1]
    f.write_text(model(1, 0.0))
    assert Q.spread(str(f), "A") is None                                                       # one model: no band
