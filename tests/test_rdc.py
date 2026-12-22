"""RDCs (pheasant_nmr.rdc): the table formats, the Saupe-tensor fit, the steric prediction, and (when the files of 1D3Z are here) the data of a real protein."""
import os

import numpy as np
import pytest

from pheasant_nmr.rdc import formats as F, models as MD, predict as P, tensor as T

D3Z = "/path/to/software"
D3Z_MR = "/path/to/software"


def test_dmax_and_the_sign_convention():
    assert abs(T.pair_dmax("N", "H") + 21656) < 20 and T.pair_dmax("CA", "HA") < 0 and T.pair_dmax("CA", "C") < 0          # every pair has the sign of N-H
    assert T.pair_dmax("CA", "HA", physical_sign=True) > 0 and T.pair_dmax("N", "H", physical_sign=True) < 0               # the physical signs of the gamma products
    assert abs(T.pair_dmax("HN", "N") - T.pair_dmax("N", "H")) < 1e-6


def test_the_formats():
    star = """data_x\nsave_a\n   _RDC_constraint_list.Sf_framecode  list_a\n   _RDC_constraint_list.ID 1\n   loop_\n      _RDC_constraint.ID\n      _RDC_constraint.Comp_index_ID_1\n      _RDC_constraint.Atom_ID_1\n      _RDC_constraint.Comp_index_ID_2\n      _RDC_constraint.Atom_ID_2\n      _RDC_constraint.RDC_val\n      _RDC_constraint.RDC_val_err\n      1 2 N 2 H 8.5 0.3\n      2 3 N 3 H -4.0 .\n   stop_\nsave_\n"""
    s = F.read(star)
    assert len(s) == 1 and s[0]["rows"][0] == dict(r1=2, a1="N", r2=2, a2="H", D=8.5, err=0.3, scale=None, length=None) and s[0]["rows"][1]["D"] == -4.0
    xp = "! Dipolar couplings from set_a.\n\nassign ( resid 501 and name OO ) ( resid 501 and name Z ) ( resid 501 and name X ) ( resid 501 and name Y )\n  ( resid 2 and name N ) ( resid 2 and name H ) 1.81 0.3\n\n! Dipolar couplings from set_b.\n\nassign ( resid 501 and name OO ) ( resid 501 and name Z ) ( resid 501 and name X ) ( resid 501 and name Y )\n  ( resid 3 and name N ) ( resid 3 and name H ) -2.25 0.3\n"
    s = F.read(xp)
    assert [x["name"] for x in s] == ["set_a", "set_b"] and s[1]["rows"][0]["D"] == -2.25 and s[0]["rows"][0]["a2"] == "H"
    c = F.read("5 N 5 H 3.2 0.4\n6,N,6,H,-1.0")
    assert len(c) == 1 and [r["D"] for r in c[0]["rows"]] == [3.2, -1.0]
    pales = "DATA SEQUENCE MQIF\nVARS RESID_I RESNAME_I ATOMNAME_I RESID_J RESNAME_J ATOMNAME_J D DD W\nFORMAT %5d %6s %6s %5d %6s %6s %9.3f %9.3f %.2f\n    2 GLN N 2 GLN H 8.100 0.300 1.00\n"
    assert F.read(pales)[0]["rows"][0]["D"] == 8.1


def test_the_fit_finds_a_known_tensor():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(80, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    S = np.diag([-0.2, -0.3, 0.5])
    A = np.array([T.design_row(x) for x in v])
    dm = np.full(80, T.pair_dmax("N", "H"))
    D = (A * dm[:, None]) @ P.to_params(S)
    f = T.fit(A, D + rng.normal(0, 0.05, 80), dm)
    assert f["Q"] < 0.05 and f["R"] > 0.99 and np.allclose(f["S"], S, atol=0.01)
    da, r = T.da_r(S, dm[0])
    assert abs(da - dm[0] * 0.5 / 2) < 1e-6 and abs(r - (2 / 3) * (-0.2 + 0.3) / 0.5) < 1e-9


def test_the_steric_model_aligns_the_long_axis():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 3)) * np.array([4.0, 4.0, 16.0])                  # a cigar along z
    r = np.full(300, 1.7)
    S = P.predict_S(X[None], r, "planes", gap=120.0)
    w, V = T.principal(S)
    assert abs(np.trace(S)) < 1e-9 and abs(V[2, 2]) > 0.95                      # the largest component is along the long axis
    assert w[2] > 0                                                              # a bicelle (normal perpendicular to B0): the long axis prefers B0
    Sf = P.predict_S(X[None], r, "planes", gap=120.0, normal_perp_b0=False)
    assert np.allclose(Sf, -2 * S, atol=1e-9)
    with pytest.raises(ValueError):
        P.planes(X, r, gap=10.0)                                                 # the molecule does not fit between the walls


@pytest.mark.skipif(not (os.path.isfile(D3Z) and os.path.isfile(D3Z_MR)), reason="the files of 1D3Z are not here")
def test_ubiquitin_1d3z():
    M = MD.Models(open(D3Z).read())
    sets = {s["name"][-4:]: s for s in F.read(open(D3Z_MR).read())}
    nh = next(s for s in F.read(open(D3Z_MR).read()) if s["rows"][0]["a1"] == "N" and s["rows"][0]["a2"] == "H")
    A, dm, D, E, used = MD.vectors(M, nh["rows"])
    f = T.fit(A, D, dm)
    da, r = T.da_r(f["S"], T.pair_dmax("N", "H"))
    assert len(D) > 55 and f["Q"] < 0.08 and f["R"] > 0.99 and -11 < da < -8 and 0.1 < r < 0.25                       # the N-H couplings of the ensemble: Q 0.046
    heavy = M.heavy()
    S = P.predict_S(M.X[:, heavy], M.radii()[heavy], "planes", gap=60.0)                                              # the shape alone
    c = P.rdcs(S, A, dm)
    assert np.corrcoef(c, D)[0, 1] > 0.9 and P.best_scale(c, D) > 0                                                   # correlation 0.96, the sign of the tensor is right


K39 = "/path/to/software"
K39_MR = "/path/to/software"


@pytest.mark.skipif(not (os.path.isfile(K39) and os.path.isfile(K39_MR)), reason="the files of 2K39 are not here")
def test_ubiquitin_2k39_ensemble():
    M = MD.Models(open(K39).read())
    sets = F.read(open(K39_MR).read())
    assert len(M.X) > 100 and len(sets) == 36 and sum(len(s["rows"]) for s in sets) == 3302
    qs = []
    for s in sets:
        A, dm, D, E, used = MD.vectors(M, s["rows"])
        qs.append(T.fit(A, D, dm)["Q"])
    assert np.median(qs) < 0.12                                                              # the RDC-refined ensemble explains the data (median Q 0.08)
    heavy = M.heavy()
    S = P.predict_S(M.X[:, heavy], M.radii()[heavy], "planes", gap=60.0)
    A, dm, D, E, used = MD.vectors(M, sets[11]["rows"])                                      # a medium of steric type
    c = P.rdcs(S, A, dm)
    assert np.corrcoef(c, D)[0, 1] > 0.9 and P.best_scale(c, D) > 0
    bad = MD.vectors(M, sets[20]["rows"])                                                    # an axial medium that the shape does not predict
    assert abs(np.corrcoef(P.rdcs(S, bad[0], bad[1]), bad[2])[0, 1]) < 0.7


@pytest.mark.skipif(not os.path.isfile(D3Z), reason="the files of 1D3Z are not here")
def test_the_service_compares_with_measured_rdcs(tmp_path):
    import time
    from pheasant_nmr.quality import service as Q
    from pheasant_nmr.rdc import service as R
    if not Q.environment()["ok"]:
        pytest.skip("gemmi is not installed")
    proj = str(tmp_path)
    j = Q.start(proj, dict(structure=dict(text=open(D3Z).read(), name="1D3Z.pdb"), hydrogens=False))
    for _ in range(120):
        if Q.status(proj, j["id"])["state"] in ("done", "error"):
            break
        time.sleep(0.5)
    rows = "\n".join("%d N %d H %s" % (r["r1"], r["r2"], r["D"]) for s in F.read(open(D3Z_MR).read()) if s["rows"][0]["a1"] == "N" and s["rows"][0]["a2"] == "H" for r in s["rows"])
    o = R.run(proj, dict(id=j["id"], medium="planes", rdc_text=rows))
    c = o["comparison"][0]
    assert o["tensor"]["Da_NH"] < 0 and abs(o["tensor"]["Da_NH"] + 10) < 0.5 and len(o["predicted"]) > 200
    assert c["corr"] > 0.9 and not c["inverted"] and c["Q_fit"] < 0.08 and c["axis_angle"] < 15
    with pytest.raises(ValueError):
        R.run(proj, dict(id="../x"))


def test_the_tube_model_is_nearly_axial_and_aligns_the_long_axis():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 3)) * np.array([4.0, 4.0, 16.0])
    S = P.predict_S(X[None], np.full(300, 1.7), "tube", radius=45.0)
    w, V = T.principal(S)
    assert abs(np.trace(S)) < 1e-9 and abs(V[2, 2]) > 0.95 and w[2] > 0 and abs(w[0] - w[1]) < 0.3 * w[2]
    with pytest.raises(ValueError):
        P.tube(X, np.full(300, 1.7), radius=5.0)


def test_error_estimate_cross_validation_and_orientation():
    rng = np.random.default_rng(5)
    v = rng.normal(size=(70, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    S = np.diag([-0.2e-3, -0.3e-3, 0.5e-3])
    A = np.array([T.design_row(x) for x in v])
    dm = np.full(70, T.pair_dmax("N", "H"))
    D = (A * dm[:, None]) @ P.to_params(S) + rng.normal(0, 0.2, 70)
    b = T.bootstrap(A, D, dm, dm[0], n=100)
    f = T.fit(A, D, dm)
    assert 0 < b["Da_sd"] < 0.5 and 0 < b["R_sd"] < 0.2 and T.leave_one_out_q(A, D, dm) >= f["Q"]
    assert abs(T.gdo(S) - np.sqrt(2 / 3 * (0.04 + 0.09 + 0.25) * 1e-6)) < 1e-9
    a, be, ga = T.euler_zyz(np.eye(3))
    assert abs(be) < 1e-6
    th = np.radians(30)
    V = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])                # a rotation of the z axis by 30 degrees about y
    assert abs(T.euler_zyz(V)[1] - 30) < 1e-6


def test_the_service_takes_an_uploaded_structure_and_the_two_modes(tmp_path):
    from pheasant_nmr.rdc import service as R
    if not os.path.isfile(D3Z):
        pytest.skip("the files of 1D3Z are not here")
    txt = open(D3Z).read()
    o = R.run(str(tmp_path), dict(structure=dict(text=txt, name="1D3Z.pdb"), mode="predict", medium="planes", da_nh=12))
    assert o["mode"] == "predict" and abs(o["tensor"]["Da_NH"] + 12) < 0.5 and o["n_models"] == 10 and o["resnames"][6] == "LYS" and "comparison" not in o
    with pytest.raises(ValueError):
        R.run(str(tmp_path), dict(structure=dict(text=txt, name="x.pdb"), mode="fit"))                      # fit needs the measured RDCs
    with pytest.raises(ValueError):
        R.run(str(tmp_path), dict(structure=dict(text="data_x\n_atom_site.id 1\n", name="x.cif")))        # mmCIF
    rows = "\n".join("%d N %d H %s" % (r["r1"], r["r2"], r["D"]) for s in F.read(open(D3Z_MR).read()) if s["rows"][0]["a1"] == "N" and s["rows"][0]["a2"] == "H" for r in s["rows"])
    f = R.run(str(tmp_path), dict(structure=dict(text=txt, name="1D3Z.pdb"), mode="fit", rdc_text=rows, medium="tube"))
    d = f["comparison"][0]["detail"]
    assert f["mode"] == "fit" and abs(d["Da"] + 9.5) < 0.5 and d["Da_sd"] < 0.5 and d["Q_free"] < 0.1 and d["z_to_molecule_axes"][0] < 20 and {r["model"] for r in d["rank"]} == {"bicelle", "stretched gel"}


def test_the_page_has_the_rdc_tab():
    html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pheasant_nmr", "phaser.html"), encoding="utf-8").read()
    for token in ('id="rdcbtn"', "rdcOpen", "rdcClose", "name=\"rdcMode\"", "What the measured RDCs", "/api/rdc/run"):
        assert token in html
    assert "sqRdc" not in html and 'id="sqRdc"' not in html


def test_missing_hydrogens_are_built_with_the_right_geometry():
    # a peptide of three residues along x (ideal-ish): N, CA, C, CB of every residue
    atoms = {1: dict(N=(0.0, 0.0, 0.0), CA=(1.46, 0.0, 0.0), C=(2.0, 1.4, 0.0), CB=(1.9, -0.9, 1.2)),
             2: dict(N=(3.3, 1.5, 0.0), CA=(4.0, 2.7, 0.0), C=(5.5, 2.5, 0.0), CB=(3.6, 3.5, 1.2)),
             3: dict(N=(6.1, 3.6, 0.0), CA=(7.5, 3.6, 0.0), C=(8.2, 4.9, 0.0), CB=(8.0, 2.7, 1.2))}
    lines, k = [], 1
    for r, d in atoms.items():
        for nm, xyz in d.items():
            lines.append("ATOM  %5d  %-3s ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s" % (k, nm, r, xyz[0], xyz[1], xyz[2], nm[0]))
            k += 1
    M = MD.Models("\n".join(lines))
    B, added = MD.add_hydrogens(M)
    assert added == dict(H=2, HA=3)                                                      # no amide H for residue 1 (no C(i-1)), HA for all three
    n2, h2, ca2 = (B.X[0, B.find(2, a)] for a in ("N", "H", "N"))
    v = h2 - n2
    assert abs(np.linalg.norm(v) - 1.02) < 1e-6
    u1 = (atoms[2]["N"] and np.array(atoms[2]["N"]) - np.array(atoms[1]["C"]))
    u2 = np.array(atoms[2]["N"]) - np.array(atoms[2]["CA"])
    bis = u1 / np.linalg.norm(u1) + u2 / np.linalg.norm(u2)
    assert np.dot(v / np.linalg.norm(v), bis / np.linalg.norm(bis)) > 0.999               # along the bisector, away from both bonds
    ha = B.X[0, B.find(2, "HA")] - np.array(atoms[2]["CA"])
    assert abs(np.linalg.norm(ha) - 1.09) < 1e-6
    for a in ("N", "C", "CB"):
        b = np.array(atoms[2][a]) - np.array(atoms[2]["CA"])
        ang = np.degrees(np.arccos(np.dot(ha, b) / np.linalg.norm(ha) / np.linalg.norm(b)))
        assert 95 < ang < 125                                                             # a tetrahedral-like arrangement
    B2, again = MD.add_hydrogens(B)
    assert again == dict(H=0, HA=0) and B2.X.shape == B.X.shape                           # what is there is not built twice


def test_the_fetch_checks_the_code():
    from pheasant_nmr.rdc import service as R
    for bad in ("", "zz", "12345", "../x", "abc!"):
        with pytest.raises(ValueError):
            R.fetch(bad)


def test_the_page_has_the_fetch_and_the_hydrogen_option():
    html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pheasant_nmr", "phaser.html"), encoding="utf-8").read()
    for token in ('value="fetch"', "/api/rdc/fetch", 'id="rdcAddH"', "Hydrogens built from the heavy atoms"):
        assert token in html
