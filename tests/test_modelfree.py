"""modelfree.py: Woessner terms, rates (against a second implementation), H building, synthetic recovery of a known tensor and parameters."""
import math
import os

import numpy as np
import pytest

from pheasant_nmr import modelfree as MF

D3Z = "/path/to/software"          # ubiquitin NMR structure with hydrogens (model 1 used)


def _vecs(n, seed=1):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def test_woessner_weights_sum_to_one_and_limits():
    V = _vecs(50)
    A, tau = MF.woessner_axial(2.4e7, 2.0e7, 0.7, 1.1, V)
    assert np.allclose(A.sum(1), 1) and (A >= -1e-12).all()
    R = MF.euler_zyz(0.4, 1.0, 2.2)
    A5, t5 = MF.woessner_aniso(1.8e7, 2.1e7, 2.6e7, R, V)
    assert np.allclose(A5.sum(1), 1)
    # anisotropic with Dx = Dy = axial with the same unique axis (the z column of R = polar angles (beta, alpha))
    Rz = MF.euler_zyz(1.1, 0.7, 0.9)
    Aa, ta = MF.woessner_aniso(2.0e7, 2.0e7, 2.4e7, Rz, V)
    Ab, tb = MF.woessner_axial(2.4e7, 2.0e7, 0.7, 1.1, V)
    w = MF.Physics(600).w
    for i in range(len(V)):
        assert np.allclose(MF.spectral_density(w, Aa[i], ta[i], 0.85, 50e-12), MF.spectral_density(w, Ab[i], tb[i], 0.85, 50e-12), rtol=1e-10)
    # all three equal: isotropic
    Ai, ti = MF.woessner_aniso(2e7, 2e7, 2e7, R, V)
    for i in range(5):
        assert np.allclose(MF.spectral_density(w, Ai[i], ti[i]), MF.spectral_density(w, [1.0], [1 / 1.2e8]), rtol=1e-12)


def test_rates_against_second_implementation():
    """the rates written out again from the equations, term by term (no shared code but the constants)"""
    mu0, hbar, gH, gN, r, csa = 4e-7 * math.pi, 1.054571817e-34, 2.6752218744e8, -2.7126e7, 1.02e-10, -172e-6
    for field in (600.0, 850.0):
        B0 = 2 * math.pi * field * 1e6 / gH
        wH, wN = -gH * B0, -gN * B0                          # signed Larmor frequencies (w = -g B0); J depends on w^2 only
        d2 = ((mu0 / (4 * math.pi)) * hbar * gH * gN / r ** 3) ** 2
        c2 = (wN * csa) ** 2 / 3
        for tm, S2, te, rex in ((4.1e-9, 0.86, 40e-12, 0.0), (9e-9, 0.6, 300e-12, 2.5)):
            def J(w):
                t2 = tm * te / (tm + te)
                return 0.4 * (S2 * tm / (1 + (w * tm) ** 2) + (1 - S2) * t2 / (1 + (w * t2) ** 2))
            R1 = d2 / 4 * (J(wH - wN) + 3 * J(wN) + 6 * J(wH + wN)) + c2 * J(wN)
            R2 = d2 / 8 * (4 * J(0) + J(wH - wN) + 3 * J(wN) + 6 * J(wH) + 6 * J(wH + wN)) + c2 / 6 * (4 * J(0) + 3 * J(wN)) + rex
            NOE = 1 + d2 / (4 * R1) * (gH / gN) * (6 * J(wH + wN) - J(wH - wN))
            P = MF.Physics(field)
            got = P.rates(MF.spectral_density(P.w, [1.0], [tm], S2, te), rex, field)
            assert np.allclose(got, (R1, R2, NOE), rtol=1e-12)
    # zero-quantum (flip-flop) gap = B0 (gH - gN) = |wH| + |wN| for 15N; double quantum = |wH| - |wN| (relax uses the same; the first version swapped them)
    P6 = MF.Physics(600)
    B0 = 2 * math.pi * 600e6 / gH
    assert abs(P6.w[1] - B0 * (gH + abs(gN))) < 1e-3 and abs(P6.w[4] - B0 * (gH - abs(gN))) < 1e-3
    # extreme narrowing without CSA: the largest 15N NOE, 1 + gH / (2 gN) = -3.93
    P = MF.Physics(600, csa=0.0)
    assert abs(P.rates(MF.spectral_density(P.w, [1.0], [1e-14]))[2] - (1 + MF.GAMMA_H / (2 * MF.GAMMA_N))) < 1e-6
    # Rex at a reference field scales with B0^2
    P8 = MF.Physics(800)
    J = MF.spectral_density(P8.w, [1.0], [4e-9])
    assert abs(P8.rates(J, 3.0, 600)[1] - P8.rates(J)[1] - 3.0 * (800 / 600) ** 2) < 1e-9


@pytest.mark.skipif(not os.path.isfile(D3Z), reason="1D3Z not here")
def test_built_h_matches_protonated_structure(tmp_path):
    vh, ih = MF.nh_vectors(D3Z)
    noH = tmp_path / "noH.pdb"                                # the same coordinates without hydrogens: H built from C(i-1), N, CA
    noH.write_text("".join(ln for ln in open(D3Z) if not (ln.startswith("ATOM") and ln[76:78].strip() == "H")))
    vb, ib = MF.nh_vectors(str(noH))
    assert len(ib["built_H"]) > 60 and not ih["built_H"]
    common = sorted(set(vh) & set(vb))
    ang = [math.degrees(math.acos(min(1, float(vh[n] @ vb[n])))) for n in common]
    assert len(common) > 65 and max(ang) < 6 and np.mean(ang) < 2, (max(ang), np.mean(ang))
    assert 19 not in vh and 37 not in vh                    # prolines have no NH
    # the same structure as mmCIF (written here from the PDB atoms) gives the same vectors
    atoms = MF.read_structure(D3Z)
    lines = ["data_x", "loop_"] + ["_atom_site." + c for c in ("group_PDB", "id", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
                                                               "auth_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num")]
    for i, a in enumerate(atoms):
        lines.append("ATOM %d %s . %s %s %d ? %.3f %.3f %.3f 1" % (i + 1, '"%s"' % a["name"] if "'" in a["name"] else a["name"], a["resn"], a["chain"] or "A", a["num"], *a["xyz"]))
    p = tmp_path / "ub.cif"
    p.write_text("\n".join(lines) + "\n#\n")
    vc, _ = MF.nh_vectors(str(p))
    assert set(vc) == set(vh) and all(np.allclose(vc[n], vh[n]) for n in vh)


def _synthetic(fields=(600.0, 800.0), noise=0.02, seed=7, n=72):
    """data from a known axial tensor and known per-residue parameters (most rigid, some loops, some Rex)"""
    rng = np.random.default_rng(seed)
    V = _vecs(n, seed)
    T = MF.Tensor("axial", Dper=3 * (1 / (6 * 4.1e-9)) / (1.2 + 2), Dpar=1.2 * 3 * (1 / (6 * 4.1e-9)) / (1.2 + 2), theta=0.6, phi=2.0)
    truth = {}
    for i in range(n):
        if i % 9 == 4:
            truth[i + 1] = dict(S2=rng.uniform(0.45, 0.65), te=rng.uniform(300e-12, 700e-12), Rex=0.0)          # loop
        elif i % 11 == 6:
            truth[i + 1] = dict(S2=rng.uniform(0.8, 0.9), te=0.0, Rex=rng.uniform(2.0, 5.0))                     # exchange
        else:
            truth[i + 1] = dict(S2=rng.uniform(0.78, 0.92), te=rng.uniform(0, 60e-12), Rex=0.0)
    A, tau = T.terms(V)
    dss = []
    for f in fields:
        P = MF.Physics(f)
        rows = {}
        for i in range(n):
            t = truth[i + 1]
            R1, R2, NOE = P.rates(MF.spectral_density(P.w, A[i], tau[i], t["S2"], t["te"]), t["Rex"], fields[0])
            e = (noise * R1, noise * R2, 0.02)
            rows[i + 1] = (R1 + rng.normal() * e[0], e[0], R2 + rng.normal() * e[1], e[1], NOE + rng.normal() * e[2], e[2])
        dss.append(MF.Dataset(f, rows))
    return dss, {i + 1: V[i] for i in range(n)}, T, truth


def test_synthetic_tensor_and_s2_recovered():
    dss, vecs, T, truth = _synthetic()
    R = MF.fit_tensor(dss, vecs, mc=20)
    s = R["summary"]
    assert R["chosen"] in ("axial", "aniso"), R["ftests"]
    ax = R["fits"]["axial"]["summary"]
    assert abs(ax["tm_ns"] - 4.1) / 4.1 < 0.03, ax
    assert abs(ax["Dratio"] - 1.2) < 0.06, ax
    true_axis = MF.axis_from_angles(0.6, 2.0)
    assert math.degrees(math.acos(abs(float(np.dot(ax["axis"], true_axis))))) < 10
    assert R["errors"].get("tm_ns", 0) > 0
    excl = set(R["excluded"])
    assert all(n in excl for n, t in truth.items() if t["Rex"] > 3.0 or t["S2"] < 0.6), R["excluded"]       # loops (low NOE) and clear Rex left out
    rows = MF.fit_residues(dss, MF._tensor_of_summary(ax), vecs, mc=0)
    err = [r["S2"] - truth[r["residue"]]["S2"] for r in rows if r.get("model")]
    assert len(err) == len(truth) and math.sqrt(np.mean(np.square(err))) < 0.03, math.sqrt(np.mean(np.square(err)))
    rex_found = [r for r in rows if truth[r["residue"]]["Rex"] > 0]
    assert sum(1 for r in rex_found if r["model"] in (3, 4)) >= len(rex_found) - 1
    assert all(r["k"] <= r["n_data"] for r in rows if r.get("model"))


def test_single_field_iso_and_exact_fit_flag(tmp_path):
    dss, vecs, T, truth = _synthetic(fields=(600.0,), n=40)
    res = MF.run(dss, None, out_dir=str(tmp_path), mc=10, log=None, plots=False)
    assert res["tensor"]["chosen"] == "iso" and abs(res["tensor"]["summary"]["tm_ns"] - 4.1) < 0.4
    rows = [r for r in res["residues"] if r.get("model")]
    assert all(r["n_data"] == 3 and r["exact_fit"] == (r["k"] == 3) for r in rows)
    assert all(r.get("dS2") is not None for r in rows)
    txt = open(tmp_path / "modelfree.csv").read().splitlines()
    assert txt[0].startswith("residue,model,S2,dS2,te_ps") and len(txt) == 41
    assert "field 600.000 MHz" in open(tmp_path / "tensor2_data.txt").read()


def test_model5_ts_below_tm():
    """model 5 keeps ts < tm: with ts free up to 20 ns, S2s became undetermined (S2 -> 0) for some BMRB 27011 residues"""
    tm = 5e-9
    T = MF.Tensor("iso", tm=tm)
    fields = (600.0, 800.0)
    rows = [{}, {}]
    for i, f in enumerate(fields):
        P = MF.Physics(f)
        for n, (S2f, S2s, ts) in enumerate(((0.9, 0.7, 1.5e-9), (0.85, 0.6, 3e-9), (0.8, 0.9, 0.8e-9))):
            R1, R2, NOE = P.rates(MF.spectral_density(P.w, [1.0], [tm], S2f * S2s, 0.0, S2f=S2f, ts=ts))
            rows[i][n + 1] = (R1, 0.02 * R1, R2, 0.02 * R2, NOE, 0.02)
    ds = [MF.Dataset(f, r) for f, r in zip(fields, rows)]
    for r in MF.fit_residues(ds, T, models=(5,), mc=0):
        assert r["ts_ns"] <= tm * 1e9 + 1e-9
    assert MF._bounds(5, 2e-9)[1][2] == 2e-9


def test_model5_rejected_at_tm_bound():
    """model 5 is not used when its ts reaches the tm bound; the residue gets the best other model and a note"""
    tm = 5e-9
    T = MF.Tensor("iso", tm=tm)
    fields = (600.0, 800.0)
    rows = [{}, {}]
    for i, f in enumerate(fields):
        P = MF.Physics(f)
        R1, R2, NOE = P.rates(MF.spectral_density(P.w, [1.0], [tm], 0.9 * 0.5, 0.0, S2f=0.9, ts=40e-9))     # a motion slower than tm
        rows[i][1] = (R1, 0.01 * R1, R2, 0.01 * R2, NOE, 0.01)
    ds = [MF.Dataset(f, r) for f, r in zip(fields, rows)]
    r = MF.fit_residues(ds, T, mc=0)[0]
    assert r["model"] != 5 and "model 5 rejected" in r.get("note", "")
    assert MF.fit_residues(ds, T, models=(5,), mc=0)[0]["model"] is None
