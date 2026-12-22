"""NOEmatch (TEST module): the numpy parts of the features, the calibration onto the SpinWeave frame, the consensus rules of the structure calculation
(fixed / ambiguous / set aside / autoNOE only, Screen protection, the r^-6 decision after Screen) and, when torch, the model and the ICV68 files are here, a whole case."""
import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest

from pheasant_nmr.noematch import features as FT, service as NM
from pheasant_nmr.structure.calc3d.consensus import Consensus

ICV = "/path/to/lab-data"


def test_strips_and_match():
    roots = np.array([[120.0, 8.0], [115.0, 7.5]])
    peaks = np.array([[120.05, 8.01, 4.2, 100.0], [120.0, 8.0, 8.0, 400.0], [115.0, 7.5, 1.0, np.nan], [100.0, 6.0, 3.0, 5.0]])
    s = FT.strips_real(roots, peaks, FT.TOL15)
    assert sorted(s[:, 0].astype(int).tolist()) == [0, 0, 1]                     # the far peak is on no strip
    r0 = s[s[:, 0] == 0]
    assert abs(r0[r0[:, 1] == 4.2][0, 2] - 0.25) < 1e-6                         # rel = |I| / the largest |I| of the strip
    assert abs(s[s[:, 0] == 1][0, 2] - 0.125) < 1e-6                            # no intensity: the synthetic median
    f, dev = FT.match(peaks[:, :2], roots, np.array(FT.TOL15))
    assert abs(f - 0.75) < 1e-9 and dev.shape == (3, 2)


def test_order_cols_and_offset_grid():
    rng = np.random.default_rng(1)
    H = rng.uniform(7, 9.5, 300)
    N = rng.uniform(105, 130, 300)
    Hi = rng.uniform(0, 10, 300)
    A = np.c_[N, H, Hi]                                                          # heavy atom first: the order is found from the values
    assert FT.order_cols(A, 60.0) == [1, 0, 2]
    assert FT.order_cols(np.c_[H, N], 60.0) == [0, 1]
    rX, rH = N[:100], H[:100]
    f, dx, dh = FT.coarse(None, N[:100] + 0.6, H[:100] - 0.02, rX, rH, FT.TOL15)
    assert f > 0.95 and abs(dx - 0.6) < 0.02 and abs(dh + 0.02) < 0.003


def test_calibrated_moves_onto_the_spinweave_frame():
    rows = [dict(residue=i, aa="A", N=110.0 + i * 0.3, H=7.0 + i * 0.05, CA=50.0 + i * 0.1, CB=18.0 + i * 0.1, p=0.9) for i in range(1, 21)]
    assigned = dict(rows=rows, sidechain=None)
    lines = ["      A %d ALA %s %.4f 0.0" % (r["residue"], at, r[k] + off) for r in rows for at, k, off in (("N", "N", 0.4), ("H", "H", 0.02), ("CA", "CA", -2.7), ("CB", "CB", -2.7))]
    lines[0] = "      A 1 ALA N 140.0000 0.0"                                      # one wrong atom: out of the robust median
    nef, off = NM.calibrated("\n".join(lines), assigned, "A" * 20, 1, log=lambda *a: None)
    assert abs(off["N"] - 0.4) < 1e-6 and abs(off["H"] - 0.02) < 1e-6 and abs(off["C"] + 2.7) < 1e-6
    v = {(int(t.split()[1]), t.split()[3]): float(t.split()[4]) for t in nef.splitlines()}
    assert abs(v[(5, "CA")] - rows[4]["CA"]) < 1e-3 and abs(v[(5, "N")] - rows[4]["N"]) < 1e-3


def test_agreement():
    a = dict(rows=[dict(residue=1, H=8.0, N=120.0), dict(residue=2, H=7.5, N=115.0), dict(residue=3, H=None, N=None)])
    b = dict(rows=[dict(residue=1, H=8.01, N=120.1), dict(residue=2, H=8.2, N=125.0), dict(residue=3, H=7.0, N=110.0)])
    g = NM.agreement(b, a)
    assert (g["same"], g["differ"], g["differ_residues"], g["noematch_only"]) == (1, 1, [2], 1)


class _Run:
    """the parts of calc3d.runner.Run that Consensus uses"""
    def __init__(self, tmp, ai_peaks):
        self.dir = str(tmp)
        self.s = dict(sequence="AAAAAAAAAA", first=1, assigned=dict(rows=[dict(residue=i, aa="A", N=120.0 + i, H=8.0 + 0.1 * i, p=0.9) for i in range(1, 11)], sidechain=None))
        self.o = dict(nfold=5)
        self.st = {}
        self.msgs = []
        self._ai = ai_peaks

    def log(self, *a):
        self.msgs.append(" ".join(str(x) for x in a))

    def _assign(self, text, chain, work, min_p, assigned=None):
        return dict(result=dict(peaks=self._ai))


def _pk(i, strip, res, site, src="assigned"):
    return dict(job="A-33", id=i, state="assigned", strip=list(strip), strip_src="assigned", candidates=[dict(res=res, site=site, p=0.8, src=src, label=site)])


def test_consensus_categories_and_fixed_carry_over(tmp_path):
    os.makedirs(tmp_path / "R1")
    sw = [_pk(1, (3, "H"), 4, "H"), _pk(2, (3, "H"), 5, "H"), _pk(3, (3, "H"), 6, "H"), _pk(4, (7, "H"), 8, "H"), _pk(5, (9, "H"), 2, "H")]
    ai = [_pk(1, (3, "H"), 4, "H"),                                             # the same: fixed
          _pk(2, (3, "H"), 7, "H"),                                             # another partner, both resonances the same in the two tables: ambiguous
          _pk(3, (3, "H"), 2, "H"),                                             # another partner, residue 2 has another amide in NOEmatch's table: set aside
          _pk(4, (8, "H"), 8, "H"),                                             # another strip: set aside
          _pk(5, (9, "H"), 2, "H", src="typical")]                              # NOEmatch's partner is not from its table: abstains
    r = _Run(tmp_path, ai)
    c = Consensus(r)
    c.ai_assigned = dict(rows=[dict(r_, H=(9.9 if r_["residue"] == 2 else r_["H"])) for r_ in r.s["assigned"]["rows"]], sidechain=None)
    res = dict(result=dict(peaks=sw))
    c.compare(res, "", None, str(tmp_path / "R1" / "proj"), 0.5)
    cat = {p["id"]: p["consensus"] for p in sw}
    assert cat == {1: "fixed", 2: "ambiguous", 3: "set aside", 4: "set aside", 5: "autoNOE only"}
    assert sw[1]["alt"] == dict(strip=[3, "H"], res=7, site="H") and sw[1]["amb_ai"]
    assert c.cat3["A-33:4"]["kind"] == "strip" and c.cat3["A-33:3"]["kind"] == "partner"
    assert json.load(open(tmp_path / "R1" / "consensus.json"))["counts"]["fixed"] == 1
    # the next round: autoNOE moved the fixed peak to another partner; the agreed one is put back first
    sw2 = [_pk(1, (3, "H"), 6, "H")]
    sw2[0]["candidates"].append(dict(res=4, site="H", p=0.1, src="assigned", label="H"))
    os.makedirs(tmp_path / "R2")
    c.compare(dict(result=dict(peaks=sw2)), "", None, str(tmp_path / "R2" / "proj"), 0.5)
    assert (sw2[0]["candidates"][0]["res"], sw2[0]["consensus"]) == (4, "fixed")
    # Screen: a flagged fixed NOE stays
    os.makedirs(tmp_path / "FINAL")
    kept = c.protect_fixed({"A-33:1", "A-33:9"}, ["A-33:1", "A-33:9"], str(tmp_path / "FINAL"))
    assert kept == {"A-33:9"} and json.load(open(tmp_path / "FINAL" / "noematch_fixed_flagged.json")) == ["A-33:1"]
    st = c.dump()
    c2 = Consensus(r)
    c2.load(st)
    assert c2.fixed == {"A-33:1": (4, "H")}                                    # the agreed partner


def test_resolve_ambiguous_by_the_r6_share(tmp_path):
    r = _Run(tmp_path, [])
    c = Consensus(r)
    P = [dict(job="A-33", id=1, strip=[3, "H"], candidates=[dict(res=4, site="H")], alt=dict(strip=[3, "H"], res=7, site="H"), amb_ai=True),
         dict(job="A-33", id=2, strip=[3, "H"], candidates=[dict(res=4, site="H")], alt=dict(strip=[3, "H"], res=7, site="H"), amb_ai=True)]
    S = {(3, "H"): [0], (4, "H"): [1], (7, "H"): [2]}
    near_autonoe = np.array([[[0, 0, 0], [2.5, 0, 0], [7.0, 0, 0]]] * 4, float)
    rs = [types.SimpleNamespace(id="A-33:1", b=[1, 2])]
    c.resolve_ambiguous(rs, near_autonoe, S, P[:1], str(tmp_path))
    assert rs[0].b == [1] and c.resolved == {"autoNOE": 1}
    near_ai = np.array([[[0, 0, 0], [7.0, 0, 0], [2.5, 0, 0]]] * 4, float)
    rs = [types.SimpleNamespace(id="A-33:2", b=[1, 2])]
    c.resolve_ambiguous(rs, near_ai, S, P[1:], str(tmp_path))
    assert rs[0].b == [2] and c.resolved == {"NOEmatch": 1}


def test_runner_hooks_off_by_default():
    import inspect
    from pheasant_nmr.structure.calc3d import runner as RN, service as S3
    src = inspect.getsource(RN.Run.final)
    assert "self.cons.protect_fixed" in src and "self.cons.resolve_ambiguous" in src and "self.cons.revisit" in src
    assert "self.cons = None" in inspect.getsource(RN.Run.__init__)
    assert "noematch" in inspect.getsource(S3.start) and 'bool(body.get("noematch"))' in inspect.getsource(S3.start)
    assert S3.method_of(dict(options=dict(noematch=True))) == "5a + NOEmatch" and S3.method_of(dict(options={})) == "5a"


@pytest.mark.skipif(not (os.path.isdir(ICV) and NM.models() and NM.torch_python()["ok"]), reason="needs the ICV68 data, the NOEmatch model and torch")
def test_whole_case_icv68(tmp_path):
    C = dict(name="icv68", out=str(tmp_path), seq="GSGNEKITIKVRNEKGEAFEIEVNLSETVGELKDKVSKKTGISKDDFYLKYKGKVLFDDKKLGDYGIKEGDTIEMVRRLKA", first=1, hsqc15=ICV + "/11", hsqc13=ICV + "/10",
             noesy15=[ICV + "/33"], noesy13=[ICV + "/36"], template=ICV + "/ICV68.pdb")
    env_py = None
    try:
        import openmm  # noqa: F401
        import pdbfixer  # noqa: F401
        env_py = sys.executable
    except ImportError:
        from pheasant_nmr.structure.calc3d import service as S3
        env_py = S3.environment()["python"]
    if env_py is None:
        pytest.skip("no Python with OpenMM / pdbfixer")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    r = NM.run_case(C, prep_python=env_py, log=lambda *a: None)
    s = r["summary"]
    assert s["amide"]["roots"] == 106 and s["amide"]["assigned"] >= 75 and s["CH"]["assigned"] >= 380
    assert os.path.isfile(r["nef"]) and sum(1 for l in open(r["nef"]) if l.startswith("      A ")) > 800


def test_union_adds_noematch_only_and_makes_differences_ambiguous(tmp_path):
    os.makedirs(tmp_path / "R1")
    un = dict(job="A-33", id=6, state="unassigned", strip=[2, "H"], candidates=[])
    sw = [_pk(1, (3, "H"), 4, "H"), _pk(4, (7, "H"), 8, "H"), un]
    ai = [_pk(1, (3, "H"), 4, "H"), _pk(4, (8, "H"), 9, "H"), _pk(6, (2, "H"), 5, "H")]
    r = _Run(tmp_path, ai)
    r.o["noematch_mode"] = "union"
    c = Consensus(r)
    c.mode = "union"
    c.ai_assigned = r.s["assigned"]
    res = dict(result=dict(peaks=sw))
    c.compare(res, "", None, str(tmp_path / "R1" / "proj"), 0.5)
    P = res["result"]["peaks"]
    assert P[0]["consensus"] == "fixed"
    assert P[1]["consensus"] == "ambiguous (resonance)" and P[1]["alt"] == dict(strip=[8, "H"], res=9, site="H")
    assert P[2]["consensus"] == "NOEmatch only" and P[2]["candidates"][0]["res"] == 5 and P[2]["state"] == "assigned"
    S = {(7, "H"): [0], (8, "H"): [1], (9, "H"): [2]}
    X = np.array([[[0, 0, 0], [20.0, 0, 0], [22.5, 0, 0]]] * 3, float)              # NOEmatch's strip 8H is 2.5 A from its partner 9H; 8H (autoNOE's partner) is far from 7H
    rs = [types.SimpleNamespace(id="A-33:4", a=[0, 1], b=[1, 2])]
    os.makedirs(tmp_path / "FINAL")
    c.resolve_ambiguous(rs, X, S, [P[1]], str(tmp_path / "FINAL"))
    assert (rs[0].a, rs[0].b, c.resolved) == ([1], [2], {"NOEmatch": 1})


def test_merge_tables_and_anchors(tmp_path):
    sw = dict(rows=[dict(residue=1, aa="A", N=120.0, H=8.0, p=0.95), dict(residue=2, aa="A", N=121.0, H=8.1, p=0.4)],
              sidechain=dict(rows=[dict(residue=1, carbon="CB", tag="", C=19.0, H=1.4, p=0.95), dict(residue=2, carbon="CB", tag="", C=19.5, H=1.3, p=0.5)]))
    nm = dict(rows=[dict(residue=1, aa="A", N=125.0, H=9.0, p=1.0), dict(residue=2, aa="A", N=122.0, H=8.3, p=1.0)],
              sidechain=dict(rows=[dict(residue=1, carbon="CB", tag="", C=20.0, H=1.5, p=1.0), dict(residue=2, carbon="CB", tag="", C=18.0, H=1.1, p=1.0)]))
    m = NM.merge_tables(sw, nm, 0.9)
    assert [r["N"] for r in m["rows"]] == [120.0, 122.0] and [r["C"] for r in m["sidechain"]["rows"]] == [19.0, 18.0]
    assert m["merged"] == dict(backbone_from_noematch=1, carbon_groups_from_noematch=1, p_min=0.9)
    np.savez(tmp_path / "c.npz", roots=np.array([[0, 120.1, 8.005], [0, 121.0, 8.1], [2, 19.05, 1.405]], np.float32), seq="AA",
             node_key=np.array(["1:H", "2:H", "1:MCB", "2:MCB"]))
    A = NM.anchors_from(str(tmp_path / "c.npz"), sw, 1, {}, 0.9)
    assert sorted(A) == [[0, 0], [2, 2]]                                         # residue 2 (p 0.4) is not an anchor


def test_t1_ridge_of_13c_hsqc():
    from pheasant_nmr.autoassign.tocsy_pick import t1_ridge
    C = np.array([20.0, 23.0, 20.3, 40.0, 23.0])
    H = np.array([0.80, 0.805, 0.80, 0.80, 1.20])
    I = np.array([100.0, 5.0, 5.0, 50.0, 1.0])
    r = t1_ridge(C, H, I)
    assert r.tolist() == [False, True, False, False, False]                     # 20.3: too close (a satellite / the same peak); 40.0: too far and not weak; 1.20: other 1H
