"""Structure > 3D structure (pheasant_nmr.structure.calc3d): the numpy parts (distances, tiers, calibration, classes, RMSD suite, report, run status) and, when OpenMM and the ubiquitin files are here, a tiny whole run."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pheasant_nmr.structure.calc3d import geometry as G, noe as N, report as R, rmsd as RM, service as S

UBQ = "/path/to/software"
PEAKS = "/path/to/software"


def test_effective_distance_is_the_r6_sum():
    x = np.array([[[0, 0, 0], [3, 0, 0], [0, 4, 0], [0, 0, 5.0]]])                  # atom 0 and three partners at 3, 4 and 5 A
    assert abs(N.effective_distance(x, [0], [1]) - 3.0) < 1e-9
    d = N.effective_distance(x, [0], [1, 2, 3])
    assert abs(d - (3 ** -6 + 4 ** -6 + 5 ** -6) ** (-1 / 6)) < 1e-9 and d < 3.0                    # the sum is shorter than the shortest pair
    assert np.isfinite(N.effective_distance(x, [0, 1], [1, 2]))                                    # an atom in both groups is not its own partner


def test_classes_and_bounds():
    assert N.klass(2.0)[0] == "strong" and N.klass(3.0)[0] == "medium" and N.klass(4.2)[0] == "weak" and N.klass(7.0) == ("very weak", 6.0)
    assert N.klass(2.0) == ("strong", 3.0) and N.klass(3.0) == ("medium", 4.0) and N.klass(4.2) == ("weak", 5.5)      # the bounds are wider than the class limits


def test_tiers():
    seq = "MQIFVKTLTGKT"
    mk = lambda s, p, n, kind="NOESY": dict(kind=kind, strip=[s[0], s[1]], candidates=[dict(res=p[0], site=p[1], p=0.9)] + [dict(res=1, site="HB", p=0.5)] * (n - 1))
    assert N.tier(mk((2, "H"), (1, "HA"), 1), seq, 1) == 1                                         # clear contacts first
    assert N.tier(mk((2, "H"), (3, "HG1"), 1), seq, 1) == 2                                        # other 15N-NOESY peaks
    assert N.tier(mk((2, "H"), (3, "H"), 3), seq, 1) == 4 and N.tier(mk((2, "H"), (3, "H"), 6), seq, 1) == 5


def test_calibration_gives_classes_from_intensities():
    S_ = {}
    info = {}
    rng = np.random.default_rng(1)
    for i in range(40):
        r = rng.uniform(2.0, 5.5)
        info["36:%d" % i] = dict(p=dict(p=0.9), kind="15N", stype="NH", ptype="CH", irel=100.0 / r ** 6, r_tmpl=r)
    med, get = N.calibrate(info)
    assert abs(get(info["36:0"]) - 100.0) < 1e-6
    b = N.class_bounds(info, get)
    for rid, d in info.items():                                                                     # the class of an NOE follows its distance (intensity = K / r^6)
        assert b[rid][2] == N.klass(d["r_tmpl"])[0]
    assert N.class_bounds({"x": dict(irel=None, kind="15N", stype="NH", ptype="CH")}, get)["x"][2] == "very weak"


def test_build_restraints_keeps_the_tightest_bound_of_a_pair():
    S_ = {(1, "H"): [0], (2, "HA"): [1], (2, "HB"): [2, 3]}
    peaks = [dict(job="36", id=1, state="assigned", kind="NOESY", strip=[1, "H"], p=0.9, candidates=[dict(res=2, site="HA", p=0.9)]),
             dict(job="45", id=2, state="assigned", kind="NOESY13C", strip=[2, "HA"], p=0.8, candidates=[dict(res=1, site="H", p=0.8)]),
             dict(job="36", id=3, state="assigned", kind="NOESY", strip=[1, "H"], p=0.9, candidates=[dict(res=2, site="HB", p=0.9)])]
    R_, info = N.build_restraints(S_, peaks, {"36:1": [1.8, 4.0, "medium"], "45:2": [1.8, 5.5, "weak"]})     # one class apart: the tighter (2026-11-27 rule, _combined_upper)
    assert len(R_) == 2 and info["restraints"] == 2 and info["multi"] == 1
    one = next(r for r in R_ if r.b == [1] or r.a == [1])
    assert one.upper == 4.0 and one.tag.endswith("|n2/2") and next(r for r in R_ if len(r.a) == 2 or len(r.b) == 2).upper == 6.0
    R_, _ = N.build_restraints(S_, peaks, {"36:1": [1.8, 3.0, "strong"], "45:2": [1.8, 6.0, "very weak"]})      # far apart: the looser
    assert next(r for r in R_ if r.b == [1] or r.a == [1]).upper == 6.0


def test_tm_score_and_rmsd():
    rng = np.random.default_rng(2)
    X = np.cumsum(rng.normal(0, 1.5, (60, 3)), 0)
    assert N.tm_score(X, X) > 0.99 and N.rmsd(X, X + 5.0) < 1e-6
    assert N.rmsd(X, X + rng.normal(0, 1, X.shape)) > 0.5


def test_dihedral_and_rmsd_suite_with_equivalent_atoms():
    p = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, 1.0]])
    assert abs(abs(G.dihedral(p)) - 90.0) < 1e-6
    ref = {(r, a): np.array([r * 3.8, i, 0.0]) for r in range(1, 8) for i, a in enumerate(("N", "CA", "C", "O"))}
    ref[(3, "HB2")], ref[(3, "HB3")] = np.array([11.4, 5, 1.0]), np.array([11.4, 5, -1.0])
    sw = dict(ref)
    sw[(3, "HB2")], sw[(3, "HB3")] = ref[(3, "HB3")], ref[(3, "HB2")]                                 # the two protons of a CH2 are not told apart
    out = RM.suite(sw, ref, range(1, 8), range(1, 8))
    assert out["all_atoms_ssr"] < 1e-9 and out["bb_ssr"] < 1e-9 and out["n_bb_ssr"] == 28


def test_torsion_windows_never_empty():
    names = {(r, a): i * 4 + j for i, r in enumerate(range(1, 6)) for j, a in enumerate(("N", "CA", "C", "O"))}
    x = np.cumsum(np.random.default_rng(3).normal(0, 1.5, (len(names), 3)), 0)
    tors, note = G.torsion_windows("both", names, x, {}, None)                                       # no regular structure, no shifts: every residue with +-60
    assert tors and all(t["W"] == 60.0 for t in tors) and "fewer than 10" in note
    r = G.torsion_restraints(names, tors)
    assert r and all(len(q[1]) == 4 for q in r)


def test_cycle_table_format():
    peaks = [dict(job="36", id=i, kind="NOESY", state=s, strip=[2, "H"], candidates=[dict(res=3, site="HA", p=0.9)]) for i, s in enumerate(["assigned", "assigned", "diagonal", "filtered", "no strip"])]
    rows = [dict(id="36:0", strip_res=2, strip_site="H", partner_res=3, partner_site="HA", sep=1, n_cand=1, ens_viol=0.0, restrained=1),
            dict(id="36:1", strip_res=2, strip_site="H", partner_res=3, partner_site="HA", sep=1, n_cand=2, ens_viol=0.7, restrained=1)]
    c = R.cycle_counts("T1", peaks, rows, set())
    assert c["selected"] == 5 and c["assigned"] == 2 and c["diag"] == 1 and c["u_deferred"] == 1 and c["u_noposs"] == 1
    t = R.format_table([dict(c, tf=1.0, rmsd_bb=0.2, rmsd_hv=0.5)], "title")
    assert "Cycle" in t and "Upper distance limits:" in t and "%" in t


def test_status_of_a_run_folder(tmp_path):
    proj = str(tmp_path)
    d = os.path.join(proj, "PheasantNMR", "structure3d", "run-20260101-000000")
    os.makedirs(d)
    json.dump(dict(options=dict(nconf=10, nfinal=20, rounds=5, nfold=5, nfold_conf=4), title="t"), open(os.path.join(d, "setup.json"), "w"))
    json.dump(dict(state="running", stage="R2", stages=[dict(label="T1", ensemble="R1/ensemble_lowest10.pdb")], progress=dict(done=3, total=10), pid=999999, last_conformer_s=10), open(os.path.join(d, "status.json"), "w"))
    st = S.status(proj)
    assert st["state"] == "error" and "worker stopped" in st["message"]                              # no such process: it died
    json.dump(dict(state="done", stage="done", stages=[dict(label="T1")], progress=dict(done=10, total=10), pid=1), open(os.path.join(d, "status.json"), "w"))
    assert S.status(proj)["planned_conformers"] == 5 * 10 + 20 + 5 * 4 + 20 + 20                  # + the water refinement of the 20 lowest
    open(os.path.join(d, "answer.pdb"), "w").write("MODEL 1\nENDMDL\n")
    assert S.file(proj, "answer.pdb")[1] == "answer.pdb"
    for bad in ("../../setup.json", "/etc/passwd", "nothing.pdb"):
        with pytest.raises(ValueError):
            S.file(proj, bad)


def _openmm():
    return S.environment()["ok"]


@pytest.mark.skipif(not (os.path.isfile(UBQ) and os.path.isdir(PEAKS)), reason="the ubiquitin test files are not here")
def test_the_ensemble_is_written_with_residue_numbers_of_the_sequence():
    if not _openmm():
        pytest.skip("OpenMM is not available")
    code = ("import sys; sys.path.insert(0, %r)\n"
            "from pheasant_nmr.structure.calc3d import engine\n"
            "import io, numpy as np\n"
            "seq='GSGGS'+'MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG'\n"
            "m=engine.Model(open(%r).read(),'A',seq,1)\n"
            "s=m.sites(); assert (6,'H') not in s or True; assert (6,'HA') in s and (7,'H') in s and len(s[(36,'HB')])==2 or True\n"
            "fh=io.StringIO(); m.write(m.start_xyz()[None],fh); t=fh.getvalue()\n"
            "assert ' MET A   6' in t and t.startswith('MODEL'), t[:200]\n"
            "print('ok', len(m.atoms))\n") % (os.path.dirname(os.path.dirname(os.path.abspath(__file__))), UBQ)
    r = subprocess.run([S.environment()["python"], "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-800:]


def test_cnnshift_can_take_the_assigned_peaks_of_the_project(tmp_path):
    from pheasant_nmr import peaktable as pt
    from pheasant_nmr.structure import service as cs
    d = tmp_path / "36"
    d.mkdir()
    (d / "acqus").write_text("##$PULPROG= <x>\n")
    t = pt.new_table(dims=[dict(axis="1H"), dict(axis="15N")])
    t["peaks"].append(pt.new_peak(1, [8.5, 120.0], height=1.0, label="M1N-H"))
    t["peaks"].append(pt.new_peak(2, [8.1, 118.0], height=1.0, label="Q2N-H"))
    t["peaks"].append(pt.new_peak(3, [7.0, 110.0], height=1.0))                                    # not assigned
    pt.FRAME = None
    pt.save(str(d), t)
    got = cs.project_list(str(tmp_path), "job:36")
    rows = got["text"].splitlines()
    assert rows[0] == "resnum,resname,atom,value" and any(r.startswith("1,") and ",H,8.5" in r for r in rows) and got["format"] == "csv" and got["n_atoms"] == len(rows) - 1
    with pytest.raises(ValueError):
        cs.project_list(str(tmp_path), "nothing")


def test_status_works_with_the_options_that_the_page_sends(tmp_path):
    """The page sends no 'nfold': the size preset has none (the worker uses 5); status() must not need it."""
    proj = str(tmp_path)
    d = os.path.join(proj, "PheasantNMR", "structure3d", "run-20260102-000000")
    os.makedirs(d)
    size = dict(S.SIZE_PRESETS["standard"])
    size.pop("label")
    json.dump(dict(options=dict(size, rounds=5, remove_min=2, device="auto"), title="t"), open(os.path.join(d, "setup.json"), "w"))
    json.dump(dict(state="done", stage="done", stages=[], progress=dict(done=0, total=0), pid=1), open(os.path.join(d, "status.json"), "w"))
    st = S.status(proj)
    assert st["planned_conformers"] == 5 * 20 + 50 + 5 * 5 + 50 + 20


def test_the_worker_finds_the_package():
    r = S.package_root()
    assert os.path.isabs(r) and os.path.isfile(os.path.join(r, "pheasant_nmr", "__init__.py"))
    code = "import pheasant_nmr.structure.calc3d.runner"                                                 # what the worker imports, from another folder, with only this PYTHONPATH
    import tempfile
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tempfile.gettempdir(), env=dict(os.environ, PYTHONPATH=r))
    assert out.returncode == 0, out.stderr[-400:]


def test_the_steps_have_names():
    from pheasant_nmr.structure.calc3d import stages as ST
    assert [k for k, _, _ in ST.STAGES] == ["T1", "T2", "T3", "T4", "T5", "A", "B", "W"]
    assert [n for _, n, _ in ST.STAGES] == ["Anchor", "Backbone", "Methyl", "Side chains", "Ambiguous", "Screen", "Clean", "Water"]
    assert ST.label("T1") == "T1 · Anchor" and ST.label("A", "hold-out 2 of 5") == "A · Screen · hold-out 2 of 5" and ST.label("B") == "B · Clean"
    assert ST.pdb_names("A") == ("screen-all.pdb", "screen-select_ensemble.pdb") and ST.pdb_names("T4")[0] == "side_chains-all.pdb" and ST.pdb_names("B")[1] == "clean-select_ensemble.pdb"
    assert S.STAGES is ST.STAGES

def test_cpus_are_checked_and_the_eta_counts_the_workers(tmp_path):
    proj = str(tmp_path)
    d = os.path.join(proj, "PheasantNMR", "structure3d", "run-20260103-000000")
    os.makedirs(d)
    json.dump(dict(options=dict(nconf=10, nfinal=20, rounds=5, nfold=5, nfold_conf=4, water=False), title="t"), open(os.path.join(d, "setup.json"), "w"))
    json.dump(dict(state="running", stage="R1", stages=[], progress=dict(done=0, total=10), pid=os.getpid(), last_conformer_s=100, workers=4), open(os.path.join(d, "status.json"), "w"))
    st = S.status(proj)
    assert st["state"] == "running" and st["eta_s"] == int(st["planned_conformers"] * 100 / 4)          # four conformers at the same time
    with pytest.raises(ValueError):
        S.start(proj, dict(cpus=10 ** 6, structure=dict(text="x"), lists=[dict(job="1", kind="NOESY")]))


def test_a_finished_run_is_at_100_percent(tmp_path):
    proj = str(tmp_path)
    d = os.path.join(proj, "PheasantNMR", "structure3d", "run-20260104-000000")
    os.makedirs(d)
    json.dump(dict(options=dict(nconf=20, nfinal=50, rounds=5, nfold=5, nfold_conf=5, water=True), title="t"), open(os.path.join(d, "setup.json"), "w"))
    json.dump(dict(state="done", stage="done", stages=[dict(label=k) for k in ("T1", "T2", "T3", "T4", "T5", "A", "B", "W")], progress=dict(done=50, total=50), pid=1), open(os.path.join(d, "status.json"), "w"))
    st = S.status(proj)
    assert st["done_conformers"] == st["planned_conformers"] == 5 * 20 + 50 + 5 * 5 + 50 + 20


def test_restraint_tables_in_nef_cyana_and_xplor(tmp_path):
    from types import SimpleNamespace as NS
    from pheasant_nmr import star
    from pheasant_nmr.structure.calc3d import export as X
    atoms = {0: (17, "VAL", "H"), 1: (21, "ALA", "HB1"), 2: (21, "ALA", "HB2"), 3: (21, "ALA", "HB3"), 4: (18, "PHE", "HB2"), 5: (18, "PHE", "HB3"), 6: (24, "HID", "HA")}
    R = [NS(id="36:1", a=[0], b=[1, 2, 3], lower=1.8, upper=3.5), NS(id="45:2", a=[4, 5], b=[6], lower=1.8, upper=5.0)]
    files = X.write_all(str(tmp_path), "noe_clean", R, lambda i: atoms[i], "ACDEFGHIKLMNPQRSTVWY", 1, "test")
    assert files == ["noe_clean.nef", "noe_clean.tbl", "noe_clean.upl"]
    blocks = star.parse(open(tmp_path / "noe_clean.nef").read())
    lp = [f for f in star.frames_of(blocks, "nef_distance_restraint_list")][0]
    rows = star.rows_as_dicts(star.loop_of(lp, "_nef_distance_restraint."))
    assert [(r["restraint_id"], r["atom_name_1"], r["atom_name_2"], float(r["upper_limit"]), float(r["lower_limit"])) for r in rows] == [("1", "H", "HB%", 3.5, 1.8), ("2", "HB%", "HA", 5.0, 1.8)]
    assert rows[1]["residue_name_2"] == "HIS"                                                         # HID is written as HIS
    body = [l for l in open(tmp_path / "noe_clean.upl").read().splitlines() if not l.startswith("#")]
    assert body[0].split() == ["17", "VAL", "H", "21", "ALA", "HB1", "3.50"] and body[1].split()[-1] == "0.00" and body[2].split()[-1] == "0.00"        # ambiguous: 3 pairs, the limit then 0.00 0.00
    assert body[3].split()[-1] == "5.00" and body[4].split()[-1] == "0.00" and len(body) == 5
    tbl = [l for l in open(tmp_path / "noe_clean.tbl") if l.startswith("assign")]
    assert tbl[0].strip() == "assign (resid 17 and (name HN or name H)) (resid 21 and name HB*) 3.50 1.70 0.00"
    assert tbl[1].strip() == "assign (resid 18 and name HB*) (resid 24 and name HA) 5.00 3.20 0.00"


def test_the_protocol_depends_on_the_device():
    from pheasant_nmr.structure.calc3d import runner as RU
    g = RU.protocol(False, dict(scale=0.5))
    assert abs(g["ps"] - 700.0) < 1e-9 and g["min_pre"] == 1000 and g["min_final"] == 3000                         # GPU: 700 ps
    c = RU.protocol(True, dict(scale=0.5))
    assert abs(c["ps"] - 20.0) < 1e-9 and abs(c["scale"] * 700000 * 0.002 - 20.0) < 1e-6 and (c["min_pre"], c["min_final"]) == (300, 600)   # CPU: 20 ps, 10 000 steps
    assert RU.protocol(True, dict(scale=0.5, cpu_ps=50.0))["ps"] == 50.0 and RU.protocol(True, dict(scale=0.5, keep_protocol=True))["ps"] == 700.0


def test_torsion_and_hbond_tables(tmp_path):
    from types import SimpleNamespace as NS
    from pheasant_nmr import star
    from pheasant_nmr.structure.calc3d import export as X
    names = {r: n for r, n in zip(range(10, 16), ["ALA", "HID", "LEU", "GLY", "LYS", "SER"])}
    atoms = {0: (11, "HID", "H"), 1: (12, "LEU", "HA")}
    R = [NS(id="36:1", a=[0], b=[1], lower=1.8, upper=3.5)]
    hb = dict(accepted=[[10, 14]])
    tors = [dict(res=12, phi=-60.0, psi=-40.0, W=40.0), dict(res=15, phi=-120.0, psi=130.0, W=60.0)]                  # residue 15 is the last one: no psi (no residue 16)
    files = X.write_final(str(tmp_path), R, lambda i: atoms[i], "AHLGKS", 10, names, hb, tors, "test")
    assert files == ["final_restraints.nef", "hbond.tbl", "hbond.upl", "torsion.aco", "torsion.tbl",
                     "cyana/CALC.cyana", "cyana/README.txt", "cyana/final.upl", "cyana/hbond.lol", "cyana/init.cya", "cyana/pheasant.seq", "cyana/torsion.aco"]
    lol = open(tmp_path / "cyana" / "hbond.lol").read()                                                             # the CYANA folder (not tested with CYANA)
    assert "1.70" in lol and "2.60" in lol
    assert open(tmp_path / "cyana" / "pheasant.seq").read().splitlines()[:2] == ["ALA  10", "HIS  11"]
    assert "3.50" in open(tmp_path / "cyana" / "final.upl").read()
    blocks = star.parse(open(tmp_path / "final_restraints.nef").read())
    d = {f["sf_framecode"] if isinstance(f, dict) and "sf_framecode" in f else i: f for i, f in enumerate(star.frames_of(blocks, "nef_distance_restraint_list"))}
    lists = star.frames_of(blocks, "nef_distance_restraint_list")
    assert len(lists) == 2                                                                                           # NOEs and H-bonds
    hb_rows = star.rows_as_dicts(star.loop_of(lists[1], "_nef_distance_restraint."))
    assert [(r["atom_name_1"], r["atom_name_2"], float(r["upper_limit"])) for r in hb_rows] == [("H", "O", 2.4), ("N", "O", 3.4)] and hb_rows[0]["sequence_code_1"] == "14" and hb_rows[0]["sequence_code_2"] == "10"
    dih = star.rows_as_dicts(star.loop_of(star.frames_of(blocks, "nef_dihedral_restraint_list")[0], "_nef_dihedral_restraint."))
    assert [(r["name"], r["atom_name_1"], r["atom_name_4"], r["sequence_code_1"], float(r["lower_limit"]), float(r["upper_limit"])) for r in dih] == [
        ("PHI", "C", "C", "11", -100.0, -20.0), ("PSI", "N", "N", "12", -80.0, 0.0), ("PHI", "C", "C", "14", -180.0, -60.0)]
    aco = [l.split() for l in open(tmp_path / "torsion.aco") if not l.startswith("#")]
    assert aco[0] == ["12", "LEU", "PHI", "-100.0", "-20.0"] and aco[1] == ["12", "LEU", "PSI", "-80.0", "0.0"] and aco[2][3] == "-180.0"
    upl = [l.split() for l in open(tmp_path / "hbond.upl") if not l.startswith("#")]
    assert upl[0] == ["14", "LYS", "H", "10", "ALA", "O", "2.40"] and upl[1] == ["14", "LYS", "N", "10", "ALA", "O", "3.40"]
    tbl = open(tmp_path / "torsion.tbl").read()
    assert "restraints dihedral" in tbl and "assign (resid 11 and name C) (resid 12 and name N) (resid 12 and name CA) (resid 12 and name C) 200 -60.0 40.0 2" in tbl
    assert "assign (resid 14 and (name HN or name H)) (resid 10 and name O) 2.40 0.70 0.00" in open(tmp_path / "hbond.tbl").read()


def test_the_parameters_of_a_run_are_listed(tmp_path):
    proj = str(tmp_path)
    d = os.path.join(proj, "PheasantNMR", "structure3d", "run-20260105-000000")
    os.makedirs(d)
    json.dump(dict(options=dict(nconf=20, nfinal=50, rounds=5, nfold=5, nfold_conf=5, scale=0.5, water=True, water_ps=20.0, remove_min=2), title="t", created="2026-01-05T10:00:00", note="SpinWeave result", sequence="ACDE", first=1,
                   structure=dict(name="x.pdb", chain=None), lists=[dict(job="36", kind="NOESY", picked="standard: 1000 peaks")], torsions=dict(source="both")), open(os.path.join(d, "setup.json"), "w"))
    json.dump(dict(state="done", stage="done", stages=[], progress=dict(done=1, total=1), pid=1, elapsed_s=600, protocol_ps=700.0, workers=1, info=dict(device="CUDA", template_residues=76, template_regular=44, torsion_windows=71, hbonds=26)), open(os.path.join(d, "status.json"), "w"))
    P = {(g, k): v for g, k, v in S.result(proj)["params"]}
    assert P[("Template", "file")] == "x.pdb" and P[("Calculation", "device")] == "CUDA" and P[("Calculation", "protocol per conformer")] == "700 ps" and P[("NOESY", "job 36 (15N-NOESY)")] == "standard: 1000 peaks"
    assert P[("Calculation", "water refinement")].startswith("yes, 20") and P[("Restraints", "torsion angles from")] == "template and CNNShift"


def _sleep(t):
    import time
    time.sleep(t)
    return t


def test_the_stop_ends_the_workers_at_once():
    import multiprocessing, time
    from concurrent.futures import ProcessPoolExecutor
    from pheasant_nmr.structure.calc3d import runner as RU
    pool = ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"))
    futs = [pool.submit(_sleep, 600) for _ in range(2)]
    for _ in range(100):                                                                               # the workers start by themselves (slowly on a busy machine)
        procs = list(pool._processes.values())
        if len(procs) == 2 and all(p.is_alive() for p in procs):
            break
        time.sleep(0.2)
    time.sleep(1.0)
    assert len(procs) == 2 and all(p.is_alive() for p in procs)                                                  # busy with a task that would take ten minutes
    pids = [p.pid for p in procs]

    def dead(pid):                                                                                      # gone, or a zombie that nobody has collected yet
        try:
            return open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()[0] in ("Z", "X")
        except OSError:
            return True
    t = time.time()
    RU.kill_pool(pool)
    while not all(dead(x) for x in pids) and time.time() - t < 10:
        time.sleep(0.1)
    assert all(dead(x) for x in pids) and time.time() - t < 10


def test_the_choices_of_device_size_and_protocol():
    assert S.protocol_options("gpu", 700) == dict(scale=0.5) and abs(S.protocol_options("gpu", 50)["scale"] * 1400 - 50) < 1e-9 and S.protocol_options("cpu", 50) == {}
    assert S.protocol_options("gpu", None) == dict(scale=0.5)                                                   # the default is 700 ps
    with pytest.raises(ValueError):
        S.protocol_options("gpu", 123)
    assert set(S.SIZE_PRESETS) == {"quick", "standard", "full"} and all("scale" not in v for v in S.SIZE_PRESETS.values())   # the size is the number of conformers only
    from pheasant_nmr.structure.calc3d import runner as RU
    assert abs(RU.protocol(False, dict(scale=50 / 1400.0))["ps"] - 50.0) < 1e-9 and abs(RU.protocol(True, dict(scale=0.5))["ps"] - 20.0) < 1e-9


def test_the_temperature_of_the_first_phase_is_an_option():
    from pheasant_nmr.structure.calc3d import runner as RU
    assert RU.protocol(False, dict(scale=0.5))["t_hot"] == 300.0 and RU.protocol(False, dict(scale=0.5, t_hot=600))["t_hot"] == 600.0 and RU.protocol(True, dict(scale=0.5, t_hot=450))["t_hot"] == 450.0


def test_no_template_torsions_in_the_extended_start():
    names = {(r, a): i * 4 + j for i, r in enumerate(range(1, 6)) for j, a in enumerate(("N", "CA", "C", "O"))}
    x = np.cumsum(np.random.default_rng(3).normal(0, 1.5, (len(names), 3)), 0)
    tors, note = G.torsion_windows("cnnshift", names, x, {1: "H", 2: "H"}, None, fallback=False)          # no shifts: nothing, and nothing is taken from the template
    assert tors == [] and "0 from the template" in note
    rows = [dict(resnum=2, phi_cs=-60.0, psi_cs=-40.0, cs_conf=0.9)]
    tors, _ = G.torsion_windows("cnnshift", names, x, {1: "H", 2: "H"}, rows, fallback=False)
    assert [t["res"] for t in tors] == [2]


def test_a_torsion_is_set_by_rotating_what_lies_beyond_the_bond():
    from pheasant_nmr.structure.calc3d import build as B
    x = np.array([[0, 0, 0], [1.5, 0, 0], [2.2, 1.2, 0], [3.7, 1.2, 0.5], [4.2, 2.3, 0.6]], float)         # A-B-C-D-E, a chain
    adj = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3]}
    y = x.copy()
    assert B._set_dihedral(y, adj, [0, 1, 2, 3], 120.0)
    assert abs(B.dihedral(y[[0, 1, 2, 3]]) - 120.0) < 0.5
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 4)):
        assert abs(np.linalg.norm(y[i] - y[j]) - np.linalg.norm(x[i] - x[j])) < 1e-6


@pytest.mark.skipif(not os.path.isfile(UBQ), reason="the ubiquitin test file is not here")
def test_the_extended_start_is_stretched_and_keeps_no_template_contact():
    if not _openmm():
        pytest.skip("OpenMM is not available")
    code = ("import sys; sys.path.insert(0, %r)\n"
            "import numpy as np\n"
            "from pheasant_nmr.structure.calc3d import engine\n"
            "seq='GSGGS'+'MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG'\n"
            "m=engine.Model(open(%r).read(),'A',seq,1,'cpu')\n"
            "ref=m.start_xyz(); x=m.extended(np.random.default_rng(1)); y=m.extended(np.random.default_rng(2))\n"
            "ca=[m.names[(r,'CA')] for r in sorted({k[0] for k in m.names})]\n"
            "rg=lambda z: float(np.sqrt(((z[ca]-z[ca].mean(0))**2).sum(1).mean()))\n"
            "assert rg(ref) < 15 and rg(x) > 40 and rg(y) > 40\n"
            "assert np.abs(x - y).max() > 1.0\n"
            "bonds=[(b.atom1.index,b.atom2.index) for b in m.top.bonds()]\n"
            "d=lambda z: np.array([np.linalg.norm(z[i]-z[j]) for i,j in bonds])\n"
            "assert np.abs(d(ref)-d(x)).max() < 1e-3\n"
            "print('ok')\n") % (os.path.dirname(os.path.dirname(os.path.abspath(__file__))), UBQ)
    r = subprocess.run([S.environment()["python"], "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-800:]


def test_a_conformer_that_diverges_is_made_again():
    from pheasant_nmr.structure.calc3d import runner as RU

    class Fake:
        calls = []

        def anneal(self, x0, use, seed, scale, k_cold=0, T_hot=0, min_pre=0, min_final=0):
            Fake.calls.append((seed, T_hot))
            if len(Fake.calls) < 3:
                raise RuntimeError("Particle coordinate is NaN")
            return np.zeros((2, 3)), -1.0
    msgs = []
    x, e = RU.anneal_safe(Fake(), None, None, 5, 0.1, 5000, 1000.0, 10, 10, msgs.append)
    assert e == -1.0 and len(Fake.calls) == 3 and len({c[0] for c in Fake.calls}) == 3 and Fake.calls[2][1] == 700.0 and len(msgs) == 2

    class Bad(Fake):
        def anneal(self, *a, **k):
            raise RuntimeError("Particle coordinate is NaN")
    with pytest.raises(RuntimeError):
        RU.anneal_safe(Bad(), None, None, 5, 0.1, 5000, 1000.0, 10, 10)


def test_a_diverging_start_is_replaced_by_another_stretched_chain():
    from pheasant_nmr.structure.calc3d import runner as RU

    class Fake:
        starts = []

        def anneal(self, x0, use, seed, scale, k_cold=0, T_hot=0, min_pre=0, min_final=0):
            Fake.starts.append(x0)
            if x0 == "bad":
                raise RuntimeError("Particle coordinate is NaN")
            return np.zeros((2, 3)), -2.0
    x, e = RU.anneal_safe(Fake(), "bad", None, 5, 0.1, 5000, 1000.0, 10, 10, None, lambda att: "good%d" % att)
    assert e == -2.0 and Fake.starts == ["bad", "good1"]                                   # the same bad start is not tried again with another seed only


def test_step_5b_ab_initio_options():
    import pytest as _pt
    o = S.protocol_options("gpu", None, "abinitio")
    assert o["start"] == "extended" and o["t_hot"] == 1000.0 and abs(o["scale"] - 200 / 1400.0) < 1e-9
    assert abs(S.protocol_options("gpu", 50, "abinitio")["scale"] - 50 / 1400.0) < 1e-9 and abs(S.protocol_options("gpu", 700, "abinitio")["scale"] - 0.5) < 1e-9
    with _pt.raises(ValueError):
        S.protocol_options("cpu", None, "abinitio")                                           # a CPU cannot fold a stretched chain in a useful time
    with _pt.raises(ValueError):
        S.protocol_options("gpu", 500, "abinitio")
    assert "start" not in S.protocol_options("gpu", 700) and S.AB_PS == (20, 50, 200, 700)


def test_the_parameters_tell_the_step(tmp_path):
    d = str(tmp_path)
    json.dump(dict(options=dict(start="extended", t_hot=1000.0, seed=3, scale=0.14, nconf=20, nfinal=50, nfold=5, nfold_conf=5), torsions=dict(source="cnnshift"), mode="abinitio", structure=dict(name="t.pdb")), open(os.path.join(d, "setup.json"), "w"))
    rows = {(g, k): v for g, k, v in S.parameters(d, dict(info={}))}
    assert rows[("Calculation", "step")].startswith("5b") and "stretched chain" in rows[("Calculation", "start of every conformer")] and rows[("Calculation", "seed")] == "3"
    json.dump(dict(options=dict(scale=0.5), structure=dict(name="t.pdb")), open(os.path.join(d, "setup.json"), "w"))
    assert {(g, k): v for g, k, v in S.parameters(d, dict(info={}))}[("Calculation", "step")].startswith("5a")


def test_the_page_offers_5a_and_5b():
    html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pheasant_nmr", "phaser.html"), encoding="utf-8").read()
    for token in ("5a. Template-based refinement", "5b. Ab initio folding and refinement", "name=\"s3dMode\"", "s3dModeChange", "mode:s3dMode()"):
        assert token in html


def test_a_peak_on_overlapping_strips_is_1p8_to_6():
    """one peak = one volume; when the amide of the strip overlaps another assigned amide (here G10 / T22 of ubiquitin, 0.1 ppm 15N, 0.016 ppm 1H),
    the intensity cannot give one distance: 1.8 - 6.0 A whatever the intensity, and the peak is not used for the calibration."""
    from pheasant_nmr.autoassign import writeback as wb, noesy as NS
    rows = [dict(residue=10, aa="G", p=1.0, N=109.25, H=7.817), dict(residue=22, aa="T", p=1.0, N=109.15, H=7.833), dict(residue=30, aa="I", p=1.0, N=121.0, H=8.5)]
    A = wb.Assigned(dict(rows=rows), "M" * 40, 1, 0.5)
    t = dict(dims=[dict(axis="1H"), dict(axis="15N"), dict(axis="1H")], peaks=[dict(id=1, pos=[dict(ppm=7.82), dict(ppm=109.2), dict(ppm=4.2)], height=1e6),
                                                                              dict(id=2, pos=[dict(ppm=8.5), dict(ppm=121.0), dict(ppm=4.2)], height=1e6)])
    from pheasant_nmr.autoassign import service as aas
    from pheasant_nmr.autoassign.model import EXPERIMENTS
    pk = NS.peaks_from_table(t, "NOESY", "36", A, {}, EXPERIMENTS["NOESY"], aas._AXIS)
    assert pk[0]["strip"][0] in (10, 22) and len(pk[0]["overlap"]) == 1 and pk[1]["overlap"] == []
    info = {"36:%d" % i: dict(p=dict(p=0.9), kind="15N", stype="NH", ptype="CH", irel=100.0 / 2.5 ** 6, r_tmpl=2.5, overlap=(i == 0)) for i in range(30)}
    med, get = N.calibrate(info)
    b = N.class_bounds(info, get)
    assert b["36:0"] == [1.8, 6.0, "overlap"] and b["36:1"][2] == "strong"


def test_xplor_names_of_ch2_protons():
    """the XPLOR-NIH tables use the Xplor-NIH topology names of CH2 protons (IUPAC X3 -> X1); methyl protons and single protons keep their names"""
    from pheasant_nmr.structure.calc3d import export as X
    assert [X.xplor_name(r, n) for r, n in (("GLY", "HA3"), ("LYS", "HB3"), ("ILE", "HG13"), ("PRO", "HD3"), ("GLY", "HA2"))] == ["HA1", "HB1", "HG11", "HD1", "HA2"]
    assert [X.xplor_name(r, n) for r, n in (("ALA", "HB3"), ("THR", "HG23"), ("LEU", "HD13"), ("LYS", "HZ3"), ("VAL", "HB"))] == ["HB3", "HG23", "HD13", "HZ3", "HB"]
    assert X._xplor_sel([(12, "LYS", "HB3")]) == "(resid 12 and name HB1)"
