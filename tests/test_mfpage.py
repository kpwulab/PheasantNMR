"""Analysis > ModelFree page side (mfpage.py): sources from autoRelax runs (this and other projects), a run in the background, saved runs,
report, file names checked. Synthetic data from the model-free equations (isotropic, no structure)."""
import json
import os
import time

import pytest

from pheasant_nmr import mfpage as MFP
from pheasant_nmr import modelfree as MF


def _rx_run(project, name, field, tm=6e-9):
    P = MF.Physics(field)
    rows = []
    for n, (S2, te) in enumerate(((0.85, 30e-12), (0.8, 50e-12), (0.88, 20e-12), (0.6, 400e-12), (0.82, 40e-12), (0.86, 25e-12), (0.84, 35e-12), (0.87, 30e-12)), start=10):
        R1, R2, NOE = P.rates(MF.spectral_density(P.w, [1.0], [tm], S2, te))
        rows.append(dict(label="A%dN-A%dH" % (n, n), resn=n, r1=float(R1), r1_err=0.02 * float(R1), r2=float(R2), r2_err=0.02 * float(R2), noe=float(NOE), noe_err=0.02))
    d = os.path.join(project, "PheasantNMR", "relaxauto", name)
    os.makedirs(d)
    jobs = {k: dict(job=j, sfo1=field, temp_K=298.0) for k, j in (("r1", "12"), ("r2", "13"), ("noe", "14"))}
    with open(os.path.join(d, "result.json"), "w") as fh:
        json.dump(dict(rows=rows, jobs=jobs), fh)
    return os.path.join(d, "result.json")


@pytest.fixture
def two_projects(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))          # a registry of its own, not the person's
    a, b = tmp_path / "projA", tmp_path / "projB"
    a.mkdir()
    b.mkdir()
    fa, fb = _rx_run(str(a), "rx-20261210-100000", 600.13), _rx_run(str(b), "rx-20261210-110000", 800.2)
    from pheasant_nmr import projects
    monkeypatch.setattr(projects, "listing", lambda: [dict(path=str(a), name="projA", exists=True), dict(path=str(b), name="projB", exists=True)])
    return str(a), fa, fb


def test_sources_and_run(two_projects):
    proj, fa, fb = two_projects
    S = MFP.sources(proj)["runs"]
    assert [r["here"] for r in S] == [True, False] and [round(r["field_mhz"]) for r in S] == [600, 800] and S[0]["n_full"] == 8
    with pytest.raises(ValueError):
        MFP.start(proj, runs=["/etc/passwd"])
    with pytest.raises(ValueError):
        MFP.start(proj, runs=[fa], tensor="axial")                         # axial needs a structure
    jid = MFP.start(proj, runs=[fb, fa], mc=0)
    for _ in range(600):
        st = MFP.status(jid)
        if st["done"]:
            break
        time.sleep(0.2)
    assert st["done"] and not st["failed"], st
    runs = MFP.list_runs(proj)
    assert len(runs) == 1 and runs[0]["fields"] == pytest.approx([600.13, 800.2]) and runs[0]["tensor"] == "iso"
    r = MFP.load_run(proj, runs[0]["run"])
    assert abs(r["tensor"]["summary"]["tm_ns"] - 6.0) < 0.3
    assert r["summary"]["fitted"] == 8 and r["inputs"]["fields_mhz"] == pytest.approx([600.13, 800.2])
    assert any(s["title"] == "References" for s in r["methods"])
    assert "model-free analysis" in open(MFP.file_path(proj, r["run"], "report.txt")).read()
    with pytest.raises(ValueError):
        MFP.file_path(proj, r["run"], "../inputs.json")


def test_same_field_refused(two_projects, tmp_path):
    proj, fa, fb = two_projects
    other = _rx_run(proj, "rx-20261210-120000", 600.13)
    with pytest.raises(ValueError, match="same|600 MHz"):                 # stopped before the run starts: the person picks one
        MFP.start(proj, runs=[fa, other], mc=0)


# ---------------------------------------------------------------- imports (tables, BMRB; duplicates stop; R1rho refused)
def test_parse_table_forms():
    t = "residue,R1,R1_err,R2,R2_err,NOE,NOE_err\nA10,1.5,0.03,7.0,0.1,0.8,0.02\nG11,1.6,0.03,7.2,0.1,0.78,0.02\n"
    p = MFP.parse_table(t, 600)
    assert len(p) == 1 and p[0]["field"] == 600 and p[0]["rows"][10] == (1.5, 0.03, 7.0, 0.1, 0.8, 0.02) and p[0]["names"] == {10: "A", 11: "G"}
    t2 = "res\tT1 (ms)\tdT1 (ms)\tT2 (ms)\tdT2 (ms)\thetNOE\tdNOE\tfield\n10\t500\t10\t100\t2\t0.8\t0.02\t600\n10\t700\t14\t90\t2\t0.85\t0.02\t800\n"
    p = MFP.parse_table(t2)
    assert [x["field"] for x in p] == [600, 800]
    r1, e1 = p[0]["rows"][10][:2]
    assert abs(r1 - 2.0) < 1e-12 and abs(e1 - 0.04) < 1e-12           # T1 500 +- 10 ms -> R1 2.0 +- 0.04 s-1
    for bad, msg in (("residue,R1,R1_err,R1rho,dR1rho,NOE,dNOE\n1,1,0.1,10,1,0.8,0.1\n", "R1rho"),
                     ("residue,R1,R2,R2_err,NOE,NOE_err\n1,1,7,0.1,0.8,0.1\n", "no error column for R1"),
                     ("residue,T1,dT1,R2,dR2,NOE,dNOE\n1,500,10,7,0.1,0.8,0.1\n", "no unit"),
                     ("residue,R1,dR1,R2,dR2,NOE,dNOE\n1,1,0.1,7,0.1,0.8,0.1\n1,1.1,0.1,7,0.1,0.8,0.1\n", "listed twice")):
        with pytest.raises(ValueError, match=msg):
            MFP.parse_table(bad, 600)


STAR = """data_99999
save_entry_information
   _Entry.Sf_category   entry_information
   _Entry.ID            99999
   _Entry.Title         'test entry'
save_
%s
"""
LIST = """save_%s
   _Heteronucl_%s_list.Sf_category                 heteronucl_%s
   _Heteronucl_%s_list.Spectrometer_frequency_1H   %s
   _Heteronucl_%s_list.%s_val_units                 %s
   loop_
      _%s.Seq_ID
      _%s.Comp_ID
      _%s.Atom_ID
      _%s.Val
      _%s.Val_err
%s
   stop_
save_
"""


def _list(name, kind, field, rows, unit="s"):
    cat = {"T1": "T1_relaxation", "T2": "T2_relaxation"}[kind]
    body = "\n".join("      %d ALA N %s %s" % r for r in rows)
    return LIST % (name, kind, cat, kind, field, kind, kind, unit, kind, kind, kind, kind, kind, body)


def test_bmrb_import_duplicates_choose(two_projects):
    proj = two_projects[0]
    text = STAR % (_list("T1_a", "T1", 600, [(1, 0.5, 0.01), (2, 0.6, 0.01)]) + _list("T1_b", "T1", 600, [(1, 0.55, 0.01), (2, 0.65, 0.01)]) +
                   _list("T2_a", "T2", 600, [(1, 0.1, 0.002), (2, 0.12, 0.002)]))
    r = MFP.import_bmrb(proj, text=text)
    assert r["needs_choice"] and r["needs_choice"][0]["key"] == "600:R1" and not os.path.isdir(MFP.data_dir(proj))
    r = MFP.import_bmrb(proj, text=text, choose={"600:R1": "T1_b"})
    assert r["saved"] == ["BMRB99999_600MHz"]
    ds = MFP._load_import(os.path.join(MFP.data_dir(proj), "BMRB99999_600MHz.json"))
    assert abs(ds.rows[1][0] - 1 / 0.55) < 1e-12 and ds.rows[1][4] is None and ds.names[1] == "A"
    src = [x for x in MFP.sources(proj)["runs"] if x["kind"] == "import"]
    assert len(src) == 1 and round(src[0]["field_mhz"]) == 600
    with pytest.raises(ValueError, match="already"):
        MFP.import_bmrb(proj, text=text, choose={"600:R1": "T1_a"})
    MFP.delete_import(proj, "BMRB99999_600MHz")
    assert not [x for x in MFP.sources(proj)["runs"] if x["kind"] == "import"]


def test_numbering_calibration():
    ub = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    A3 = {v: k for k, v in MF.AA1.items() if len(k) == 3 and k not in ("MSE", "HSD", "HSE", "HIE", "HID", "HIP")}
    sres = [(n + 100, A3[a]) for n, a in enumerate(ub, start=1)]       # a structure numbered 101-176
    c = MF.calibrate_numbering(sres, "GSGGS" + ub, -4, {1: "M", 2: "Q"})
    assert c["offset"] == -100 and c["how"] == "sequence"
    gap = [x for x in sres if not 150 <= x[0] <= 155]                   # missing residues: the numbers + names
    assert MF.calibrate_numbering(gap, ub, 1)["offset"] == -100
    assert MF.calibrate_numbering(sres, None, 1, {n: a for n, a in enumerate(ub, start=1)})["offset"] == -100
    with pytest.raises(ValueError):
        MF.calibrate_numbering(sres, ub[::-1], 1)
    assert MF.calibrate_numbering(sres, None, 1, None)["how"] == "none"


def test_autorelax_twins_dropped(tmp_path):
    f = _rx_run(str(tmp_path), "rx-1", 600.0)
    r = json.load(open(f))
    r["rows"].append(dict(r["rows"][0], r1=9.9))                      # a second peak of residue 10
    json.dump(r, open(f, "w"))
    ds = MF.dataset_from_autorelax(f)
    assert 10 not in ds.rows and len(ds.rows) == 7 and "residue 10 has two peaks" in ds.notes[0]
