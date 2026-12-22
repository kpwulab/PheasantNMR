"""The AutoAssign tab: saved peak tables as the input, the run kept in the project, the exports."""
import json
import os

import numpy as np
import pytest

from pheasant_nmr import peaktable as pt
from pheasant_nmr.autoassign import service as sv
from pheasant_nmr.autoassign.model import EXPERIMENTS
from pheasant_nmr.autoassign.refdata import GSGGS_UBQ
from pheasant_nmr.autoassign.synth2 import make2

AX = {"H": "1H", "N": "15N", "CALI": "13C", "CO": "13C", "HALI": "1H", "N1": "15N", "HNOE": "1H"}


def _table(pl):
    """a peak list as a Pheasant NMR peak table: the direct dimension first (the reverse of the frames)"""
    fr = list(EXPERIMENTS[pl.kind])[::-1]
    t = pt.new_table(dims=[dict(axis=AX[f]) for f in fr])
    for i, (row, h) in enumerate(zip(pl.xyz[:, ::-1], pl.height if pl.height is not None else [None] * len(pl.xyz)), 1):
        t["peaks"].append(pt.new_peak(i, [float(x) for x in row], height=None if h is None else float(h)))
    return t


@pytest.fixture()
def project(tmp_path):
    lists, roots, truth, sh = make2(0)
    names = {"HSQC": "11", "HNCA": "21", "HNcoCA": "22", "CBCANH": "23", "CBCAcoNH": "24", "HNCO": "25", "HNcaCO": "26"}
    for pl in lists:
        d = tmp_path / names[pl.kind]
        d.mkdir()
        pp, nucs = {"HSQC": ("hsqcetfpf3gpsi", ["15N"]), "HNCA": ("hncagp3d", ["15N", "13C"]), "HNcoCA": ("hncocagp3d", ["15N", "13C"]), "CBCANH": ("hncacbgp3d", ["15N", "13C"]),
                    "CBCAcoNH": ("cbcaconhgp3d", ["15N", "13C"]), "HNCO": ("hncogp3d", ["15N", "13C"]), "HNcaCO": ("hncacogp3d", ["15N", "13C"])}[pl.kind]
        (d / "acqus").write_text("##$PULPROG= <%s>\n##$NUC1= <1H>\n" % pp)                    # the pulse program decides the kind
        for fn, nu in zip(("acqu2s", "acqu3s"), nucs):
            (d / fn).write_text("##$NUC1= <%s>\n" % nu)
        t = _table(pl)
        t["spectrum"]["experiment"] = {"HSQC": "2D 15N HSQC", "HNCA": "3D HNCA", "HNcoCA": "3D HN(CO)CA", "CBCANH": "3D HNCACB", "CBCAcoNH": "3D CBCA(CO)NH", "HNCO": "3D HNCO", "HNcaCO": "3D HN(CA)CO"}[pl.kind]
        pt.save(str(d), t)
    (tmp_path / "30").mkdir()
    (tmp_path / "30" / "acqus").write_text("##$PULPROG= <zg>\n")                                  # a job without a peak table is not listed
    mu = np.stack([sh["CA"], sh["CB"], sh["CO"]], 1)
    return str(tmp_path), truth, mu, names


def test_kind_is_guessed_from_the_label():
    g = sv.guess_kind
    assert [g(x, 3) for x in ("3D HNCA", "3D HN(CO)CA", "3D HNCACB", "3D CBCA(CO)NH", "3D HNCO", "3D HN(CA)CO", "3D (H)N(CA)NNH", "3D C(CO)NH", "3D HBHA(CO)NH", "3D H(CCO)NH", "3D 15N-TOCSY-HSQC",
                                                                                              "3D 15N-NOESY-HSQC")] == [
        "HNCA", "HNcoCA", "CBCANH", "CBCAcoNH", "HNCO", "HNcaCO", "HNCANNH", "CcoNH", "HBHAcoNH", "HcoNH", "TOCSY", "NOESY"]
    assert g("2D 15N HSQC", 2) == "HSQC" and g("2D 13C HSQC", 2) == "HSQC13C" and g("3D HCCH-TOCSY", 3) == "HCCHTOCSY" and g("1H", 1) is None


def test_table_to_peaklist_puts_the_columns_in_the_order_of_the_frames():
    lists, *_ = make2(0)
    for pl in lists:
        back = sv.table_to_peaklist(_table(pl), pl.kind)
        assert back.frames == pl.frames and np.allclose(back.xyz, pl.xyz)
    t = pt.new_table(dims=[dict(axis="1H"), dict(axis="15N"), dict(axis="15N")])               # HNN: the second 15N is the origin
    t["peaks"].append(pt.new_peak(1, [8.0, 120.0, 118.0], height=1.0))
    pl = sv.table_to_peaklist(t, "HNCANNH")
    assert pl.frames == ("N1", "N", "H") and pl.xyz[0].tolist() == [118.0, 120.0, 8.0]
    with pytest.raises(ValueError, match="needs 3 dimensions"):
        sv.table_to_peaklist(pt.new_table(dims=[dict(axis="1H"), dict(axis="15N")]), "HNCA")
    with pytest.raises(ValueError, match="13C"):
        sv.table_to_peaklist(t, "HNCA")


def test_list_tables(project):
    proj, *_ = project
    r = sv.list_tables(proj)
    assert [j["job"] for j in r["jobs"]] == ["11", "21", "22", "23", "24", "25", "26"]
    assert {j["job"]: j["kind"] for j in r["jobs"]} == {"11": "HSQC", "21": "HNCA", "22": "HNcoCA", "23": "CBCANH", "24": "CBCAcoNH", "25": "HNCO", "26": "HNcaCO"}
    assert all(j["n_peaks"] > 50 for j in r["jobs"]) and r["kinds"][0]["kind"] == "HSQC"


def test_run_keeps_the_result_and_exports(project):
    proj, truth, mu, names = project
    chosen = [dict(job=j, kind=k) for k, j in names.items()]
    out = sv.run(proj, dict(sequence=GSGGS_UBQ, first=1, lists=chosen, predictor=dict(type="random-coil")))
    rows = out["result"]["rows"]
    assert len(rows) == 81 and out["result"]["summary"]["proline (no HN)"] == 3 and out["result"]["hsqc_job"] == "11"
    assert sv.load_result(proj)["inputs"]["lists"][0] == dict(job="11", kind="HSQC", n_peaks=out["inputs"]["lists"][0]["n_peaks"], name="HSQC")
    assert os.path.isfile(os.path.join(proj, "PheasantNMR", "autoassign.json")) and sv.load_result("/nonexistent") is None
    text, mime, fn = sv.export(proj, "csv")
    assert text.splitlines()[0].startswith("residue,aa,N,H,p,class") and len(text.splitlines()) == 82 and fn.endswith(".csv")
    text, mime, fn = sv.export(proj, "poky", min_p=0.9)
    assert text.splitlines()[0].split()[:3] == ["Assignment", "w1", "w2"] and fn.endswith(".list") and "N-H" in text
    with pytest.raises(ValueError):
        sv.export(proj, "xml")
    # a peak table is not changed by a run
    assert pt.load(os.path.join(proj, "11"))["peaks"][0]["assignment"].get("resn") is None


def test_run_checks_its_input(project):
    proj, truth, mu, names = project
    base = [dict(job=j, kind=k) for k, j in names.items()]
    ok = dict(sequence=GSGGS_UBQ, lists=base)
    with pytest.raises(ValueError, match="exactly one 15N-HSQC"):
        sv.run(proj, dict(ok, lists=[l for l in base if l["kind"] != "HSQC"]))
    with pytest.raises(ValueError, match="triple-resonance"):
        sv.run(proj, dict(ok, lists=[l for l in base if l["kind"] == "HSQC"]))
    with pytest.raises(ValueError, match="exactly one 15N-HSQC"):                         # the roots: one HSQC (several HNCA lists are all used since)
        sv.run(proj, dict(ok, lists=base + [dict(job="11", kind="HSQC")]))
    with pytest.raises(ValueError, match="no job"):
        sv.run(proj, dict(ok, lists=base[:-1] + [dict(job="99", kind="HNcaCO")]))
    with pytest.raises(ValueError, match="amino acids"):
        sv.run(proj, dict(ok, sequence="MQXB"))
    with pytest.raises(ValueError, match="S2CS run"):
        sv.run(proj, dict(ok, predictor=dict(type="s2cs")))
    with pytest.raises(ValueError, match="cannot read the NEF"):
        sv.run(proj, dict(ok, predictor=dict(type="nef", text="x")))
    nef = "/path/to/software"
    if os.path.isfile(nef):                                                                       # a NEF of the right sequence is used, one of another length is refused
        out = sv.run(proj, dict(ok, predictor=dict(type="nef", text=open(nef).read())))
        assert out["inputs"]["predictor"] == "NEF shift list" and out["result"]["n_assigned"] > 60                  # the synthetic shifts are random-coil-like, not those of this protein: only that it runs
        out = sv.run(proj, dict(ok, sequence=GSGGS_UBQ[:-1], predictor=dict(type="nef", text=open(nef).read())))      # the NEF has one more residue at the end: the sequence of the assignment is the reference
        assert "1 more residue" in out["inputs"]["predictor"] and "ignored" in out["inputs"]["predictor"]
        bad = GSGGS_UBQ[:30] + ("W" if GSGGS_UBQ[30] != "W" else "Y") + GSGGS_UBQ[31:]                         # a mismatch inside is still refused
        with pytest.raises(ValueError, match="does not fit"):
            sv.run(proj, dict(ok, sequence=bad, predictor=dict(type="nef", text=open(nef).read())))


def test_the_kind_and_the_choices_are_remembered(project):
    proj, truth, mu, names = project
    r0 = sv.list_tables(proj)
    assert r0["setup"] is None and not any(j["remembered"] for j in r0["jobs"])
    jobs = [dict(job=j, kind=k, use=True) for k, j in names.items()]
    jobs[1]["kind"] = "HNcoCA"                                                                   # the person says: job 21 is HN(CO)CA, not HNCA
    jobs[1]["use"] = False
    doc = sv.save_setup(proj, dict(jobs=jobs, sequence=GSGGS_UBQ, first=1, predictor=dict(type="structure", chain="A", name="x.pdb", text="NOT SAVED"), options=dict(noe=True)))
    assert doc["use"]["21"] is False and doc["predictor"] == dict(type="structure", chain="A", source=None, name="x.pdb") and "NOT SAVED" not in json.dumps(doc)
    r = sv.list_tables(proj)
    by = {j["job"]: j for j in r["jobs"]}
    assert by["21"]["kind"] == "HNcoCA" and by["21"]["guess"] == "HNCA" and by["21"]["remembered"] and by["22"]["remembered"]       # what was chosen wins over the guess
    assert r["setup"]["use"]["21"] is False and r["setup"]["sequence"] == GSGGS_UBQ and r["setup"]["options"] == dict(noe=True)
    assert os.path.isfile(os.path.join(proj, "21", "PheasantNMR", "experiment.json"))                  # it stays with the job
    with pytest.raises(ValueError, match="unknown kind"):
        sv.save_setup(proj, dict(jobs=[dict(job="21", kind="XYZ", use=True)]))
    with pytest.raises(ValueError, match="no job"):
        sv.save_setup(proj, dict(jobs=[dict(job="99", kind="HNCA", use=True)]))


def test_overall_numbers_caveats_report_and_shifts(project):
    proj, truth, mu, names = project
    out = sv.run(proj, dict(sequence=GSGGS_UBQ, lists=[dict(job=j, kind=k) for k, j in names.items()], predictor=dict(type="random-coil")))
    o = out["result"]["overall"]
    assert o["residues"] == 81 and o["prolines"] == 3 and o["expected"] == 78 and o["assigned"] + o["not_assigned"] == 78 and o["certain"] <= o["p80"] <= o["p50"] <= o["assigned"]
    assert 0 < o["mean_p"] <= 1 and o["ca"] >= 60 and o["co"] >= 60
    rows = [dict(residue=i + 1, aa="A" if i != 3 else "P", p=p, CA=None, CB=None, CO=None, N=None, H=None) for i, p in enumerate([1.0, 0.5, None, None, 0.2, 1.0, 0.3, 1.0])]
    cv = sv.caveat_regions(rows)
    assert [(c["first"], c["last"], c["kind"]) for c in cv] == [(2, 5, "low confidence"), (7, 7, "low confidence")]       # the Pro (4) does not end a stretch
    assert sv.caveat_regions([dict(r, p=None) for r in rows[:3]])[0]["kind"] == "not assigned"
    text, mime, fn = sv.export(proj, "report")
    assert "residues that can have an HN 78" in text and "to check (stretches)" in text and "EVERY RESIDUE" in text and fn.endswith(".txt")      # the full report
    text, mime, fn = sv.export(proj, "shifts", min_p=0.9)
    lines = text.splitlines()
    assert lines[0] == "resnum,resname,atom,shift" and any(l.split(",")[1:3] == ["GLY", "N"] for l in lines) and all(l.split(",")[2] in ("N", "H", "CA", "CB", "C") for l in lines[1:])
    from pheasant_nmr.structure.cnnshift import readers
    t = readers.read(text, fmt="csv", name="x")                                                    # CNNShift reads it
    assert len(t.residues) > 50


def test_structure_as_the_source_of_the_expected_shifts(project):
    from pheasant_nmr.structure import s2cs_service
    if not s2cs_service.find_models():
        pytest.skip("no S2CS model file found")
    proj, truth, mu, names = project
    pdb = open("/path/to/software").read() if os.path.isfile("/path/to/software") else None
    if pdb is None:
        pytest.skip("no ubiquitin structure")
    with pytest.raises(ValueError, match="amino acids|residues|differ"):
        sv.run(proj, dict(sequence="MQIFV", lists=[dict(job=j, kind=k) for k, j in names.items()], predictor=dict(type="structure", text=pdb, chain="A", name="ub.pdb")))


def test_structure_gives_the_expected_shifts_and_the_sequence(project):
    from pheasant_nmr.structure import s2cs_service
    pdbp = "/path/to/software"
    if not s2cs_service.find_models() or not os.path.isfile(pdbp):
        pytest.skip("no S2CS model or no ubiquitin structure")
    proj, truth, mu, names = project
    chosen = [dict(job=j, kind=k) for k, j in names.items()]
    out = sv.run(proj, dict(sequence="", lists=chosen, predictor=dict(type="structure", text=open(pdbp).read(), chain="A", name="ub.pdb")))      # no sequence typed: the chain's
    assert out["inputs"]["predictor"].startswith("S2CS run on ub.pdb, chain A") and len(out["inputs"]["sequence"]) == 81 and out["inputs"]["sequence"].startswith("GSGGSMQIF")
    assert out["result"]["overall"]["assigned"] > 40


def test_a_proline_gets_ca_cb_co_from_the_next_residue_and_every_atom_has_its_confidence(project):
    proj, truth, mu, names = project
    out = sv.run(proj, dict(sequence=GSGGS_UBQ, lists=[dict(job=j, kind=k) for k, j in names.items()], predictor=dict(type="random-coil")))
    rows = out["result"]["rows"]
    pro = [r for r in rows if r["aa"] == "P"]
    assert len(pro) == 3 and all(r["p"] is None and r["N"] is None and r["H"] is None for r in pro)                 # no HN, no root of its own
    assert sum(1 for r in pro if r["CA"] is not None) >= 2 and all(r["pa"].get("CA") is not None for r in pro if r["CA"] is not None)
    a = out["result"]["overall"]["atoms"]
    assert a["N"]["expected"] == a["H"]["expected"] == 78 and a["CA"]["expected"] == 81 and a["CB"]["expected"] == 72      # 9 Gly have no CB, the Pro have no N, H
    assert a["CA"]["found"] >= a["N"]["found"] and out["result"]["overall"]["pro_with_shifts"] >= 2
    shifts = sv.export(proj, "shifts", min_p=0.0)[0]
    assert any(l.split(",")[1] == "PRO" and l.split(",")[2] == "CA" for l in shifts.splitlines())                    # the proline shifts go to CNNShift too
    assert not any(l.split(",")[1] == "PRO" and l.split(",")[2] in ("N", "H") for l in shifts.splitlines())


def test_a_root_placed_with_a_probability_below_10_percent_is_a_failed_assignment():
    from pheasant_nmr.autoassign import backbone
    rows = [dict(residue=i + 1, aa="A", p=p, CA=None, CB=None, CO=None, N=1.0, H=1.0, pa={}, root=i, cls=backbone.classify(p) if p is not None else "not assigned", consensus=None)
            for i, p in enumerate([1.0, 0.99, 0.6, 0.3, 0.05, 0.0, None])]
    o = backbone.overall(rows)
    assert [r["cls"] for r in rows][:6] == ["certain (>=98%)", "certain (>=98%)", "50-80%", "<50%", "failed (<10%)", "failed (<10%)"]
    assert o["assigned"] == 4 and o["failed"] == 2 and o["not_assigned"] == 3 and o["below50"] == 1 and o["certain"] == 2        # the two failed ones and the missing one are not assigned
    assert abs(o["mean_p"] - (1.0 + 0.99 + 0.6 + 0.3 + 0.05 + 0.0 + 0.0) / 7) < 1e-9 and abs(o["mean_p_assigned"] - (1.0 + 0.99 + 0.6 + 0.3) / 4) < 1e-9       # the failed ones count in the first
    cv = backbone.caveat_regions(rows)
    assert [(c["first"], c["last"], c["kind"]) for c in cv] == [(3, 7, "low confidence")]                  # p < 80 % from residue 3 on
    assert "failed" in backbone.report_text(rows)


def test_success_rate_completeness_and_shifts_found():
    from pheasant_nmr.autoassign import backbone
    rows = [dict(residue=i + 1, aa="A", p=p, CA=1.0 if p else None, CB=1.0 if p else None, CO=1.0 if p else None, N=1.0 if p is not None else None, H=1.0 if p is not None else None, pa={},
                 root=i, cls="", consensus=None) for i, p in enumerate([1.0, 0.99, 0.85, 0.6, 0.3, 0.05, 0.0, None, 1.0, 1.0])]
    o = backbone.overall(rows)
    assert o["expected"] == 10 and o["success_pct"] == 50.0 and o["completeness_pct"] == 70.0 and o["failed"] == 2          # p >= 80 %: 1.0, 0.99, 0.85, 1.0, 1.0; p >= 10 %: those and 0.6, 0.3; failed: 0.05, 0.0; the None is missing
    assert 0 < o["shifts_pct"] <= 100 and o["completeness_pct"] >= o["success_pct"]
