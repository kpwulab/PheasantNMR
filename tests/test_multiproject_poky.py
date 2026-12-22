"""a project of several data folders (multiproject.py: links + manifest, numeric job names, differences listed) and the POKY export
(pokyexport.py: .save with peaks / rs, .list, .proj)."""
import json
import os

import numpy as np
import pytest


def _bruker(d, bf1=850.13, te=298.0, date=1700000000, pulprog="hsqcetfpgpsi"):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "acqus"), "w") as fh:
        fh.write("##TITLE= x\n##$BF1= %s\n##$TE= %s\n##$DATE= %d\n##$PULPROG= <%s>\n##$INSTRUM= <spect>\n##END=\n" % (bf1, te, date, pulprog))


def test_combined_project_links_and_manifest(tmp_path):
    from pheasant_nmr import multiproject as M
    a, b = tmp_path / "day1", tmp_path / "day2"
    for e in ("11", "33"):
        _bruker(str(a / e))
    os.makedirs(a / "11" / "PheasantNMR")                                                # what Pheasant made of experiment 11 before
    open(a / "11" / "PheasantNMR" / "11-PheasantNMR.ucsf", "wb").write(b"spec")
    json.dump(dict(spectra=[dict(file="11-PheasantNMR.ucsf")]), open(a / "11" / "PheasantNMR" / "index.json", "w"))
    before = sorted(os.listdir(a / "11" / "PheasantNMR"))
    _bruker(str(b / "5"), bf1=600.13, te=303.0, date=1760000000)
    dest = tmp_path / "combined"
    m = M.create(str(dest), [dict(folder=str(a)), dict(folder=str(b), tag="old")])
    names = sorted((j["job"] for j in m["jobs"]), key=__import__("pheasant_nmr.paths", fromlist=["x"]).job_key)
    assert names == ["A-11", "A-33", "B-5"]
    assert os.path.isdir(dest / "B-5") and not os.path.islink(dest / "B-5") and os.path.realpath(dest / "B-5" / "acqus") == os.path.realpath(b / "5" / "acqus")
    assert not os.path.exists(a / "PheasantNMR") and not os.path.exists(b / "PheasantNMR")        # nothing written into the data folders
    assert sorted(os.listdir(a / "11" / "PheasantNMR")) == before and not os.path.exists(b / "5" / "PheasantNMR")
    assert open(dest / "A-11" / "PheasantNMR" / "A-11-PheasantNMR.ucsf", "rb").read() == b"spec"           # earlier results copied, named after the job
    assert json.load(open(dest / "A-11" / "PheasantNMR" / "index.json"))["spectra"][0]["file"] == "A-11-PheasantNMR.ucsf"
    from pheasant_nmr import paths
    assert paths.find_ucsf(str(dest / "A-11")) == str(dest / "A-11" / "PheasantNMR" / "A-11-PheasantNMR.ucsf")
    assert any("spectrometers differ" in w for w in m["warnings"]) and any("temperatures differ" in w for w in m["warnings"])
    assert M.job_source(str(dest))["B-5"]["tag"] == "B"
    from pheasant_nmr.phaser import list_jobs
    js = {j["name"]: j for j in list_jobs(str(dest))}
    assert js["A-33"]["source"]["experiment"] == "33"
    os.makedirs(a / "PheasantNMR" / "structure")                                        # the earlier settings of a member folder come along, with the new job names
    json.dump(dict(format="pheasant-autoassign-setup", use={"11": True, "33": False}, sequence="MKV", first=1), open(a / "PheasantNMR" / "autoassign-setup.json", "w"))
    json.dump(dict(format="pheasant-s2cs-run", result={}), open(a / "PheasantNMR" / "structure" / "s2cs.json", "w"))
    open(a / "model.pdb", "w").write("ATOM\n")
    dest2 = tmp_path / "combined2"
    m3 = M.create(str(dest2), [dict(folder=str(a), experiments=["11", "33"])])
    setup = json.load(open(dest2 / "PheasantNMR" / "autoassign-setup.json"))
    assert setup["use"] == {"A-11": True, "A-33": False} and setup["sequence"] == "MKV"
    assert (dest2 / "PheasantNMR" / "structure" / "s2cs.json").exists() and (dest2 / "model.pdb").exists() and len(m3["imported"]) == 3
    assert not (a / "PheasantNMR" / "autoassign.json").exists()
    m2 = M.create(str(dest), [dict(folder=str(b), experiments=["5"])])                # extending keeps the numbers
    assert len(m2["members"]) == 2
    with pytest.raises(ValueError):
        M.create(str(a), [dict(folder=str(b))])                                         # a data folder is not empty / not combined: refused


def test_poky_export_writes_save_list_and_proj(tmp_path):
    from pheasant_nmr import peaktable as pt, pokyexport as E, paths
    from pheasant_nmr.core import Axis, Spectrum
    from pheasant_nmr.ucsf import write_ucsf
    proj = tmp_path / "proj"
    d = proj / "11"
    _bruker(str(d))
    ax = [Axis(label="1H", n=128, hi_ppm=10.0, dppm=0.03, domain="freq", obs_mhz=850.0, sw_hz=128 * 0.03 * 850.0, car_ppm=8.08),
          Axis(label="15N", n=64, hi_ppm=130.0, dppm=0.4, domain="freq", obs_mhz=86.1, sw_hz=64 * 0.4 * 86.1, car_ppm=117.2)]     # in memory: direct first
    data = np.random.default_rng(0).normal(0, 1, (128, 64)).astype(np.float32)
    os.makedirs(paths.out_dir(str(d)), exist_ok=True)
    write_ucsf(paths.ucsf_path(str(d)), Spectrum(data, ax))
    t = pt.new_table("11", [dict(axis="1H"), dict(axis="15N")], "2D 15N HSQC")
    t["peaks"] = [pt.new_peak(1, [8.25, 120.1], height=5.0, label="K6N-H"), pt.new_peak(2, [7.9, 118.0], height=3.0)]
    pt.save(str(d), t)
    r = E.export(str(proj), proj=True, name="test")
    out = proj / "poky"
    save = [f for f in r["files"] if f.endswith(".save")][0]
    txt = open(out / save).read()
    assert txt.startswith("<sparky save file>") and "pathname ../11/" in txt and "dimension 2" in txt and "points 64 128" in txt
    assert txt.count("type peak") == 2 and "pos 120.1000 8.2500" in txt and "rs |K6|N| |K6|H|" in txt
    assert any(f.endswith(".list") for f in r["files"]) and any(f.endswith(".proj") for f in r["files"])
    pj = open(out / "test.proj").read()
    assert pj.startswith("<sparky project file>") and save in pj


def test_projects_list_register_create_forget(tmp_path, monkeypatch):
    """the person's list of projects (projects.py): a folder used before is registered as it is; a new project gets its own folder"""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    from pheasant_nmr import projects as P
    old = tmp_path / "ICV68"
    _bruker(str(old / "11"))
    e = P.register(str(old))
    assert e["kind"] == "folder" and [p["name"] for p in P.listing()] == ["ICV68"]
    loc = tmp_path / "work"; os.makedirs(loc)
    n = P.create(str(loc), "ICV68 test", [dict(folder=str(old))])
    assert n["path"].endswith("ICV68_test") and n["kind"] == "combined" and P.kind_of(n["path"]) == "combined"
    assert {p["name"] for p in P.listing()} == {"ICV68", "ICV68 test"} and P.listing()[0]["experiments"] == 1
    P.forget(str(old))
    assert [p["name"] for p in P.listing()] == ["ICV68 test"] and os.path.isdir(old)        # forgetting touches nothing on disk
    with pytest.raises(ValueError):
        P.register(str(loc))                                                                  # no experiments directly in it


def test_project_settings_and_programs(tmp_path, monkeypatch):
    """the project's sequence / first residue / template; external programs found or chosen (a folder with the program in it)"""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    from pheasant_nmr import projects as P, programs as G
    proj = tmp_path / "p"; _bruker(str(proj / "11"))
    s = P.set_settings(str(proj), ">ub\nMQIF VKT\n", 3, dict(name="model.pdb", text="ATOM\nEND\n"))
    assert {k: s[k] for k in ("sequence", "first", "template")} == dict(sequence="MQIFVKT", first=3, template="model.pdb") and (proj / "model.pdb").exists()
    assert P.template_text(str(proj))["text"].startswith("ATOM") and P.get_settings(str(proj))["sequence"] == "MQIFVKT"
    inst = tmp_path / "cyana-3.98"; os.makedirs(inst); exe = inst / "cyana"; exe.write_text("#!/bin/sh\n"); exe.chmod(0o755)
    e = G.choose("cyana", str(inst))
    assert e["path"] == str(exe) and e["source"] == "chosen" and G.find("cyana") == str(exe)
    with pytest.raises(ValueError):
        G.choose("cyana", str(tmp_path))                                   # no program in that folder
    assert G.choose("cyana", "")["source"] in ("found", "missing")       # back to the automatic search


def test_sysinfo_summary(tmp_path):
    from pheasant_nmr import sysinfo
    s = sysinfo.summary([str(tmp_path)])
    assert s["cpu"]["logical"] >= 1 and s["python"]["version"] and s["python"]["numpy"]
    assert s["disks"] and all(d["total_gb"] >= d["free_gb"] for d in s["disks"])
    assert isinstance(s["gpus"], list)


def test_new_experiments_offered_and_ignored(tmp_path):
    """experiments that appear in a data folder after the project was made are listed; the ones the user unticks are not offered again"""
    from pheasant_nmr import multiproject as mp
    a = tmp_path / "a"
    for e in ("10", "11"):
        _bruker(a / e)
    proj = tmp_path / "proj"
    mp.create(str(proj), [dict(folder=str(a))])
    assert mp.new_experiments(str(proj)) == []
    for e in ("12", "13"):
        _bruker(a / e)
    assert [x["name"] for x in mp.new_experiments(str(proj))] == ["12", "13"]
    mp.ignore(str(proj), ["A:13"])
    assert [x["name"] for x in mp.new_experiments(str(proj))] == ["12"]
    mp.create(str(proj), [dict(folder=str(a), experiments=["12"])])
    assert mp.new_experiments(str(proj)) == [] and "A:13" in mp.load(str(proj))["ignored"]


def test_sync_links_raw_files_collected_later(tmp_path):
    """a job made before its ser was collected gets the ser linked when the experiment has it"""
    from pheasant_nmr import multiproject as mp
    a = tmp_path / "a"
    _bruker(a / "21")
    proj = tmp_path / "proj"
    mp.create(str(proj), [dict(folder=str(a))])
    assert not os.path.lexists(proj / "A-21" / "ser")
    open(a / "21" / "ser", "wb").write(b"x" * 16)
    assert mp.sync(str(proj)) == ["A-21"] and os.path.realpath(proj / "A-21" / "ser") == os.path.realpath(a / "21" / "ser")
    assert mp.sync(str(proj)) == []


def test_smnoesy_15n_axis_and_part(tmp_path):
    """smnoesy.py (ICV68 B-32): the 15N axis of an SM-NOESY from in30 / SFO3, referenced with the 1H zero of the 13C axis; the part sorts after its job"""
    import numpy as np
    from pheasant_nmr import smnoesy, paths
    from pheasant_nmr.core import Axis
    d = tmp_path / "B-32"
    os.makedirs(d)
    IN = [0.001] * 64
    IN[0], IN[10], IN[29], IN[30] = 6.40875e-05, 4.14125e-05, 0.000164125, 0.0004110625
    open(d / "acqus", "w").write("##TITLE= x\n##$PULPROG= <noesyhsqcgpsismsp3d>\n##$SFO2= 150.911208392\n##$SFO3= 60.8187122293369\n##$IN= (0..63)\n%s\n##END=\n" % " ".join(str(x) for x in IN))
    assert smnoesy.is_sm(str(d)) and not smnoesy.is_part(str(d))
    sw13 = 12072.9
    ax13 = Axis(label="13C", n=128, sw_hz=sw13, obs_mhz=150.911208392, car_ppm=41.695, domain="freq", dppm=sw13 / 150.911208392 / 128, hi_ppm=41.695 + sw13 / 150.911208392 / 2)
    a = smnoesy.n15_axis(str(d), ax13)
    assert a.label == "15N" and abs(a.sw_hz - 2432.7) < 0.5 and abs(a.car_ppm - 116.03) < 0.05 and a.n == 128
    assert sorted(["B-33", "B-32N", "B-32C", "B-32", "B-31"], key=paths.job_key) == ["B-31", "B-32", "B-32C", "B-32N", "B-33"]
