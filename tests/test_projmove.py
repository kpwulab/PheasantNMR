"""Moving a project (projmove.py): relink after a move, ask for a moved data folder, remove one, export / import .tar"""
import json
import os
import shutil
import tarfile
import time

import pytest

from pheasant_nmr import multiproject as mp
from pheasant_nmr import projmove as pm


def _exp(folder, n, date):
    d = os.path.join(folder, str(n))
    os.makedirs(os.path.join(d, "pdata", "1"))
    with open(os.path.join(d, "acqus"), "w") as fh:
        fh.write("##TITLE= x\n##$TD= 1024\n##$BF1= 850.0\n##$TE= 298.0\n##$DATE= %d\n##$PULPROG= <hsqcetf3gpsi>\n##END=\n" % date)
    with open(os.path.join(d, "fid"), "wb") as fh:
        fh.write(os.urandom(2048))
    with open(os.path.join(d, "pdata", "1", "title"), "w") as fh:
        fh.write("%s %s\n" % (os.path.basename(folder), n))


@pytest.fixture
def proj(tmp_path):
    for i, d in enumerate(("dataA", "dataB")):
        for n in (11, 12):
            _exp(str(tmp_path / "lab" / d), n, 1700000000 + 86400 * (10 * i + n))
    p = str(tmp_path / "proj" / "P1")
    mp.create(p, [dict(folder=str(tmp_path / "lab" / "dataA")), dict(folder=str(tmp_path / "lab" / "dataB"))])
    os.makedirs(os.path.join(p, "A-11", "PheasantNMR"), exist_ok=True)
    with open(os.path.join(p, "A-11", "PheasantNMR", "a.json"), "w") as fh:
        json.dump(dict(output=p + "/A-11/PheasantNMR/x.ucsf", src=str(tmp_path / "lab" / "dataB" / "12")), fh)
    return tmp_path, p


def _wait(job):
    t = time.time()
    while pm.status(job["id"])["state"] == "running" and time.time() - t < 60:
        time.sleep(0.05)
    return pm.status(job["id"])


def test_project_moved_alone_relinks_without_asking(proj):
    tmp, p = proj
    shutil.move(str(tmp / "proj"), str(tmp / "proj2"))
    q = str(tmp / "proj2" / "P1")
    c = pm.check(q)
    assert c["moved"] and all(m["found"] for m in c["members"]) and not c["ok"]
    r = pm.auto_relink(q)
    assert not r.get("needs_folders") and r["json_files"] == 1
    assert json.load(open(q + "/A-11/PheasantNMR/a.json"))["output"].startswith(q + "/")
    assert pm.check(q)["ok"]


def test_moved_data_folder_is_asked_and_wrong_folder_refused(proj):
    tmp, p = proj
    shutil.move(str(tmp / "lab" / "dataB"), str(tmp / "lab" / "elsewhere"))
    r = pm.auto_relink(p)
    assert r["needs_folders"]                                   # never relinked silently (author: ask for the new path or remove it)
    assert [m["found"] for m in r["members"]] == [True, False]
    assert os.path.islink(p + "/B-11/fid") and not os.path.exists(p + "/B-11/fid")      # nothing changed yet
    with pytest.raises(ValueError, match="differ"):
        pm.relink(p, {2: str(tmp / "lab" / "dataA")})          # same experiment numbers, another data set
    r = pm.relink(p, {2: str(tmp / "lab" / "elsewhere")})
    assert not r["missing"] and pm.check(p)["ok"]
    assert os.readlink(p + "/B-12/fid") == str(tmp / "lab" / "elsewhere" / "12" / "fid")
    assert json.load(open(p + "/A-11/PheasantNMR/a.json"))["src"] == str(tmp / "lab" / "elsewhere" / "12")
    assert mp.load(p)["members"][0]["folder"] == str(tmp / "lab" / "dataA")      # the other member untouched


def test_remove_member_keeps_letters_and_results(proj):
    tmp, p = proj
    shutil.rmtree(str(tmp / "lab" / "dataB"))
    out = pm.remove_member(p, 2)
    assert out["jobs"] == ["B-11", "B-12"] and os.path.isdir(os.path.join(out["kept"], "B-11"))
    man = mp.load(p)
    assert [m["tag"] for m in man["members"]] == ["A"] and pm.check(p)["ok"]
    _exp(str(tmp / "lab" / "dataC"), 5, 1700000000)
    man = mp.create(p, [dict(folder=str(tmp / "lab" / "dataC"))])
    assert [m["tag"] for m in man["members"]] == ["A", "C"]         # B is not used again
    with pytest.raises(ValueError):
        pm.remove_member(p, 1) and pm.remove_member(p, 3)


def test_export_with_raw_data_and_import(proj):
    tmp, p = proj
    job = _wait(pm.export(p, raw=True))
    assert job["state"] == "done", job["error"]
    names = tarfile.open(job["file"]).getnames()
    assert "P1/_raw/B-dataB/12/fid" in names and not any("/export" in n for n in names)
    assert not any(t.issym() for t in tarfile.open(job["file"]).getmembers())
    os.makedirs(str(tmp / "other"))
    r = pm.import_archive(job["file"], str(tmp / "other"))
    q = r["project"]
    assert r["check"]["ok"]
    assert os.readlink(q + "/B-11/fid") == q + "/_raw/B-dataB/11/fid"
    assert json.load(open(q + "/A-11/PheasantNMR/a.json"))["output"].startswith(q + "/")
    with pytest.raises(ValueError, match="exists"):
        pm.import_archive(job["file"], str(tmp / "other"))


def test_export_results_only_then_ask_for_folders(proj):
    tmp, p = proj
    job = _wait(pm.export(p, raw=False))
    assert job["state"] == "done", job["error"]
    shutil.move(str(tmp / "lab"), str(tmp / "lab2"))
    os.makedirs(str(tmp / "other"))
    r = pm.import_archive(job["file"], str(tmp / "other"))
    q = r["project"]
    assert not r["check"]["ok"] and not any(m["found"] for m in r["check"]["members"])
    pm.relink(q, {1: str(tmp / "lab2" / "dataA"), 2: str(tmp / "lab2" / "dataB")})
    assert pm.check(q)["ok"]


def test_unsafe_archive_refused(tmp_path):
    bad = str(tmp_path / "bad.tar")
    with tarfile.open(bad, "w") as tar:
        ti = tarfile.TarInfo("../evil")
        ti.size = 0
        tar.addfile(ti)
    os.makedirs(str(tmp_path / "x"))
    with pytest.raises(ValueError, match="unsafe"):
        pm.import_archive(bad, str(tmp_path / "x"))
