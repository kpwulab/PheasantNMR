import os

import pytest

from pheasant_nmr import exportsave


def test_export_save_in_project(tmp_path):
    p = exportsave.save(str(tmp_path), "../../x/peaks.csv", b"a,b\n")
    assert p == os.path.join(str(tmp_path), "export", "peaks.csv")          # no way out of the project's export folder
    q = exportsave.save(str(tmp_path), "peaks.csv", b"c\n")
    assert os.path.basename(q) == "peaks (2).csv"                          # an earlier export is never overwritten
    assert open(p, "rb").read() == b"a,b\n" and open(q, "rb").read() == b"c\n"
    assert exportsave.safe_name("") == "pheasant-export"
    with pytest.raises(ValueError):
        exportsave.save("", "a.csv", b"")


def test_full_report_sections():
    from pheasant_nmr.autoassign import fullreport
    rows = [dict(residue=i, aa=a, N=120.0 if a != "P" else None, H=8.0 if a != "P" else None, CA=55.0, CB=30.0, CO=175.0, p=pp, cls="x", score=pp or 0.0, basis="backbone", pa={})
            for i, (a, pp) in enumerate([("M", 0.99), ("K", 0.85), ("P", None), ("A", 0.3), ("G", None)], 1)]
    run = dict(saved="now", inputs=dict(sequence="MKPAG", first=1, predictor="random coil", lists=[dict(job="1", kind="HSQC")], options={}),
               result=dict(rows=rows, numbers={}, noesy=None, sidechain=None, calibration="", offsets={}, warnings=[], n_roots=4))
    t = fullreport.full_report(run, "x")
    for sec in ("INPUTS", "SUMMARY", "BACKBONE", "SIDE CHAINS", "NOESY (autoNOE)", "CALIBRATION", "EVERY RESIDUE"):
        assert sec in t
    assert "Side chains  not run" in t and "NOESY        not run" in t
