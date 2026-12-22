"""pplib reads the header of the pulse program kept in each experiment: no Bruker text is shipped. The headers below are made up for the test (the same
layout as a TopSpin header: name, avance-version, title, description, $CLASS / $DIM, code with aqseq and quadrature macros)."""
import json
import os

from pheasant_nmr import pplib, trosy

HDR = """;{name}
;avance-version (01/01/26)
;{title}
;3D test sequence
;{desc}
;
;F1(H) -> F3(N,t2) -> F2(Ca,t1) -> F3(N) -> F1(H,t3)
;
;$CLASS=HighRes
;$DIM=3D
;$TYPE=
;$SUBTYPE=
;$COMMENT=

#include <Avance.incl>

aqseq 321

1 ze
2 d1
  F1PH(calph(ph3, +90), caldel(d0, +in0))
  F2EA(calgrad(EA), caldel(d10, +in10))
exit
"""


def _job(tmp_path, sub, name, title, desc, where="pulseprogram"):
    d = tmp_path / sub
    p = d / where
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(HDR.format(name=name, title=title, desc=desc))
    return str(d)


def _fresh(monkeypatch, lib=None):
    monkeypatch.delenv("PHEASANT_NO_PPLIB", raising=False)
    monkeypatch.setenv("HOME", "/nonexistent-home")
    if lib:
        monkeypatch.setenv("PHEASANT_PPLIB", lib)
    else:
        monkeypatch.delenv("PHEASANT_PPLIB", raising=False)
    monkeypatch.setattr(pplib, "_LIB", None)
    pplib._HEAD.clear()


def test_own_header(tmp_path, monkeypatch):
    _fresh(monkeypatch)
    j = _job(tmp_path, "1", "mytrhncagp3d", "TROSY-HNCA", "using TROSY selection")
    e = pplib.entry("mytrhncagp3d", j)
    assert e["title"] == "TROSY-HNCA" and e["flags"]["trosy"] and e["aqseq"] == "321"
    assert e["evolution"]["t1"]["nucleus"] == "13C" and e["evolution"]["t2"]["nucleus"] == "15N"
    assert e["quadrature"] == {"F1": "PH", "F2": "EA"}
    assert pplib.is_trosy("mytrhncagp3d", j) and trosy.is_trosy_program("mytrhncagp3d", j)
    assert "TROSY-HNCA" in pplib.describe("mytrhncagp3d", j) and "aqseq 321" in pplib.describe("mytrhncagp3d", j)


def test_no_peak_selection_is_not_trosy(tmp_path, monkeypatch):
    _fresh(monkeypatch)
    j = _job(tmp_path, "2", "myhncogp3d", "HNCO", "TROSY effect, no active peak selection")
    assert pplib.is_trosy("myhncogp3d", j) is False
    k = _job(tmp_path, "2b", "c13myhsqc.mt", "HSQC", "a laboratory program, silent on the read-out")
    assert pplib.is_trosy("c13myhsqc.mt", k) is None                         # the header is silent: the name rules decide


def test_title_kind_from_own_header(tmp_path, monkeypatch):
    _fresh(monkeypatch)
    j = _job(tmp_path, "3", "xyznoe3d", "NOESY-TROSY", "a NOESY with TROSY read-out")
    assert pplib.title_kind("xyznoe3d", ["1H", "15N"], j) == "NOESY"
    k = _job(tmp_path, "4", "abc.kpw", "HNCACB", "a laboratory copy", where="lists/pp/abc.kpw")      # only the copy under lists/pp
    assert pplib.title_kind("abc.kpw", ["15N", "13C"], k) == "CBCANH"


def test_no_file_no_library(tmp_path, monkeypatch):
    _fresh(monkeypatch)
    d = tmp_path / "5"
    d.mkdir()
    assert pplib.entry("trhncacbgp2h3d", str(d)) is None and pplib.is_trosy("trhncacbgp2h3d", str(d)) is None
    assert "no pulseprogram file" in pplib.describe("trhncacbgp2h3d", str(d))
    assert trosy.is_trosy_program("trhncacbgp2h3d", str(d))                  # the name rules still decide


def test_optional_local_library(tmp_path, monkeypatch):
    lib = tmp_path / "lib.json"
    lib.write_text(json.dumps(dict(programs={"myprog": dict(name="myprog", title="HNCA", description=["TROSY effect, no active peak selection"], flags=dict(trosy=False))})))
    _fresh(monkeypatch, str(lib))
    assert pplib.lookup("myprog.kpw")["name"] == "myprog" and pplib.is_trosy("myprog") is False
    monkeypatch.setenv("PHEASANT_NO_PPLIB", "1")
    assert pplib.lookup("myprog") is None


def test_no_bruker_library_in_package():
    here = os.path.join(os.path.dirname(pplib.__file__), "assets")
    assert not os.path.exists(os.path.join(here, "bruker_pp_library.json"))
