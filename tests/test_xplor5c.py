"""Method 5c (structure/xplor5c): the annealing protocol of Pheasant NMR with the files of a run, the default SMP, the method labels, and the exclusion between cycles (r^-6 sum, the
same count as Xplor-NIH's own .viols; nothing left out with fewer than EXCL_MIN structures). Xplor-NIH itself is not needed."""
import importlib
import json
import os
import sys

from pheasant_nmr.structure.xplor5c import service as X5
from pheasant_nmr.structure.calc3d import service as C


def test_fold_script_files_and_no_rdc():
    t = X5._fold_script(150, "../seq.txt", "../noe_hbond.tbl", "../torsion.tbl", "resid 4:80")
    assert "N_STRUCTURES = 3 if QUICK else 150" in t and 'SEQUENCE_FILE = "../seq.txt"' in t and '"../noe_hbond.tbl"' in t and '"../torsion.tbl"' in t and '"resid 4:80"' in t
    assert "rdcPotTools" not in t and "create_RDCPot" not in t and "Ub-NOE" not in t and "@NOEFILE@" not in t and "@GYRSEL@" not in t


def test_physical_cores_and_default():
    n = X5.physical_cores()
    assert 1 <= n <= (os.cpu_count() or n)


def test_method_labels():
    assert C.method_of({"mode": "template"}) == "5a"
    assert C.method_of({"mode": "abinitio"}) == "5b"
    assert C.method_of({"mode": "template", "engine": "xplor-nih fold.py"}) == "5a Xplor"


def _pdb(coords):
    """two residues: 1 HA, 2 H (amide) at the given positions"""
    out = []
    for k, ((res, name, rn), xyz) in enumerate(zip([(1, "HA", "ALA"), (2, "H", "GLY")], coords)):
        out.append("ATOM  %5d  %-3s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00           H" % (k + 1, name, rn, res, *xyz))
    return "\n".join(out)


def test_exclusion(tmp_path, monkeypatch):
    json.dump(dict(source=str(tmp_path), n=4, cycles=2, top=4), open(tmp_path / "setup.json", "w"))
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path)])
    W = importlib.reload(importlib.import_module("pheasant_nmr.structure.xplor5c.worker"))
    tbl = tmp_path / "t.tbl"
    tbl.write_text("assign (resid 1 and name HA) (resid 2 and (name HN or name H)) 3.00 1.20 0.00\n"
                   "! NOE restraints of Pheasant NMR (x, backbone H-bonds)\nassign (resid 2 and (name HN or name H)) (resid 1 and name HA) 2.40 0.70 0.00\n")
    near, far = _pdb([(0, 0, 0), (2.5, 0, 0)]), _pdb([(0, 0, 0), (4.0, 0, 0)])
    V = W.consistent_violations([far, far, near, near], str(tbl))
    assert len(V) == 1                                              # the H-bond part is not checked
    share, vmax, _ = V[0]
    assert abs(share - 0.5) < 1e-9 and abs(vmax - 1.0) < 1e-6
    out = tmp_path / "t2.tbl"
    rows = W.exclude([far] * 4, str(tbl), str(out), 1)            # 4 < EXCL_MIN: nothing left out, the same table
    assert rows == [] and out.read_text() == tbl.read_text()
    rows = W.exclude([far] * W.EXCL_MIN, str(tbl), str(out), 1)
    assert len(rows) == 1 and out.read_text().count("! excluded after cycle 1") == 1
