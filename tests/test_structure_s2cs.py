"""Structure > Shift prediction (S2CS): the service on a synthetic helix. Needs a model file (S2CS*.npz, see s2cs_service.search_dirs()); without one only the 'no model' behaviour is checked."""
import csv
import io
import math
import os
import sys

import numpy as np
import pytest

from pheasant_nmr.structure import s2cs_service as sv
from pheasant_nmr.structure.s2cs.atoms import PREDICTED_ATOMS


def helix_pdb(n=24, chain="A"):
    """an idealised alpha helix (N, CA, C, O, CB of every residue), only to exercise the code"""
    seq = ["ALA", "LEU", "GLU", "LYS", "VAL", "ASP", "PHE", "SER", "ILE", "ARG", "GLY", "THR"] * 4
    lines, k = [], 1
    for i in range(n):
        ang = math.radians(100 * i)
        z = 1.5 * i
        def pt(r, da, dz):
            return (r * math.cos(ang + math.radians(da)), r * math.sin(ang + math.radians(da)), z + dz)
        atoms = [("N", pt(1.6, -35, -0.8)), ("CA", pt(2.3, 0, 0.0)), ("C", pt(1.9, 30, 0.9)), ("O", pt(2.2, 38, 1.9)), ("CB", pt(3.3, 8, -0.4))]
        for nm, (x, y, zz) in atoms:
            if nm == "CB" and seq[i % 12] == "GLY":
                continue
            lines.append("ATOM  %5d %-4s %3s %s%4d    %8.3f%8.3f%8.3f  1.00 20.00           %s" % (k, " " + nm if len(nm) < 4 else nm, seq[i % 12], chain, i + 1, x, y, zz, nm[0]))
            k += 1
    return "\n".join(lines) + "\nEND\n"


def test_no_model_is_not_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv("PHEASANT_MODELS", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PHEASANT_S2CS_MODEL", raising=False)
    monkeypatch.setattr(sv, "search_dirs", lambda: [str(tmp_path)])
    s = sv.status()
    assert s["ok"] is False and s["searched"] == [str(tmp_path)]
    with pytest.raises(FileNotFoundError):
        sv.load()


needs_model = pytest.mark.skipif(not sv.find_models(), reason="no S2CS model file found")


def two_chains():
    return helix_pdb(24, "A") + helix_pdb(20, "B").replace("END\n", "")


@needs_model
def test_predict_helix_numpy_only():
    had_torch = "torch" in sys.modules                                                       # another test (the 4D IST) may have imported it already
    r = sv.predict(helix_pdb(), source="crystal", ph=6.5, temp=298.0)
    assert had_torch or "torch" not in sys.modules or os.environ.get("ALLOW_TORCH")          # the service must not need PyTorch
    assert r["n_residues"] == 24 and r["chain"] == "A"
    ca = np.array([x["shifts"]["CA"][0] for x in r["residues"]])
    h = np.array([x["shifts"]["H"][0] for x in r["residues"] if "H" in x["shifts"]])
    assert np.all(np.isfinite(ca)) and 40 < ca.min() and ca.max() < 70
    assert 6.5 < h.mean() < 9.5
    assert all(s > 0 for x in r["residues"] for _, s in x["shifts"].values())               # a sigma for every value


@needs_model
def test_only_atoms_that_exist_and_backbone_mode():
    r = sv.predict(helix_pdb(), atoms_mode="all")
    for x in r["residues"]:
        assert set(x["shifts"]) <= set(PREDICTED_ATOMS[x["one"]])
    gly = next(x for x in r["residues"] if x["name"] == "GLY")
    assert "CB" not in gly["shifts"] and "HA" in gly["shifts"]
    b = sv.predict(helix_pdb(), atoms_mode="backbone")
    assert all(set(x["shifts"]) <= set(sv.BACKBONE) for x in b["residues"]) and b["atoms"] == [a for a in sv.BACKBONE if a in b["atoms"]]
    assert sum(len(x["shifts"]) for x in r["residues"]) > 2 * sum(len(x["shifts"]) for x in b["residues"])


@needs_model
def test_deterministic_and_chain_selection():
    a = sv.predict(helix_pdb(), source="boltz")
    b = sv.predict(helix_pdb(), source="boltz")
    assert a["residues"] == b["residues"]
    info = sv.inspect(two_chains(), "x.pdb")
    assert [c["id"] for c in info["chains"]] == ["A", "B"] and any("choose the chain" in w for w in info["warnings"])
    with pytest.raises(ValueError, match="choose the chain"):
        sv.predict(two_chains())
    with pytest.raises(ValueError, match="not found"):
        sv.predict(two_chains(), chain="Z")
    r = sv.predict(two_chains(), chain="B")
    assert r["chain"] == "B" and r["n_residues"] == 20 and any("chain B of 2" in w for w in r["warnings"])


@needs_model
def test_rama_ss_and_run_export(tmp_path):
    r = sv.predict(helix_pdb())
    assert r["rama_summary"]["n"] >= 20 and all(x["ss3"] in "HEL" for x in r["residues"])
    run = sv.run(str(tmp_path), dict(structure=dict(text=helix_pdb(), name="h.pdb"), atoms="all"))
    assert run["inputs"]["structure"] == "h.pdb"
    assert sv.load_result(str(tmp_path))["result"]["n_residues"] == 24
    text, mime, fn = sv.export(str(tmp_path), "csv")
    rows = list(csv.reader(io.StringIO(text)))
    assert fn.endswith(".csv") and len(rows) > 24 * 5 and rows[0][0:3] != [] and "CA" in text
    nef, _, fn = sv.export(str(tmp_path), "nef")
    assert fn.endswith(".nef") and "save_nef_chemical_shift_list" in nef and "HB%" in nef and "HAx" in nef
    with pytest.raises(ValueError):
        sv.export(str(tmp_path), "xml")


def test_nef_names():
    sh = {"HB2": (1.4, .1), "HB3": (1.5, .1), "HG2": (1.2, .1), "HG3": (1.3, .1), "CA": (55.0, .5)}
    assert [a for a, _, _ in sv.nef_atoms("ALA", {"HB2": (1.0, .1), "HB3": (1.2, .1)})] == ["HB%"]
    assert dict((a, v) for a, v, _ in sv.nef_atoms("ALA", {"HB2": (1.0, .1), "HB3": (1.2, .1)}))["HB%"] == 1.1
    assert [a for a, _, _ in sv.nef_atoms("GLU", sh)] == ["HBx", "HBy", "HGx", "HGy", "CA"]
    assert [a for a, _, _ in sv.nef_atoms("GLY", {"HA": (3.9, .1)})] == ["HAx", "HAy"]
    assert [a for a, _, _ in sv.nef_atoms("LEU", {"HD21": (.8, .1), "HD22": (.9, .1)})] == ["HD2%"]


@needs_model
def test_ph_and_cys_state_inputs():
    takes = {m["name"]: m for m in sv.status()["models"]}
    m = next(iter(takes.values()))
    pdb = helix_pdb().replace(" SER A", " CYS A")
    cb = lambda r: np.array([x["shifts"]["CB"][0] for x in r["residues"] if x["name"] == "CYS"])
    a = sv.predict(pdb, cys="reduced")
    b = sv.predict(pdb, cys="oxidised")
    c = sv.predict(pdb, cys="structure")
    with pytest.raises(ValueError, match="cys must"):
        sv.predict(pdb, cys="maybe")
    if m["takes_cys_state"]:
        assert np.abs(cb(a) - cb(b)).mean() > 3.0 and b["cys"] == "oxidised"        # reduced about 29 ppm, oxidised about 40 ppm
        assert np.abs(cb(c) - cb(a)).max() < 1e-6                                   # no S-S bond in the helix: "structure" = all reduced
        p1, p2 = sv.predict(helix_pdb(), ph=5.0), sv.predict(helix_pdb(), ph=8.0)
        d = max(abs(x["shifts"]["CB"][0] - y["shifts"]["CB"][0]) for x, y in zip(p1["residues"], p2["residues"]) if x["name"] == "GLU")
        assert m["takes_ph"] and d > 0.0
    else:
        assert np.abs(cb(a) - cb(b)).max() < 1e-6


def test_disulfides_found_by_sg_distance():
    at = [("A", 3, "CYS", "SG", (0, 0, 0), 1), ("A", 5, "CYS", "SG", (0, 2.0, 0), 1), ("A", 10, "CYS", "SG", (2.03, 0, 0), 1), ("A", 30, "CYS", "SG", (9, 0, 0), 1)]
    got = sv.disulfides(at, [3, 5, 6, 7, 8, 10, 30])
    assert [(b["a"], b["b"]) for b in got] == [(3, 10)]                  # 3-5 is 2.0 A but 1 residue apart (not a bond); 30 is far


def test_poky_names_and_format():
    sh = {"HB2": (1.0, .1), "HB3": (1.2, .3), "CA": (52.0, .5), "N": (120.0, 2.0)}
    assert [(a, round(v, 3)) for a, v, _ in sv.poky_atoms("ALA", sh)] == [("HB", 1.1), ("CA", 52.0), ("N", 120.0)]
    assert [a for a, _, _ in sv.poky_atoms("GLY", {"HA": (3.9, .1), "CA": (45.0, .5)})] == ["HA2", "HA3", "CA"]
    assert [a for a, _, _ in sv.poky_atoms("LEU", {"HD21": (.8, .1), "HD22": (.9, .1), "HB2": (1.6, .1), "HB3": (1.7, .1)})] == ["HD2", "HB2", "HB3"]
    res = dict(chain="A", residues=[dict(num=2, name="PRO", one="P", shifts={"CA": (65.68, .057), "C": (178.185, .3)}), dict(num=10, name="GLY", one="G", shifts={"H": (8.1, .2), "HA": (3.9, .1)})])
    lines = sv.to_poky(res).splitlines()
    assert lines[0].split() == ["Group", "Atom", "Nuc", "Shift", "SDev", "Assignments"] and lines[1] == ""
    assert lines[2].split() == ["P2", "CA", "13C", "65.680", "0.057", "0"]
    assert lines[4].split() == ["G10", "H", "1H", "8.100", "0.200", "0"] and [l.split()[1] for l in lines[4:]] == ["H", "HA2", "HA3"]


@needs_model
def test_poky_export_of_a_run(tmp_path):
    sv.run(str(tmp_path), dict(structure=dict(text=helix_pdb(), name="h.pdb"), atoms="all"))
    text, mime, fn = sv.export(str(tmp_path), "poky")
    assert fn.endswith(".list") and text.splitlines()[0].startswith("Group") and "13C" in text and "15N" in text and "1H" in text
    rows = [l.split() for l in text.splitlines()[2:]]
    assert all(len(r) == 6 and r[2] in ("1H", "13C", "15N") for r in rows) and any(r[0] == "A1" and r[1] == "HB" for r in rows)       # the methyl of Ala is one atom
