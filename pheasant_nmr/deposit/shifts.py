"""The chemical shifts that go into the deposition files: from the assignment the structure calculation used (``setup.json`` of the run) and the side-chain NH2 of the
project's SpinWeave result. Each atom: (residue, residue name, IUPAC atom name, value, NEF name, NMR-STAR ambiguity code, element, isotope, error). The error (NMR-STAR Val_err, NEF
value_uncertainty;) is the SD over the observations of a backbone atom in the backbone spectra (n >= 2); otherwise unknown.

Naming (no stereo-specific assignment is made by Pheasant): the two protons of a CH2 (tags x / y), the methyls of Leu (CD1 / CD2) and Val (CG1 / CG2) and the NH2 protons are
pairs that are not told apart: NMR-STAR uses the IUPAC names (HB2 / HB3, HD11-13 / HD21-23 ...) with ambiguity code 2, NEF the x / y names (HBx / HBy, CDx / CDy, HDx% / HDy%);
a methyl has its three protons in NMR-STAR and one ``%`` name in NEF. A pair that the structure calculation decided (stereospecific swap, 0.8.0) and the user confirmed
(``stereo`` = 1 on its side-chain rows, ``calc3d.stereo.apply_to_result``) is stereospecific: ambiguity code 1, the IUPAC names in NEF too."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")
METHYL = {("ALA", "CB"), ("ILE", "CG2"), ("ILE", "CD1"), ("THR", "CG2"), ("MET", "CE"), ("LEU", "CD1"), ("LEU", "CD2"), ("VAL", "CG1"), ("VAL", "CG2")}
PAIRED_METHYL = {("LEU", "CD1"): "x", ("LEU", "CD2"): "y", ("VAL", "CG1"): "x", ("VAL", "CG2"): "y"}       # not stereo-specific: x / y in NEF, ambiguity 2 in NMR-STAR
MIN_P = 0.8


def _atom(res, rn, name, val, nef, amb, el, err=None):
    iso = {"H": 1, "C": 13, "N": 15}[el]
    return dict(res=int(res), resname=rn, atom=name, value=round(float(val), 3), nef=nef, amb=int(amb), element=el, isotope=iso, err=None if err is None else round(float(err), 3))


def _sd(row: dict, atom: str):
    """the SD of the atom over its observations in the backbone spectra (``stats``, n - 1;), or None with fewer than two observations"""
    x = (row.get("stats") or {}).get(atom) or {}
    return x.get("sd") if (x.get("n") or 0) >= 2 and x.get("sd") is not None else None


def collect(setup: dict, project: Optional[str] = None, min_p: float = MIN_P) -> Dict:
    """``setup``: the run's ``setup.json``. Returns dict(atoms=[...], left_out=dict(tentative=[...], low_p=n), nh2=n)."""
    seq, first = setup["sequence"], int(setup["first"])
    a = setup.get("assigned") or {}
    rn = lambda r: THREE.get(seq[r - first], "UNK") if 0 <= r - first < len(seq) else "UNK"
    atoms, have = [], set()
    tentative, low = [], 0

    def add(x):
        k = (x["res"], x["atom"])
        if k not in have:
            have.add(k)
            atoms.append(x)
    for r in a.get("rows", []):
        res = int(r["residue"])
        if r.get("tentative"):
            tentative.append("%s%d" % (r.get("aa", ""), res))
            continue
        pa = r.get("pa") or {}
        p = r.get("p")
        if r.get("N") is not None:
            if (p or 0) >= min_p:
                add(_atom(res, rn(res), "N", r["N"], "N", 1, "N", _sd(r, "N")))
                add(_atom(res, rn(res), "H", r["H"], "H", 1, "H", _sd(r, "H")))
            else:
                low += 1
        for k, name in (("CA", "CA"), ("CB", "CB"), ("CO", "C")):
            v = r.get(k)
            if v is not None and (pa.get(k) if pa.get(k) is not None else (p or 0)) >= min_p and not (name == "CB" and seq[res - first] == "G"):
                add(_atom(res, rn(res), name, v, name, 1, "C", _sd(r, k)))
    tent_res = {int(t[1:]) if t[1:].lstrip("-").isdigit() else None for t in tentative}
    for x in (a.get("sidechain") or {}).get("rows", []):
        res, car, tag, p = int(x["residue"]), x["carbon"], x.get("tag") or "", x.get("p")
        if res in tent_res or p is None or p < min_p or x.get("C") is None:
            continue
        name3 = rn(res)
        pm = PAIRED_METHYL.get((name3, car))
        if x.get("stereo") == 1:                                                # decided by the structure calculation and confirmed: stereospecific
            pm = None
        add(_atom(res, name3, car, x["C"], car if pm is None else car[:-1] + pm, 2 if pm else 1, "C"))      # CA / CB of the backbone step are kept when they are there
        if x.get("H") is None:
            continue
        base = "H" + car[1:]
        if (name3, car) in METHYL:
            for i in (1, 2, 3):
                add(_atom(res, name3, base + str(i), x["H"], (base[:-1] + pm + "%") if pm else base + "%", 2 if pm else 1, "H"))
        elif tag in ("x", "y"):
            nm = base + {"x": "2", "y": "3"}[tag]
            st1 = x.get("stereo") == 1
            add(_atom(res, name3, nm, x["H"], nm if st1 else base + tag, 1 if st1 else 2, "H"))
        else:
            add(_atom(res, name3, base, x["H"], base, 1, "H"))
    n_nh2 = 0
    if project:                                                                  # the side-chain NH2 of SpinWeave (only the confident ones were given a residue)
        try:
            sw = json.load(open(os.path.join(project, "PheasantNMR", "autoassign.json")))["result"].get("nh2") or []
        except (OSError, ValueError, KeyError):
            sw = []
        for x in sw:
            if not x.get("residue") or (x.get("p") or 0) < min_p or x.get("residue") in tent_res:
                continue
            res, (nat, h1, h2) = int(x["residue"]), x["atoms"]
            name3 = rn(res)
            add(_atom(res, name3, nat, x["N"], nat, 1, "N"))
            add(_atom(res, name3, h1, x["H1"], h1[:-1] + "x", 2, "H"))
            add(_atom(res, name3, h2, x["H2"], h2[:-1] + "y", 2, "H"))
            n_nh2 += 1
    order = {"N": 0, "H": 1, "C": 2, "CA": 3, "HA": 4, "CB": 5}
    atoms.sort(key=lambda z: (z["res"], order.get(z["atom"], 9), z["atom"]))
    return dict(atoms=atoms, left_out=dict(tentative=tentative, below_threshold=low), nh2=n_nh2, min_p=min_p)
