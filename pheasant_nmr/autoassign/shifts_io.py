"""An assigned chemical shift table (nuclei shifts of a protein) as the input of autoNOE when SpinWeave has not made it: NEF, BMRB NMR-STAR, a Sparky / Poky resonance list, or a CSV.

``read_shifts(text)`` returns ``(shifts, resnames, notes)``: ``shifts[(residue number, atom)] = ppm`` with the IUPAC atom names of the table (``HB2``, ``HB3``, ``HG21`` ...), ``resnames`` the
three-letter names the table gives. ``to_result(shifts, seq, first)`` puts the table in the form of a SpinWeave result (``rows`` + ``sidechain``), so that everything that works on the assigned atoms of
SpinWeave (``writeback.Assigned``, the NOESY assignment) works on it: every atom of the table is taken as certain (probability 1).
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

from . import sidechain13c as S13

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
       "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
_RESIDUE = re.compile(r"^(?P<r>[A-Za-z]{1,3}?)(?P<n>\d+)$")


def _loop_rows(text: str, prefix: str, cols: List[str]) -> List[List[str]]:
    """The rows of the loop whose tags start with ``prefix`` (a NEF / STAR loop): the values of the columns named in ``cols`` (the part after the prefix, first match)."""
    lines = text.splitlines()
    out: List[List[str]] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            j, tags = i + 1, []
            while j < len(lines) and lines[j].strip().startswith("_"):
                tags.append(lines[j].strip())
                j += 1
            if tags and tags[0].startswith(prefix):
                idx = []
                for c in cols:
                    k = next((n for n, t in enumerate(tags) if t[len(prefix):].lower() == c.lower()), None)
                    idx.append(k)
                while j < len(lines) and lines[j].strip() != "stop_" and not lines[j].strip().startswith(("loop_", "save_", "_")):
                    p = lines[j].split()
                    if p and not p[0].startswith("#") and len(p) >= len(tags):
                        out.append([p[k] if k is not None else "" for k in idx])
                    j += 1
                i = j
                continue
        i += 1
    return out


def _clean(atom: str) -> str:
    a = atom.strip().strip('"')
    return {"HN": "H"}.get(a.upper(), a)


def read_shifts(text: str, fmt: str = "") -> Tuple[Dict[Tuple[int, str], float], Dict[int, str], List[str]]:
    notes: List[str] = []
    shifts: Dict[Tuple[int, str], float] = {}
    names: Dict[int, str] = {}
    t = text or ""
    if "_nef_chemical_shift." in t:
        rows = _loop_rows(t, "_nef_chemical_shift.", ["sequence_code", "residue_name", "atom_name", "value"])
        notes.append("NEF chemical shift list")
    elif "_Atom_chem_shift." in t:
        rows = _loop_rows(t, "_Atom_chem_shift.", ["Comp_index_ID", "Comp_ID", "Atom_ID", "Val"])
        if not rows:
            rows = _loop_rows(t, "_Atom_chem_shift.", ["Seq_ID", "Comp_ID", "Atom_ID", "Val"])
        notes.append("BMRB NMR-STAR chemical shift list")
    else:
        rows = []
        for ln in t.splitlines():
            p = ln.replace(",", " ").split()
            if len(p) >= 4 and p[0].lower() in ("resnum", "residue", "res"):
                continue                                                                    # the header of a CSV
            if len(p) >= 4 and p[0].isdigit() and p[1].isalpha():                           # CSV: resnum,resname,atom,shift
                try:
                    rows.append([p[0], p[1], p[2], p[3]]); continue
                except ValueError:
                    pass
            if len(p) >= 4 and _RESIDUE.match(p[0]):                                       # Sparky / Poky resonance list: Group Atom Nuc Shift ...
                m = _RESIDUE.match(p[0])
                try:
                    float(p[3])
                except ValueError:
                    continue
                rows.append([m["n"], m["r"], p[1], p[3]])
        notes.append("residue list (CSV / Sparky / Poky)")
    for n, rn, atom, val in rows:
        try:
            num, v = int(n), float(val)
        except ValueError:
            continue
        a = _clean(atom)
        if a.endswith("%"):                                                                 # a methyl as one atom: HB% -> HB1 HB2 HB3 are not told apart: store as the group
            a = a[:-1] + "1"
        shifts[(num, a)] = v
        names.setdefault(num, rn.upper() if len(rn) == 3 else next((k for k, x in AA3.items() if x == rn.upper()), rn.upper()))
    if not shifts:
        raise ValueError("no chemical shifts found: give a NEF or BMRB NMR-STAR file, a Sparky / Poky resonance list or a CSV (resnum, resname, atom, shift)")
    return shifts, names, notes


def _protons_of(shifts: dict, res: int, carbon: str, aa: str):
    """The proton atoms of ``res`` that sit on ``carbon``: [(name, value)] in the order of the names."""
    pre = "H" + carbon[1:]
    out = []
    for (r, a), v in shifts.items():
        if r == res and a.startswith(pre) and re.fullmatch(r"[0-9xy]*", a[len(pre):]) and a[0] == "H":
            out.append((a, v))
    # a name of another carbon of the same residue that starts the same (Leu CG 'HG' against CD1 'HD1') is not possible: the names differ in the second letter; the digit rule separates HG1x of Ile / Val
    return sorted(out)


def to_result(shifts: dict, names: dict, seq: str, first: int = 1) -> Tuple[dict, List[str]]:
    """The table in the form of a SpinWeave result: ``rows`` (one per residue: N, H, CA, CB, CO with probability 1) and ``sidechain.rows`` (every aliphatic CH atom with its carbon and proton).
    Returns ``(result, warnings)``: a residue name of the table that is not the residue of the sequence is reported (and its shifts are kept)."""
    warn: List[str] = []
    rows, sc = [], []
    for j, aa in enumerate(seq):
        res = first + j
        rn = names.get(res)
        if rn and AA3.get(rn, aa) != aa:
            warn.append("residue %d: the table says %s, the sequence %s" % (res, rn, aa))
        N, H = shifts.get((res, "N")), shifts.get((res, "H"))
        have = N is not None and H is not None and aa != "P"
        row = dict(residue=res, aa=aa, root=None, N=N if have else None, H=H if have else None, p=1.0 if have else None, cls="", consensus=None, CA=shifts.get((res, "CA")), CB=shifts.get((res, "CB")),
                   CO=shifts.get((res, "C")), pa={})
        for k in ("CA", "CB", "CO"):
            if row[k] is not None:
                row["pa"][k] = 1.0
        rows.append(row)
        for carbon, nH in S13.CH[aa].items():
            c = shifts.get((res, carbon))
            pr = _protons_of(shifts, res, carbon, aa)
            if c is None or not pr:
                continue
            thr = S13.THREE[aa]
            if nH == 2:
                if len(pr) >= 2:
                    vals = [("x", pr[0][1]), ("y", pr[1][1])]
                else:
                    vals = [("x", pr[0][1])]
            elif nH == 3:
                vals = [("", sum(v for _, v in pr) / len(pr))]
            else:
                vals = [("", pr[0][1])]
            for tag, h in vals:
                sc.append(dict(residue=res, resname=thr, carbon=carbon, tag=tag, C=float(c), H=float(h), p=1.0, supported=None, prior_C=None, prior_H=None))
    return dict(rows=rows, sidechain=dict(rows=sc)), warn
