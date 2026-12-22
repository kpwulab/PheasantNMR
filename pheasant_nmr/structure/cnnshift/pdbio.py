"""Backbone of a protein structure from a PDB or mmCIF file (plain or .gz), numpy only: residue names and numbers, phi / psi, B-factor of CA.

Only the first model is read (NMR ensembles: the first model).  A residue counts when it has a CA and a standard amino-acid name; phi / psi
are NaN at chain breaks (C(i-1)-N(i) farther than 2.0 A) and at the ends.  Residue numbers are the author numbers (PDB columns 23-26; mmCIF
auth_seq_id), which is what a shift list is numbered by.  For AF3 / AF2 models the B-factor column is the pLDDT.
"""
from __future__ import annotations

import gzip
import os
import re

import numpy as np

from .readers import AA3, aa_letter


def _dih(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / (np.linalg.norm(b1) + 1e-12)
    v = b0 - (b0 @ b1n) * b1n
    w = b2 - (b2 @ b1n) * b1n
    return float(np.degrees(np.arctan2(np.cross(b1n, v) @ w, v @ w)))


def _text(src):
    if isinstance(src, bytes):
        return src.decode("utf-8", "replace")
    if "\n" not in src and len(src) < 4096 and os.path.isfile(os.path.expanduser(src)):
        p = os.path.expanduser(src)
        with (gzip.open(p, "rt", errors="replace") if p.endswith(".gz") else open(p, errors="replace")) as f:
            return f.read()
    return src


def _atoms_pdb(text):
    """[(chain, resnum, resname, atom, xyz, bfac)] of the first model"""
    out = []
    for ln in text.splitlines():
        if ln.startswith("ENDMDL"):
            break
        if not ln.startswith("ATOM"):
            continue
        alt = ln[16:17]
        if alt not in (" ", "A", "1"):
            continue
        try:
            out.append((ln[21:22].strip() or "A", int(ln[22:26]), ln[17:20].strip(), ln[12:16].strip(),
                        (float(ln[30:38]), float(ln[38:46]), float(ln[46:54])), float(ln[60:66]) if ln[60:66].strip() else float("nan")))
        except ValueError:
            continue
    return out


_TOK = re.compile(r"'[^']*'|\"[^\"]*\"|\S+")


def _atoms_cif(text):
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_" and i + 1 < len(lines) and lines[i + 1].strip().startswith("_atom_site."):
            break
        i += 1
    else:
        return []
    j = i + 1
    tags = []
    while j < len(lines) and lines[j].strip().startswith("_"):
        tags.append(lines[j].strip().split()[0][len("_atom_site."):])
        j += 1
    c = {t: k for k, t in enumerate(tags)}
    pick = lambda *names: next((c[n] for n in names if n in c), None)
    ia, ir, ic, inum = pick("auth_atom_id", "label_atom_id"), pick("auth_comp_id", "label_comp_id"), pick("auth_asym_id", "label_asym_id"), pick("auth_seq_id", "label_seq_id")
    ix, iy, iz, ib = pick("Cartn_x"), pick("Cartn_y"), pick("Cartn_z"), pick("B_iso_or_equiv")
    im, ialt, igrp = pick("pdbx_PDB_model_num"), pick("label_alt_id"), pick("group_PDB")
    if None in (ia, ir, ic, inum, ix, iy, iz):
        return []
    out = []
    model = None
    n = len(tags)
    buf = []
    while j < len(lines):
        ln = lines[j]
        s = ln.strip()
        if s.startswith(("loop_", "data_", "_", "#")) and s != "":
            if s.startswith("#") and not buf:
                j += 1
                continue
            break
        buf += [x.strip("'\"") for x in _TOK.findall(ln)]
        while len(buf) >= n:
            r, buf = buf[:n], buf[n:]
            if igrp is not None and r[igrp] != "ATOM":
                continue
            if im is not None:
                if model is None:
                    model = r[im]
                elif r[im] != model:
                    return out
            if ialt is not None and r[ialt] not in (".", "?", "A", "1"):
                continue
            try:
                out.append((r[ic], int(r[inum]), r[ir], r[ia], (float(r[ix]), float(r[iy]), float(r[iz])), float(r[ib]) if ib is not None else float("nan")))
            except ValueError:
                continue
        j += 1
    return out


def read_backbone(src, chain=None):
    """dict(chain, chains, names (3-letter), one (letters, X for unknown), nums, phi, psi, bfac) of one protein chain (default: the first)"""
    text = _text(src)
    atoms = _atoms_cif(text) if ("_atom_site." in text and "loop_" in text) else _atoms_pdb(text)
    if not atoms:
        raise ValueError("no ATOM records found in the structure file")
    chains = []
    res = {}
    for ch, num, rn, an, xyz, b in atoms:
        if rn.upper() not in AA3 and rn.upper() not in ("UNK",):
            continue
        d = res.setdefault(ch, {})
        r = d.setdefault((num, rn.upper()), {})
        if an in ("N", "CA", "C") and an not in r:
            r[an] = np.array(xyz)
            if an == "CA":
                r["b"] = b
        if ch not in chains and an == "CA":
            chains.append(ch)
    if not chains:
        raise ValueError("no protein residues with a CA atom in the structure file")
    use = chain if chain else chains[0]
    if use not in res or use not in chains:
        raise ValueError("chain %s not found (protein chains: %s)" % (use, ", ".join(chains)))
    items = [(k, v) for k, v in res[use].items() if "CA" in v]
    n = len(items)
    xyz = np.full((n, 3, 3), np.nan)
    bf = np.full(n, np.nan)
    for i, (k, v) in enumerate(items):
        for a, nm in enumerate(("N", "CA", "C")):
            if nm in v:
                xyz[i, a] = v[nm]
        bf[i] = v.get("b", float("nan"))
    phi = np.full(n, np.nan)
    psi = np.full(n, np.nan)
    for i in range(1, n):
        if np.isfinite(xyz[i - 1, 2]).all() and np.isfinite(xyz[i]).all() and np.linalg.norm(xyz[i - 1, 2] - xyz[i, 0]) < 2.0:
            phi[i] = _dih(xyz[i - 1, 2], xyz[i, 0], xyz[i, 1], xyz[i, 2])
    for i in range(n - 1):
        if np.isfinite(xyz[i, 2]).all() and np.isfinite(xyz[i + 1]).all() and np.linalg.norm(xyz[i, 2] - xyz[i + 1, 0]) < 2.0:
            psi[i] = _dih(xyz[i, 0], xyz[i, 1], xyz[i, 2], xyz[i + 1, 0])
    names = [k[1] for k, _ in items]
    return dict(chain=use, chains=chains, names=names, one=[aa_letter(x) or "X" for x in names], nums=np.array([k[0] for k, _ in items]),
                phi=phi, psi=psi, bfac=bf)
