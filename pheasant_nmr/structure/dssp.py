"""Secondary structure of a structure file by the hydrogen-bond rules of Kabsch and Sander (DSSP), numpy only; the reference with which a secondary structure predicted from shifts is compared.

Written from the published definition (W. Kabsch, C. Sander, Biopolymers 22, 2577, 1983): the amide hydrogen is put 1.0 A from N, opposite to the C=O of the preceding residue; the
electrostatic energy E = 0.084 * 332 * (1/r(O,N) + 1/r(C,H) - 1/r(O,H) - 1/r(C,N)) kcal/mol of a CO...NH pair is a hydrogen bond below -0.5; an n-turn is a bond between CO(i) and NH(i+n);
H (alpha helix) = 4-turns at i-1 and i (residues i ... i+3), G (3-10) the same with 3-turns, I (pi) with 5-turns; a parallel or antiparallel bridge is a pair of bonds in the patterns of the paper, a ladder
is two or more consecutive bridges of one kind: E = a residue in a ladder, B = an isolated bridge. Priority H > B > E > G > I as in DSSP. Three states for the comparison: H, G, I -> helix;
E, B -> strand; the rest -> loop. Nothing is shown for a residue without N, CA, C and O (O is placed from CA, C and the next N when it is missing) or after a chain break.

``assign(src, chain=None)`` -> dict(nums, one, dssp (8 letters), ss3 ("H" / "E" / "L" per residue), chain). Checked against ``mkdssp`` (tests/check_dssp_vs_mkdssp.py).
"""
from __future__ import annotations

import numpy as np

from .cnnshift import pdbio, readers


def _residues(src, chain=None):
    """[dict(num, name, N, CA, C, O or None)] of the first chain (or ``chain``) of a PDB / mmCIF file, in file order."""
    text = pdbio._text(src)
    atoms = pdbio._atoms_cif(text) if ("_atom_site." in text) else pdbio._atoms_pdb(text)
    res, order, ch0 = {}, [], None
    for ch, num, name, atom, xyz, _b in atoms:
        if readers.aa_letter(name) == "" and name.upper() not in readers.AA3:
            continue
        if ch0 is None:
            ch0 = ch
        if (chain or ch0) != ch:
            continue
        key = (ch, num)
        if key not in res:
            res[key] = dict(num=num, name=name.upper(), chain=ch)
            order.append(key)
        if atom in ("N", "CA", "C", "O"):
            res[key].setdefault(atom, np.array(xyz, float))
    return [res[k] for k in order if all(a in res[k] for a in ("N", "CA", "C"))], (chain or ch0)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def assign(src, chain=None):
    R, ch = _residues(src, chain)
    n = len(R)
    out = dict(nums=[r["num"] for r in R], one=[readers.aa_letter(r["name"]) or "X" for r in R], chain=ch)
    if n < 5:
        out.update(dssp="".join("-" for _ in R), ss3="".join("L" for _ in R))
        return out
    N = np.array([r["N"] for r in R])
    CA = np.array([r["CA"] for r in R])
    C = np.array([r["C"] for r in R])
    linked = np.array([False] + [np.linalg.norm(C[i - 1] - N[i]) < 2.0 for i in range(1, n)])        # residue i is bonded to i - 1
    O = np.zeros((n, 3))
    hasO = np.zeros(n, bool)
    for i, r in enumerate(R):
        if r.get("O") is not None:
            O[i], hasO[i] = r["O"], True
        elif i + 1 < n and linked[i + 1]:                                                      # a missing O: in the plane of CA, C and the next N, pointing away from both
            O[i], hasO[i] = C[i] + 1.231 * _unit(_unit(C[i] - CA[i]) + _unit(C[i] - N[i + 1])), True
    H = np.full((n, 3), np.nan)
    for i in range(1, n):
        if linked[i] and hasO[i - 1]:
            H[i] = N[i] + _unit(C[i - 1] - O[i - 1])
    # hb[a, b]: the C=O of residue a is hydrogen bonded to the N-H of residue b
    hb = np.zeros((n, n), bool)
    for b in range(1, n):
        if np.isnan(H[b, 0]):
            continue
        for a in range(n):
            if abs(a - b) < 2 or not hasO[a]:
                continue
            r_on, r_ch, r_oh, r_cn = (np.linalg.norm(O[a] - N[b]), np.linalg.norm(C[a] - H[b]), np.linalg.norm(O[a] - H[b]), np.linalg.norm(C[a] - N[b]))
            if min(r_on, r_ch, r_oh, r_cn) < 0.5:
                continue
            e = 0.084 * 332.0 * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn)
            hb[a, b] = e < -0.5
    s = ["-"] * n

    def turn(k):
        t = np.zeros(n, bool)
        for i in range(n - k):
            t[i] = hb[i, i + k] and bool(linked[i + 1:i + k + 1].all())
        return t
    sets = {}
    for k, letter in ((4, "H"), (3, "G"), (5, "I")):                                          # a helix of n-turns: turns at i - 1 and i mark the residues i ... i + n - 1
        t, m = turn(k), set()
        for i in range(1, n - k):
            if t[i - 1] and t[i]:
                m.update(range(i, i + k))
        sets[letter] = m
    # bridges
    par, anti = set(), set()
    for i in range(1, n - 1):
        for j in range(i + 3, n - 1):
            if (hb[i - 1, j] and hb[j, i + 1]) or (hb[j - 1, i] and hb[i, j + 1]):
                par.add((i, j))
            if (hb[i, j] and hb[j, i]) or (hb[i - 1, j + 1] and hb[j - 1, i + 1]):
                anti.add((i, j))
    ladder, bridge = set(), set()
    for (i, j) in par:
        bridge.update((i, j))
        if (i + 1, j + 1) in par or (i - 1, j - 1) in par:
            ladder.update((i, j))
    for (i, j) in anti:
        bridge.update((i, j))
        if (i + 1, j - 1) in anti or (i - 1, j + 1) in anti:
            ladder.update((i, j))
    for k in sets["H"]:
        s[k] = "H"
    for k in bridge:
        if s[k] == "-":
            s[k] = "B"
    for k in ladder:
        if s[k] in ("-", "B"):
            s[k] = "E"
    for letter in ("G", "I"):
        for k in sets[letter]:
            if s[k] == "-":
                s[k] = letter
    d = "".join(s)
    out["dssp"] = d
    out["ss3"] = "".join("H" if c in "HGI" else ("E" if c in "EB" else "L") for c in d)
    return out


def segments(ss3, nums, letter, minlen=4):
    """['a-b', ...] runs (>= ``minlen`` residues with consecutive numbers) of ``letter`` in ``ss3``, like the segments of the prediction."""
    out, i, n = [], 0, len(ss3)
    while i < n:
        if ss3[i] != letter:
            i += 1
            continue
        j = i
        while j + 1 < n and ss3[j + 1] == letter and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i + 1 >= minlen:
            out.append("%d-%d" % (nums[i], nums[j]))
        i = j + 1
    return out
