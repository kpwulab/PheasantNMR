"""NMRPipe / TALOS chemical shift tables (``.tab``): reading into a ``ShiftTable`` and writing from one.

The format (NMRPipe table; the TALOS input described at https://spin.niddk.nih.gov/bax-apps/nmrserver/csFormat.html): ``REMARK`` lines, ``DATA FIRST_RESID n`` (optional, default 1),
``DATA SEQUENCE`` lines with the one-letter sequence, ``VARS`` (the columns; RESID RESNAME ATOMNAME SHIFT are required, any order, the others are ignored), ``FORMAT`` (printf
codes in the order of VARS), then one shift per line, the columns separated by spaces. The format has no mark for a missing value: a shift that is not known is not written.
Atom names: ``HN`` (amide proton), ``HA``, ``N``, ``C`` (the carbonyl), ``CA``, ``CB``; the others in a file are not used and counted in the warnings.

This module is Pheasant NMR's (not part of the CNNShift package); it only builds the package's ``ShiftTable``.
"""
from __future__ import annotations

import re

from .cnnshift import readers

_ORDER = ["N", "H", "HA", "C", "CA", "CB"]                      # the order of the atoms of a residue in the written table
_NAME = {"H": "HN", "HA": "HA", "N": "N", "C": "C", "CA": "CA", "CB": "CB"}


def is_talos_tab(text: str) -> bool:
    """True when the text has a ``VARS`` line with the columns of a TALOS table."""
    return bool(re.search(r"^\s*VARS\s+.*\bRESID\b.*\bATOMNAME\b", text, re.M)) and bool(re.search(r"^\s*VARS\s+.*\bSHIFT\b", text, re.M))


def _letters(tokens):
    """The one-letter sequence from the tokens of a DATA SEQUENCE line (one-letter blocks; three-letter codes are accepted)."""
    if tokens and all(len(t) == 3 and readers.aa_letter(t) for t in tokens):
        return "".join(readers.aa_letter(t) for t in tokens)
    return "".join(tokens).upper()


def read(text: str, name: str = ""):
    """(ShiftTable, {residue number: letter} or None, first residue number) of a TALOS / NMRPipe table. The table's ``sequence`` is the DATA SEQUENCE, if it has one.
    Raises ``ValueError`` (with the line) when the columns are missing or a line cannot be read."""
    first, seq, vars_, rows, warns = 1, [], None, [], []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        tok = s.split()
        key = tok[0].upper()
        if key == "REMARK":
            continue
        if key == "DATA" and len(tok) >= 3 and tok[1].upper() == "FIRST_RESID":
            try:
                first = int(tok[2])
            except ValueError:
                raise ValueError("DATA FIRST_RESID is not a number: %r" % s)
            continue
        if key == "DATA" and len(tok) >= 2 and tok[1].upper() == "SEQUENCE":
            seq.append(_letters(tok[2:]))
            continue
        if key == "VARS":
            vars_ = tok[1:]
            continue
        if key == "FORMAT" or s.startswith("#"):
            continue
        rows.append(tok)
    if vars_ is None:
        raise ValueError("not a TALOS / NMRPipe table: no VARS line")
    try:
        ir, iname, ia, iv = (vars_.index(k) for k in ("RESID", "RESNAME", "ATOMNAME", "SHIFT"))
    except ValueError:
        raise ValueError("the VARS line must have RESID, RESNAME, ATOMNAME and SHIFT (it has: %s)" % " ".join(vars_))
    recs, bad, other = [], 0, set()
    for tok in rows:
        if len(tok) < len(vars_):
            bad += 1
            continue
        try:
            num, val = int(tok[ir]), float(tok[iv])
        except ValueError:
            bad += 1
            continue
        if tok[ia].upper() not in readers._ATOM_MAP:
            other.add(tok[ia])
            continue
        recs.append((num, tok[iname], tok[ia], val))
    t = readers.ShiftTable.from_records(recs, source=name or "TALOS table", fmt="talos")
    if bad:
        t.warnings.append("%d lines of the table could not be read (too few columns, or RESID / SHIFT not a number)" % bad)
    if other:
        t.warnings.append("shifts of atoms that are not used were left out: %s" % ", ".join(sorted(other)[:12]))
    s = "".join(seq)
    sd = {first + i: c for i, c in enumerate(s)} if s else None
    t.sequence = sd
    return t, sd, first


def write(table, sequence: dict, title: str = "Chemical shift table written by Pheasant NMR"):
    """(text, warnings): the shifts of ``table`` (a ``ShiftTable``) as a TALOS table, with the sequence ``sequence`` ({number: letter}, required: the table has no sequence of its
    own). A shift of a residue that is not in the sequence, or whose residue type disagrees with it, is left out and said in the warnings."""
    if not sequence:
        raise ValueError("a sequence is required to write a TALOS table")
    nums = sorted(sequence)
    first, last = nums[0], nums[-1]
    if nums != list(range(first, last + 1)):
        raise ValueError("the sequence has gaps in its numbering (%d to %d, %d residues)" % (first, last, len(nums)))
    letters = "".join(sequence[n] for n in nums)
    warns, rows, skipped, clash = [], [], 0, []
    for n in sorted(table.residues):
        r = table.residues[n]
        if n not in sequence:
            skipped += len(r["vals"])
            continue
        if r["name"] and r["name"] != sequence[n]:
            clash.append("%s%d (sequence: %s)" % (r["name"], n, sequence[n]))
            continue
        for a in _ORDER:
            if a in r["vals"]:
                rows.append("%4d %1s %4s %8.3f" % (n, sequence[n], _NAME[a], r["vals"][a]))
    if skipped:
        warns.append("%d shifts are of residues outside the sequence (%d to %d) and were not written" % (skipped, first, last))
    if clash:
        warns.append("%d residues have another residue type in the shift table than in the sequence and were not written: %s%s" % (len(clash), ", ".join(clash[:8]), " ..." if len(clash) > 8 else ""))
    out = ["REMARK " + title, "DATA FIRST_RESID %d" % first]
    blocks = [letters[i:i + 10] for i in range(0, len(letters), 10)]
    for i in range(0, len(blocks), 5):
        out.append("DATA SEQUENCE " + " ".join(blocks[i:i + 5]))
    out += ["VARS   RESID RESNAME ATOMNAME SHIFT", "FORMAT %4d   %1s     %4s      %8.3f"] + rows
    return "\n".join(out) + "\n", warns
