"""RDC tables: NMR-STAR (``_RDC_constraint`` loops), XPLOR / CNS ``assign`` blocks of the SANI / XDIP type, and plain columns (PALES, CSV). One table can hold several data sets (media, experiments).

Result: ``[dict(name, rows=[dict(r1, a1, r2, a2, D, err)])]`` with residue numbers as in the table and atom names as written (``H`` and ``HN`` are the amide proton)."""
from __future__ import annotations

import re
import shlex
from typing import Dict, List


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_star(text: str) -> List[dict]:
    """NMR-STAR: every ``_RDC_constraint_list`` saveframe is one data set (name: its framecode or ID); the value is ``RDC_val`` (the bounds of CNS-converted files are not used)."""
    sets: List[dict] = []
    frames = re.split(r"\n\s*save_(?=\S)", text)
    for fr in frames:
        if "_RDC_constraint." not in fr:
            continue
        m = re.search(r"_RDC_constraint_list\.Sf_framecode\s+(\S+)", fr)
        i = re.search(r"_RDC_constraint_list\.ID\s+(\S+)", fr)
        name = (m.group(1) if m else "list") + ("_" + i.group(1) if i else "")
        lines = fr.splitlines()
        k = 0
        rows = []
        while k < len(lines):
            if lines[k].strip() == "loop_":
                tags = []
                k += 1
                while k < len(lines) and lines[k].strip().startswith("_"):
                    tags.append(lines[k].strip())
                    k += 1
                if tags and tags[0].startswith("_RDC_constraint."):
                    col = {t.split(".", 1)[1]: j for j, t in enumerate(tags)}
                    while k < len(lines) and lines[k].strip() != "stop_":
                        if lines[k].strip() and not lines[k].strip().startswith("#"):
                            f = shlex.split(lines[k])
                            if len(f) >= len(tags):
                                g = lambda n: f[col[n]] if n in col else "."
                                d = _num(g("RDC_val"))
                                r1, r2 = _num(g("Comp_index_ID_1")), _num(g("Comp_index_ID_2"))
                                if d is not None and r1 is not None and r2 is not None:
                                    rows.append(dict(r1=int(r1), a1=g("Atom_ID_1"), r2=int(r2), a2=g("Atom_ID_2"), D=d, err=_num(g("RDC_val_err")), scale=_num(g("RDC_val_scale_factor")), length=_num(g("RDC_bond_length"))))
                        k += 1
                    continue
            k += 1
        if rows:
            sets.append(dict(name=name, rows=rows))
    return sets


_SEL = re.compile(r"\(\s*resid\s+(\d+)\s+and\s+name\s+(\S+)")


def parse_xplor(text: str) -> List[dict]:
    """XPLOR / CNS ``assign`` statements of the SANI / XDIP kind: six selections (the four axes of the alignment tensor, then the two atoms of the vector; or only the two atoms), then the value and the error; the data
    sets are separated by comment lines ``! Dipolar couplings from <name>`` (otherwise one set)."""
    sets: List[dict] = []
    cur = dict(name="set1", rows=[])
    text = text.replace("\r", "")
    for blk in re.split(r"(?m)^[ \t]*assign", "\n" + text)[1:]:
        # comment lines before the statement start a new data set
        head, _, _ = blk.partition("\n\n")
        sels = _SEL.findall(blk)
        if len(sels) < 2:
            continue
        nums = re.findall(r"\)\s*([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)\s+([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)?", blk.split("!")[0])
        if not nums:
            continue
        D = _num(nums[-1][0])
        err = _num(nums[-1][1]) if nums[-1][1] else None
        (r1, a1), (r2, a2) = sels[-2], sels[-1]
        cur["rows"].append(dict(r1=int(r1), a1=a1, r2=int(r2), a2=a2, D=D, err=err, scale=None, length=None))
    # data set names from the comments
    names = re.findall(r"(?m)^\s*!\s*Dipolar couplings from\s+(\S+?)\.?\s*$", text)
    if names and len(names) > 1:
        parts = re.split(r"(?m)^\s*!\s*Dipolar couplings from\s+\S+\s*$", text)[1:]
        sets = []
        for nm, part in zip(names, parts):
            s = parse_xplor(part)
            if s:
                sets.append(dict(name=nm.rstrip("."), rows=s[0]["rows"]))
        return sets
    return [cur] if cur["rows"] else []


def parse_columns(text: str) -> List[dict]:
    """Plain columns, one RDC per line: ``resid1 atom1 resid2 atom2 value [error]`` (CSV or white space), or the lines of a PALES file ``resid1 resname1 name1 resid2 resname2 name2 D DD W`` (after ``DATA``). One set."""
    rows = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s[0] in "#!;" or s.upper().startswith(("DATA", "VARS", "FORMAT", "REMARK", "SEQUENCE")):
            continue
        f = re.split(r"[,\s]+", s)
        try:
            if len(f) >= 9 and f[0].lstrip("-").isdigit() and f[3].lstrip("-").isdigit():
                rows.append(dict(r1=int(f[0]), a1=f[2], r2=int(f[3]), a2=f[5], D=float(f[6]), err=float(f[7]) if _num(f[7]) not in (None, 0.0) else None, scale=None, length=None))
            elif len(f) >= 5 and f[0].lstrip("-").isdigit() and f[2].lstrip("-").isdigit():
                rows.append(dict(r1=int(f[0]), a1=f[1], r2=int(f[2]), a2=f[3], D=float(f[4]), err=float(f[5]) if len(f) > 5 and _num(f[5]) is not None else None, scale=None, length=None))
        except ValueError:
            continue
    return [dict(name="set1", rows=rows)] if rows else []


def read(text: str) -> List[dict]:
    """The data sets of an RDC table of any of the formats above."""
    if "_RDC_constraint." in text:
        return parse_star(text)
    if re.search(r"(?m)^\s*assign\s*\(", text) and "resid" in text:
        return parse_xplor(text)
    return parse_columns(text)
