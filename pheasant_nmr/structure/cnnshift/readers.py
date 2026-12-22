"""Readers of chemical shift lists: Sparky / Poky ``.list``, XEASY / CYANA ``.prot`` (+ ``.seq``), BMRB NMR-STAR, NEF, CSV / TSV tables.

Every reader returns a ``ShiftTable``: for each residue number the one-letter residue type (``""`` if the file does not give it) and the
backbone shifts it contains (atoms H, HA, N, C, CA, CB; amide HN is H; HA2 / HA3 of Gly are averaged into HA; everything else is ignored).
``ShiftTable.warnings`` says what could not be used; nothing is dropped silently.

* Sparky / Poky ``.list``: the assignment of a peak (``A15N-HN``, ``G10N-G10HN``, ``Thr23N-H``, ``A5N-A5HN-A4CA``) names the atom of every dimension;
  a label without a residue (``HN``) belongs to the residue of the first label.  A shift is the median of the peaks that give it.
* XEASY / CYANA ``.prot``: index, shift, error, atom, residue number; it has no residue names, so the ``.seq`` file (or a sequence) is required.
* NMR-STAR: the ``_Atom_chem_shift`` loop (the largest list of the file).   NEF: the ``_nef_chemical_shift`` loop and ``_nef_sequence``.
"""
from __future__ import annotations

import csv
import gzip
import io
import os
import re

import numpy as np

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F",
           PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V", MSE="M", HID="H", HIE="H", HIP="H", HSD="H", HSE="H", CYX="C", CYM="C")
ATOMS = ["H", "HA", "N", "C", "CA", "CB"]
_ATOM_MAP = {"H": "H", "HN": "H", "HA": "HA", "HA1": "HA", "HA2": "HA", "HA3": "HA", "N": "N", "C": "C", "CA": "CA", "CB": "CB"}
FORMATS = {"sparky": "Sparky / Poky list (.list)", "xeasy": "XEASY / CYANA shift list (.prot, needs .seq or a sequence)", "star": "BMRB NMR-STAR",
           "nef": "NEF", "csv": "CSV / TSV table"}


def aa_letter(name):
    """one-letter code of a residue given as one- or three-letter code; '' if unknown"""
    n = (name or "").strip().upper()
    if len(n) == 3:
        return AA3.get(n, "")
    if len(n) == 1 and n in AA20:
        return n
    return ""


class ShiftTable:
    """residues: {number: {"name": one-letter or "", "vals": {atom: ppm}}}"""

    def __init__(self, source="", fmt=""):
        self.residues = {}
        self.source = source
        self.format = fmt
        self.warnings = []
        self.sequence = None            # {number: one-letter} when the file gives a sequence (NEF, .seq)
        self._raw = {}

    def add(self, num, name, atom, value):
        a = _ATOM_MAP.get((atom or "").strip().upper())
        if a is None:
            return False
        r = self._raw.setdefault(int(num), dict(names=[], vals={}, dia=False))
        letter = aa_letter(name)
        if letter:
            r["names"].append(letter)
        if (atom or "").strip().upper() in ("HA1", "HA2", "HA3"):
            r["dia"] = True                   # the two HA of Gly: averaged on purpose, their difference is not a warning
        r["vals"].setdefault(a, []).append(float(value))
        return True

    def finalize(self):
        out = {}
        spread = []
        for n, r in self._raw.items():
            vals = {}
            for a, v in r["vals"].items():
                vals[a] = float(np.median(v)) if len(v) > 2 else float(np.mean(v))
                lim = 0.1 if a in ("H", "HA") else 0.5
                if len(v) > 1 and max(v) - min(v) > lim and not (a == "HA" and r["dia"]):
                    spread.append("%s%d" % (a, n))
            names = r["names"]
            nm = max(set(names), key=names.count) if names else ""
            out[n] = dict(name=nm, vals=vals)
        self.residues = out
        if spread:
            self.warnings.append("%d shifts are not the same in all peaks that give them (more than 0.1 ppm for H and HA, 0.5 ppm for the others; the median is used): %s%s" % (
                len(spread), ", ".join(spread[:8]), " ..." if len(spread) > 8 else ""))
        return self

    @property
    def n_values(self):
        return sum(len(r["vals"]) for r in self.residues.values())

    def atom_counts(self):
        c = {a: 0 for a in ATOMS}
        for r in self.residues.values():
            for a in r["vals"]:
                c[a] += 1
        return c

    def sequence_string(self, first=None, last=None):
        """(one-letter sequence from the residue numbers first..last (default: the range of the table; unknown = X), first number)"""
        nums = sorted(self.residues)
        if not nums:
            return "", 0
        lo, hi = (first if first is not None else nums[0]), (last if last is not None else nums[-1])
        seq = self.sequence or {}
        return "".join((self.residues.get(n, {}).get("name") or seq.get(n) or "X") for n in range(lo, hi + 1)), lo

    @classmethod
    def from_records(cls, records, source="records", fmt="records"):
        """records: iterable of (residue number, residue name (1 or 3 letters, or ''), atom, shift in ppm)"""
        t = cls(source, fmt)
        for num, name, atom, val in records:
            t.add(num, name, atom, val)
        return t.finalize()


# ----------------------------------------------------------------------------------------------------------- text and detection
def read_text(src):
    """text of a path (plain or .gz) or the text itself"""
    if isinstance(src, bytes):
        return src.decode("utf-8", "replace")
    if "\n" not in src and len(src) < 4096 and os.path.isfile(os.path.expanduser(src)):
        p = os.path.expanduser(src)
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", errors="replace") as f:
            return f.read()
    return src


def detect(text, name=""):
    low = (name or "").lower().replace(".gz", "")
    if "_Atom_chem_shift." in text:
        return "star"
    if "_nef_chemical_shift" in text:
        return "nef"
    first = next((ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "!"))), "")
    if re.match(r"\s*Assignment\b", first, re.I) and "," not in first and "\t" not in first:
        return "sparky"
    toks = first.split()
    if len(toks) == 3 and re.match(r"^[A-Za-z]{1,3}\d+$", toks[0]) and _isfloat(toks[1]) and _isfloat(toks[2]):
        return "sparky"                                              # a list without header: residue, two shifts (H and N in either order)
    if len(toks) == 5 and _isint(toks[0]) and _isfloat(toks[1]) and _isfloat(toks[2]) and _isint(toks[4]):
        return "xeasy"
    if low.endswith(".prot"):
        return "xeasy"
    if low.endswith((".str", ".star")):
        return "star"
    if low.endswith(".nef"):
        return "nef"
    if low.endswith(".list"):
        return "sparky"
    return "csv"


def _isint(s):
    try:
        int(s)
        return True
    except ValueError:
        return False


def _isfloat(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def read(src, fmt=None, sequence=None, name="", entry=None):
    """ShiftTable from a path or the text of a file.  ``sequence``: a sequence string / FASTA / ``.seq`` text or path (needed for .prot)."""
    text = read_text(src)
    if not name and isinstance(src, str) and "\n" not in src and len(src) < 4096:
        name = src
    fmt = fmt or detect(text, name)
    if fmt not in FORMATS:
        raise ValueError("unknown format %r (known: %s)" % (fmt, ", ".join(FORMATS)))
    t = {"sparky": read_sparky, "xeasy": read_xeasy, "star": read_star, "nef": read_nef, "csv": read_csv}[fmt](text, sequence=sequence, entry=entry)
    t.source = name or "text"
    t.format = fmt
    if sequence and t.sequence is None:
        try:
            t.sequence = parse_sequence(read_text(sequence))
        except ValueError:
            pass
    return t


def merge(tables, source="merged"):
    """one ShiftTable from several (HSQC, HNCA, HNCACB ... lists): the median of the values that give the same atom of the same residue"""
    t = ShiftTable(source, "merged")
    for tb in tables:
        for n, r in tb.residues.items():
            for a, v in r["vals"].items():
                t.add(n, r["name"], a, v)
        t.warnings += ["%s: %s" % (os.path.basename(tb.source or "list"), w) for w in tb.warnings]
        if tb.sequence and t.sequence is None:
            t.sequence = tb.sequence
    return t.finalize()


# ----------------------------------------------------------------------------------------------------------- sequence
def parse_sequence(text):
    """{number: letter} from FASTA, a one-letter string, an XEASY / CYANA ``.seq`` (``GLY 1`` per line, or one residue per line)"""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "!", ";"))]
    if not lines:
        raise ValueError("empty sequence")
    if lines[0].startswith(">"):
        lines = [ln for ln in lines if not ln.startswith(">")]
        s = "".join(lines)
        return {i + 1: c for i, c in enumerate(s.upper()) if not c.isspace()}
    if all(len(ln.split()) == 1 and ln.isalpha() for ln in lines) and (len(lines) == 1 or all(len(ln) > 3 for ln in lines)):
        s = "".join(lines).upper()
        return {i + 1: c for i, c in enumerate(s)}
    seq, nxt = {}, 1
    for ln in lines:
        tok = ln.split()
        if len(tok) >= 2 and _isint(tok[1]) and aa_letter(tok[0]):
            seq[int(tok[1])] = aa_letter(tok[0]); nxt = int(tok[1]) + 1
        elif len(tok) >= 2 and _isint(tok[0]) and aa_letter(tok[1]):
            seq[int(tok[0])] = aa_letter(tok[1]); nxt = int(tok[0]) + 1
        elif len(tok) == 1 and aa_letter(tok[0]):
            seq[nxt] = aa_letter(tok[0]); nxt += 1
        else:
            raise ValueError("cannot read the sequence line %r" % ln)
    return seq


# ----------------------------------------------------------------------------------------------------------- Sparky / Poky
_LABEL = re.compile(r"^(?:(?P<res>[A-Za-z]{1,3})?(?P<num>\d+))?(?P<atom>[A-Za-z][A-Za-z0-9'\"*#%]*)$")


def _read_headerless(lines):
    """residue label and two shifts per line (an HSQC list without header): the one in 5.5-11.5 ppm is H, the one in 95-140 ppm is N"""
    t = ShiftTable(fmt="sparky")
    skipped = 0
    for ln in lines:
        tok = ln.split()
        m = re.match(r"^([A-Za-z]{1,3})(\d+)$", tok[0]) if tok else None
        if not m or len(tok) < 3 or not (_isfloat(tok[1]) and _isfloat(tok[2])):
            skipped += 1
            continue
        for v in (float(tok[1]), float(tok[2])):
            if 5.5 <= v <= 11.5:
                t.add(int(m.group(2)), m.group(1), "H", v)
            elif 95.0 <= v <= 140.0:
                t.add(int(m.group(2)), m.group(1), "N", v)
    t.warnings.append("the list has no header: the atoms were taken from the ppm ranges (H 5.5-11.5, N 95-140) and only H and N are known")
    if skipped:
        t.warnings.append("%d lines could not be read" % skipped)
    return t.finalize()


def read_sparky(text, sequence=None, entry=None):
    lines = [ln.rstrip("\n") for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "!"))]
    t = ShiftTable(fmt="sparky")
    if not lines:
        return t.finalize()
    if not re.match(r"\s*Assignment\b", lines[0], re.I):
        return _read_headerless(lines)
    head = re.split(r"\s{2,}", lines[0].strip())
    wcols = [i for i, h in enumerate(head) if re.match(r"^w\d+$", h.strip(), re.I)]
    if not wcols:
        raise ValueError("no w1, w2 ... columns in the header of the list: %r" % lines[0])
    unassigned = bad = bare = 0
    for ln in lines[1:]:
        tok = ln.split()
        if len(tok) < 2:
            continue
        assign, vals = tok[0], tok[1:]
        try:
            w = [float(vals[c - 1]) for c in wcols]
        except (ValueError, IndexError):
            continue
        labels = assign.split("-")
        if len(labels) == 1 and labels[0].isdigit() and len(w) == 2:        # an HSQC list that names the residue number only
            got = False
            for v in w:
                if 95.0 <= v <= 140.0:
                    got |= t.add(int(labels[0]), "", "N", v)
                elif 5.5 <= v <= 11.5:
                    got |= t.add(int(labels[0]), "", "H", v)
            bare += 1
            if not got:
                unassigned += 1
            continue
        res_num = res_name = None
        got = False
        for j, lab in enumerate(labels):
            if j >= len(w) or lab in ("", "?"):
                continue
            m = _LABEL.match(lab)
            if not m:
                bad += 1
                continue
            if m.group("num"):
                res_num = int(m.group("num"))
                res_name = m.group("res") or ""
            if res_num is None:
                continue
            if t.add(res_num, res_name or "", m.group("atom"), w[j]):
                got = True
        if not got:
            unassigned += 1
    if unassigned:
        t.warnings.append("%d peaks give no usable shift (unassigned, or atoms other than H, HA, N, C, CA, CB)" % unassigned)
    if bad:
        t.warnings.append("%d assignment labels could not be read" % bad)
    if bare:
        t.warnings.append("%d peaks name the residue number only: w1 / w2 were taken as N / H by their ppm range, and the residue types are unknown (give the sequence)" % bare)
    t.finalize()
    if t.residues and all(set(r["vals"]) <= {"H", "N"} for r in t.residues.values()):
        t.warnings.append("the list gives only H and N shifts: the checks were validated with H, HA, N, C, CA and CB, so they are much less reliable here")
    return t


# ----------------------------------------------------------------------------------------------------------- XEASY / CYANA
def read_xeasy(text, sequence=None, entry=None):
    if not sequence:
        raise ValueError("an XEASY / CYANA .prot file has no residue names: give the .seq file (or the sequence)")
    seq = parse_sequence(read_text(sequence))
    t = ShiftTable(fmt="xeasy")
    t.sequence = seq
    missing = set()
    for ln in text.splitlines():
        tok = ln.split()
        if len(tok) != 5 or ln.lstrip().startswith(("#", "!")):
            continue
        try:
            val, num = float(tok[1]), int(tok[4])
        except ValueError:
            continue
        if num not in seq:
            missing.add(num)
            continue
        t.add(num, seq[num], tok[3], val)
    if missing:
        t.warnings.append("residue numbers %s are not in the sequence" % sorted(missing)[:10])
    return t.finalize()


# ----------------------------------------------------------------------------------------------------------- NMR-STAR and NEF
def _loops(text):
    """[(tags, rows)] of every loop_ of a STAR / NEF text (rows are token lists; quoted values stay one token)"""
    tok = re.compile(r"'[^']*'|\"[^\"]*\"|\S+")
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            j = i + 1
            tags = []
            while j < len(lines) and (lines[j].strip().startswith("_") or not lines[j].strip()):
                if lines[j].strip():
                    tags.append(lines[j].strip().split()[0])
                j += 1
            vals = []
            while j < len(lines) and lines[j].strip() != "stop_" and lines[j].strip() != "loop_" and not lines[j].lstrip().startswith("save_"):
                if not lines[j].lstrip().startswith("#"):
                    vals += [x.strip("'\"") for x in tok.findall(lines[j])]
                j += 1
            n = len(tags)
            if n:
                out.append((tags, [vals[k:k + n] for k in range(0, len(vals) - n + 1, n)]))
            i = j
        i += 1
    return out


def read_star(text, sequence=None, entry=None):
    t = ShiftTable(fmt="star")
    loops = [(tags, rows) for tags, rows in _loops(text) if tags and tags[0].startswith("_Atom_chem_shift.")]
    if not loops:
        raise ValueError("no _Atom_chem_shift loop in the NMR-STAR text")
    tags, rows = max(loops, key=lambda x: len(x[1]))
    if len(loops) > 1:
        t.warnings.append("%d chemical shift lists in the file; the largest (%d values) is used" % (len(loops), len(rows)))
    col = {x.split(".", 1)[1].lower(): k for k, x in enumerate(tags)}
    ci = col.get("comp_index_id", col.get("seq_id"))
    if ci is None or "atom_id" not in col or "val" not in col:
        raise ValueError("the _Atom_chem_shift loop lacks Comp_index_ID, Atom_ID or Val")
    ents = {r[col["entry_id"]] for r in rows} if "entry_id" in col else set()
    if len(ents) > 1 and not entry:
        raise ValueError("the file holds %d entries (%s ...); give the entry" % (len(ents), ", ".join(sorted(ents)[:5])))
    for r in rows:
        if entry and "entry_id" in col and r[col["entry_id"]] != str(entry):
            continue
        try:
            n, v = int(float(r[ci])), float(r[col["val"]])
        except ValueError:
            continue
        t.add(n, r[col["comp_id"]] if "comp_id" in col else "", r[col["atom_id"]], v)
    return t.finalize()


def read_nef(text, sequence=None, entry=None):
    t = ShiftTable(fmt="nef")
    seq = {}
    shifts = None
    for tags, rows in _loops(text):
        names = [x.split(".", 1)[1] for x in tags]
        if tags[0].startswith("_nef_sequence."):
            c = {n: k for k, n in enumerate(names)}
            for r in rows:
                seq[int(r[c["sequence_code"]])] = aa_letter(r[c["residue_name"]])
        elif tags[0].startswith("_nef_chemical_shift."):
            shifts = (names, rows)
    if shifts is None:
        raise ValueError("no _nef_chemical_shift loop in the NEF text")
    c = {n: k for k, n in enumerate(shifts[0])}
    for r in shifts[1]:
        try:
            n, v = int(r[c["sequence_code"]]), float(r[c["value"]])
        except (ValueError, KeyError):
            continue
        t.add(n, r[c["residue_name"]] if "residue_name" in c else seq.get(n, ""), r[c["atom_name"]], v)
    t.sequence = seq or None
    return t.finalize()


# ----------------------------------------------------------------------------------------------------------- CSV / TSV
_ALIAS = dict(
    resnum=("resnum", "seq_id", "comp_index_id", "resid", "residue_number", "res_num", "comp_index"),
    resname=("resname", "comp_id", "residue", "res_name", "resn"),
    atom=("atom", "atom_id", "atom_name"),
    value=("shift", "value", "val", "chemical_shift", "shift_ppm"),
    entry=("entry_id",),
)


def read_csv(text, sequence=None, entry=None):
    t = ShiftTable(fmt="csv")
    first = text.splitlines()[0] if text.strip() else ""
    rd = csv.reader(io.StringIO(text), delimiter="\t" if first.count("\t") > first.count(",") else ",")
    head = [h.strip().lower() for h in next(rd)]
    col = {}
    for key, names in _ALIAS.items():
        for nm in names:
            if nm in head:
                col[key] = head.index(nm)
                break
    if "resnum" not in col and "residue" in head and "resname" in head:                      # the table of S2CS: residue = number, resname = name
        col["resnum"] = head.index("residue")
    for need in ("resnum", "atom", "value"):
        if need not in col:
            raise ValueError("no %s column in the table (header: %s)" % (need, ", ".join(head)))
    rows = [r for r in rd if len(r) > max(col.values())]
    if "entry" in col:
        ents = sorted({r[col["entry"]] for r in rows})
        if entry:
            rows = [r for r in rows if r[col["entry"]] == str(entry)]
        elif len(ents) > 1:
            raise ValueError("the table holds %d entries (%s ...); give the entry" % (len(ents), ", ".join(ents[:5])))
    for r in rows:
        try:
            n, v = int(float(r[col["resnum"]])), float(r[col["value"]])
        except ValueError:
            continue
        t.add(n, r[col["resname"]] if "resname" in col else "", r[col["atom"]], v)
    return t.finalize()
