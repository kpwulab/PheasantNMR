"""The peak table of a job: ``<job>/PheasantNMR/peaks.json``, the one place where Pheasant NMR keeps peak information (positions, heights, assignments, fits).

Poky / Sparky lists, CSV, NEF and the BMRB shift table are converters at the edge (``peakio.py``); this module is the table itself, the assignment
labels and what is derived from them (the chemical shifts and the sequence).

A table is ``dict(format="pheasant-peaks", version=1, pheasant, updated, job, spectrum=dict(name, experiment), dims=[dict(axis, sf_mhz)], sequence, shifts,
peaks=[peak])``. A peak is ``dict(id, pos=[dict(ppm, err)] (one per dim, in the order of ``dims``), height, height_err, volume, volume_err, assignment,
origin, fit, notes)`` and an assignment ``dict(chain, resn, resname (3 letters), atoms={axis: atom name}, tentative, label)``: ``label`` is the string as
the user (or the imported file) wrote it and is what a Poky / CSV export writes back; the structured fields are what NEF and BMRB need.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import statistics

FORMAT = "pheasant-peaks"
FORMATS = (FORMAT,)
VERSION = 1

AA3 = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO",
           S="SER", T="THR", W="TRP", Y="TYR", V="VAL")
AA1 = {v: k for k, v in AA3.items()}
ELEMENT_AXIS = {"H": "1H", "N": "15N", "C": "13C", "P": "31P"}        # the axis an atom name belongs to: by its first letter
AXIS_ELEMENT = {"1H": ("H", 1), "15N": ("N", 15), "13C": ("C", 13), "31P": ("P", 31), "2H": ("H", 2)}

_LABEL = re.compile(r"^(?P<r1>[A-Za-z]{1,3}?)(?P<n1>\d+)(?P<a1>[A-Za-z][A-Za-z0-9']*)?"
                    r"(?:-(?:(?P<r2>[A-Za-z]{1,3}?)(?P<n2>\d+)(?P<a2b>[A-Za-z][A-Za-z0-9']*)|(?P<a2>[A-Za-z][A-Za-z0-9']*))?)?$")      # the second part: residue + atom (G10HN) or the atom (HE1)


def resname3(name):
    """The three-letter residue name (upper case) of a one-letter or three-letter name; None for nothing usable."""
    if not name:
        return None
    s = str(name).strip()
    if len(s) == 1:
        return AA3.get(s.upper())
    return s.upper()[:3] if len(s) >= 3 and s.isalpha() else None


def empty_assignment():
    return dict(chain=None, resn=None, resname=None, atoms={}, tentative=False, label="")


def parse_assignment(label) -> dict:
    """The structured assignment of a label such as ``M1N-H``, ``A15N-HN``, ``G10N-G10HN``, ``Thr23N-H``, ``W62NE1-HE1``; ``?-?``, ``?`` or an empty label
    give an assignment without residue. The atoms are put on the axis their first letter says (N: 15N, H: 1H, C: 13C); the amide proton ``HN`` is
    stored as ``H`` (IUPAC / BMRB), the label keeps what was written."""
    a = empty_assignment()
    s = (label or "").strip()
    a["label"] = s
    if not s or s.startswith("?"):
        return a
    if s.endswith("?"):
        a["tentative"] = True
        s = s.rstrip("?").strip()
    m = _LABEL.match(s)
    if not m:
        _parse_multi(s, a)                              # a 3D label: V4CA-V5N-V5H
        return a
    a["resn"] = int(m["n1"])
    a["resname"] = resname3(m["r1"])
    for atom in (m["a1"], m["a2b"] or m["a2"]):
        if atom:
            name = "H" if atom.upper() == "HN" else atom
            ax = ELEMENT_AXIS.get(name[0].upper())
            if ax:
                a["atoms"][ax] = name
    return a


_PART = re.compile(r"^(?P<r>[A-Za-z]{1,3}?)(?P<n>\d+)(?P<a>[A-Za-z][A-Za-z0-9']*)$")


def _parse_multi(s: str, a: dict) -> bool:
    """A label of three or more dimensions, residue and atom for each (``V4CA-V5N-V5H``, w1 first). ``resn`` is the residue of the amide (the part with the N or HN), else of the last part; ``atoms``
    are those of that residue; ``dims`` has the residue and atom of every dimension in the order of a peak table (the direct dimension first)."""
    parts = [_PART.match(x) for x in s.split("-")]
    if len(parts) < 3 or not all(parts):
        return False
    strip = next((m for m in parts if m["a"].upper() in ("N", "H", "HN")), parts[-1])
    a["resn"], a["resname"] = int(strip["n"]), resname3(strip["r"])
    for m in parts:
        if int(m["n"]) == a["resn"]:
            name = "H" if m["a"].upper() == "HN" else m["a"]
            ax = ELEMENT_AXIS.get(name[0].upper())
            if ax and ax not in a["atoms"]:
                a["atoms"][ax] = name
    a["dims"] = [dict(resn=int(m["n"]), resname=resname3(m["r"]), atom="H" if m["a"].upper() == "HN" else m["a"]) for m in parts][::-1]
    return True


def label_of(a: dict) -> str:
    """The label of an assignment: what it was written as, else made from the structured fields in the Poky form (``M1N-H``)."""
    if a.get("label"):
        return a["label"]
    if a.get("resn") is None:
        return "?-?"
    aa = AA1.get(a.get("resname") or "", "")
    atoms = a.get("atoms") or {}
    n, h = atoms.get("15N", ""), atoms.get("1H", "")
    return f"{aa}{a['resn']}{n}-{h}" if (n or h) else f"{aa}{a['resn']}"


def is_assigned(a: dict) -> bool:
    return bool(a) and a.get("resn") is not None


# ---------------------------------------------------------------- the table
def now() -> str:
    return datetime.datetime.now().replace(microsecond=0).isoformat()


def new_table(job: str = "", dims=None, experiment: str = "", name: str = "") -> dict:
    from . import __version__
    return dict(format=FORMAT, version=VERSION, pheasant=__version__, updated=now(), job=job, spectrum=dict(name=name, experiment=experiment),
                dims=[dict(axis=d.get("axis"), sf_mhz=d.get("sf_mhz")) for d in (dims or [dict(axis="1H"), dict(axis="15N")])], sequence=None, shifts=[], peaks=[])


POS_SOURCES = ("picked", "imported", "optimized", "manual")        # where the position of a peak comes from: clicked on the highest point, read from a file, centre of a lineshape fit, placed by hand


def pos_source(q: dict) -> str:
    """Where the position of a peak comes from (a table of an early version has no ``pos_source``: a peak that was imported is ``imported``, any other ``picked``)."""
    s = q.get("pos_source")
    if s in POS_SOURCES:
        return s
    return "imported" if (q.get("origin") or {}).get("kind") == "imported" else "picked"


def new_peak(pid, ppm, height=None, label=None, **kw) -> dict:
    """``ppm``: one position per dimension, in the order of the table's dims."""
    p = dict(id=pid, pos=[dict(ppm=float(v), err=None) for v in ppm], height=height, height_err=None, volume=None, volume_err=None,
             assignment=parse_assignment(label), origin=dict(kind="picked"), fit=None, notes="")
    p.update(kw)
    return p


def _num_or_none(v, what, positive=False):
    if v is None or str(v).strip() == "":
        return None
    try:
        f = float(str(v).replace(",", "."))
    except ValueError:
        raise ValueError(f"{what}: {v!r} is not a number")
    if not (f == f and abs(f) < 1e30) or (positive and f <= 0):
        raise ValueError(f"{what}: {v!r} is not a usable number" + (" (must be above 0)" if positive else ""))
    return f


def edit_peak(table: dict, pid, fields: dict) -> dict:
    """Set what the person typed for one peak: ``height``, ``volume`` (numbers, empty = unknown), ``lw_hz`` (line width in Hz: a list with one value per dimension, or a
    dict axis -> value; stored in ``pos[i]['lw_hz']``) and ``notes``. The positions and the assignment are not changed here. Raises ValueError for a bad number."""
    q = next((x for x in table["peaks"] if x["id"] == pid), None)
    if q is None:
        raise ValueError("no such peak")
    upd = {}
    for k in fields:
        if k == "height":
            upd[k] = _num_or_none(fields[k], "height")
        elif k == "volume":
            upd[k] = _num_or_none(fields[k], "volume")
        elif k == "notes":
            upd[k] = str(fields[k] or "").strip()[:500]
        elif k == "lw_hz":
            v = fields[k]
            if isinstance(v, dict):
                v = [v.get(d.get("axis")) for d in table["dims"]]
            v = list(v or [])
            if len(v) != len(q["pos"]):
                raise ValueError("line width: one value per dimension")
            upd[k] = [_num_or_none(x, f"line width {table['dims'][i].get('axis')} (Hz)", positive=True) for i, x in enumerate(v)]
        else:
            raise ValueError(f"unknown field {k!r}")
    for k, v in upd.items():
        if k == "lw_hz":
            for i, x in enumerate(v):
                if x is None:
                    q["pos"][i].pop("lw_hz", None)
                else:
                    q["pos"][i]["lw_hz"] = x
        else:
            q[k] = v
    return q


def delete_peaks(table: dict, ids) -> int:
    """Remove the peaks with these ids (the other ids stay as they are); returns how many were removed. The chemical shifts made from the peaks follow at export."""
    ids = set(ids)
    n = len(table["peaks"])
    table["peaks"] = [x for x in table["peaks"] if x["id"] not in ids]
    return n - len(table["peaks"])


def apply_list(table: dict, items: list, tol=(0.02, 0.2)) -> list:
    """Make the peaks of a 1H / 15N table the list ``items`` (what the 2D view and the Analysis tab show): ``[dict(pid, x, y, label, resn)]`` with x = 1H ppm,
    y = 15N ppm. A peak that is in the table (by ``pid``; a pid that is not there, or none, is looked for by position within ``tol`` ppm, 1H / 15N, among the
    peaks not taken yet) keeps everything that was typed or read for it; its position and, when it differs from what the table has, its label are taken from the
    item. Height, volume and line widths are dropped when the peak moved by more than a tenth of ``tol`` (they belong to the old place). Items with no peak
    become new peaks; table peaks that are not listed are removed. Returns the id of every item, in order."""
    ih, inn = dim_index(table, "1H"), het_index(table)
    if ih is None or inn is None:
        raise ValueError("the peak list of the 2D view is 1H / 15N or 1H / 13C; this table has the dimensions " + ", ".join(str(d.get("axis")) for d in table["dims"]))
    by_id = {q["id"]: q for q in table["peaks"]}
    taken, ids, out = set(), [], []
    nxt = max([q["id"] for q in table["peaks"]] + [0]) + 1
    for it in items:
        x, y = float(it["x"]), float(it["y"])
        q = by_id.get(it.get("pid")) if it.get("pid") not in taken else None
        if q is None:
            cand = [(abs(c["pos"][ih]["ppm"] - x) / tol[0] + abs(c["pos"][inn]["ppm"] - y) / tol[1], c) for c in table["peaks"]
                    if c["id"] not in taken and abs(c["pos"][ih]["ppm"] - x) <= tol[0] and abs(c["pos"][inn]["ppm"] - y) <= tol[1]]
            q = min(cand, key=lambda t: t[0])[1] if cand else None
        label = str(it.get("label") or "")
        if q is None:
            q = new_peak(nxt, [0.0] * len(table["dims"]), label=label or None, pos_source="manual" if it.get("src") == "manual" else "picked")
            q["pos"][ih]["ppm"], q["pos"][inn]["ppm"] = x, y
            if it.get("resn") is not None and q["assignment"].get("resn") is None:
                q["assignment"]["resn"] = int(it["resn"])
            nxt += 1
        else:
            moved = abs(q["pos"][ih]["ppm"] - x) > tol[0] / 10 or abs(q["pos"][inn]["ppm"] - y) > tol[1] / 10
            q["pos"][ih]["ppm"], q["pos"][inn]["ppm"] = x, y
            if moved:
                if it.get("src") == "manual":
                    q["pos_source"] = "manual"                                       # placed by hand: it stays where you put it
                q.update(height=None, height_err=None, volume=None, volume_err=None)
                q.pop("height_source", None)

                for pp in q["pos"]:
                    pp.pop("lw_hz", None)
            if label != label_of(q.get("assignment") or {}) and not (label == "" and not is_assigned(q.get("assignment") or {})):
                q["assignment"] = parse_assignment(label)
        taken.add(q["id"])
        ids.append(q["id"])
        out.append(q)
    table["peaks"] = out
    return ids


def dim_index(table: dict, axis: str):
    for i, d in enumerate(table["dims"]):
        if d.get("axis") == axis:
            return i
    return None


def het_index(table: dict):
    """The second axis of a 2D peak list: 15N, else 13C (an HSQC of either kind); None if the table has neither."""
    i = dim_index(table, "15N")
    return i if i is not None else dim_index(table, "13C")


def ppm_of(peak: dict, i: int):
    return peak["pos"][i]["ppm"] if i is not None and i < len(peak["pos"]) else None


def validate(table: dict) -> list:
    """Problems that make a table unusable or a file wrong: a list of messages."""
    w, nd, seen = [], len(table.get("dims") or []), set()
    if table.get("format") not in FORMATS:
        w.append("this is not a Pheasant NMR peak table")
    for p in table.get("peaks", []):
        if len(p.get("pos") or []) != nd:
            w.append(f"peak {p.get('id')}: {len(p.get('pos') or [])} positions for {nd} dimensions")
        if p.get("id") in seen:
            w.append(f"peak id {p.get('id')} is used twice")
        seen.add(p.get("id"))
    return w


def next_id(table: dict) -> int:
    return max([p["id"] for p in table["peaks"] if isinstance(p.get("id"), int)] + [0]) + 1


def merge(table: dict, peaks: list, mode: str = "replace", origin: dict = None, tol=None) -> int:
    """Put ``peaks`` (new_peak dicts) into the table: ``replace`` drops the old ones, ``add`` appends the new ones with fresh ids (a peak that lies within ``tol``
    ppm per dimension of an existing one is not added twice). Returns how many were taken."""
    if mode == "replace":
        table["peaks"] = []
    n = 0
    for p in peaks:
        if mode == "add" and tol:
            if any(len(q["pos"]) == len(p["pos"]) and all(abs(a["ppm"] - b["ppm"]) <= t for a, b, t in zip(p["pos"], q["pos"], tol)) for q in table["peaks"]):
                continue
        p = dict(p)
        p["id"] = next_id(table) if (mode == "add" or not isinstance(p.get("id"), int)) else p["id"]
        if origin:
            p["origin"] = dict(origin)
            if origin.get("kind") == "imported":
                p["pos_source"] = "imported"
        table["peaks"].append(p)
        n += 1
    table["updated"] = now()
    return n


# ---------------------------------------------------------------- derived: chemical shifts and the sequence
def derive_shifts(table: dict) -> list:
    """The chemical shifts of the assigned atoms: one row per (chain, residue, atom), the mean of the peaks that carry it and their standard deviation as the
    uncertainty (None for one peak). ``table['shifts']`` (read from a file) is used as it is when there is no assigned peak."""
    acc = {}
    for p in table.get("peaks", []):
        a = p.get("assignment") or {}
        if not is_assigned(a):
            continue
        for i, d in enumerate(table["dims"]):
            atom = (a.get("atoms") or {}).get(d.get("axis"))
            v = ppm_of(p, i)
            if atom and v is not None:
                acc.setdefault((a.get("chain") or "A", a["resn"], a.get("resname"), atom, d.get("axis")), []).append(v)
    if not acc:
        return list(table.get("shifts") or [])
    out = []
    for (chain, resn, resname, atom, axis), vals in sorted(acc.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][3])):
        el, iso = AXIS_ELEMENT.get(axis, (atom[0].upper(), None))
        out.append(dict(chain=chain, resn=resn, resname=resname, atom=atom, value=statistics.fmean(vals), err=(statistics.pstdev(vals) if len(vals) > 1 else None),
                        element=el, isotope=iso, n=len(vals)))
    return out


def derive_sequence(table: dict):
    """(residues, warnings): the sequence the file needs, ``table['sequence']`` when there is one, else the residues of the assigned peaks and shifts, sorted;
    a gap in the numbering is reported, a residue without a name is dropped with a message."""
    if table.get("sequence"):
        return [dict(r) for r in table["sequence"]], []
    seen, w = {}, []
    for p in table.get("peaks", []):
        a = p.get("assignment") or {}
        if is_assigned(a):
            seen.setdefault((a.get("chain") or "A", a["resn"]), a.get("resname"))
    for s in table.get("shifts", []):
        seen.setdefault((s.get("chain") or "A", s["resn"]), s.get("resname"))
    res = []
    for (chain, resn), name in sorted(seen.items()):
        if not name:
            w.append(f"residue {resn} has no residue name: left out of the sequence")
            continue
        res.append(dict(chain=chain, resn=resn, resname=name))
    for c in {r["chain"] for r in res}:
        nums = [r["resn"] for r in res if r["chain"] == c]
        if nums and max(nums) - min(nums) + 1 != len(nums):
            w.append(f"chain {c}: the sequence made from the assignments has gaps (residues {min(nums)}..{max(nums)}, {len(nums)} found): give the complete sequence")
    return res, w


# ---------------------------------------------------------------- the file of a job and the Analysis tab
def peaks_path(expdir: str) -> str:
    """``peaks.json`` of the experiment; ``peaks-up.json`` / ``peaks-down.json`` when ``expdir`` names a list of one spectrum (an IPAP experiment has two: ``phaser.ListDir``)."""
    from . import paths
    n = getattr(expdir, "list_name", None)
    return os.path.join(paths.out_dir(expdir), f"peaks-{n}.json" if n else "peaks.json")


# The axes of a spectrum move when the person calibrates them (confirmed offsets) or turns the water / temperature referencing on or off. The table remembers the shift of every axis (ppm, away from the
# nominal axes, the dimensions in the order of ``dims``) that its positions belong to (``spectrum.axis_shift``); when the shift changes the positions move with it (``spectrum.frame_log`` keeps what
# was done). The server sets ``FRAME`` to a function ``expdir -> [shift per dimension] or None`` (None: not known for that experiment: the table is left as it is).
FRAME = None
# ``ALIGN`` (set by the server): ``(expdir, [nucleus per dimension], [[ppm per dimension] per peak]) -> share of the peaks on a maximum of the spectrum on the screen`` or None.
# Before the peaks are moved to a new frame, the move is checked against the spectrum: a table whose recorded frame was wrong (tables picked on a saved spectrum
# before the fix of carry the frame of the default parameters) keeps its positions when they sit clearly better on the spectrum than the moved ones.
ALIGN = None


def _frame_now(expdir: str, t: dict):
    if FRAME is None:
        return None
    try:
        cur = FRAME(expdir)
    except Exception:
        return None
    return [float(x) for x in cur] if cur and len(cur) == len(t.get("dims", [])) else None


def follow_frame(expdir: str, t: dict) -> bool:
    """Move the positions of the peaks by the change of the axis shift since the table was saved. A table that does not know its frame (older) is stamped with the current one. True when something
    changed (the caller saves)."""
    cur = _frame_now(expdir, t)
    if cur is None:
        return False
    sp = t.setdefault("spectrum", {})
    rec = sp.get("axis_shift")
    if not (isinstance(rec, list) and len(rec) == len(cur)):
        sp["axis_shift"] = cur
        return True
    d = [c - r for c, r in zip(cur, rec)]
    if max(abs(x) for x in d) < 1e-6:
        return False
    if ALIGN is not None:
        old = [[pos.get("ppm") for pos in q.get("pos") or []] for q in t.get("peaks", [])]
        new = [[(v + dx) if v is not None else None for v, dx in zip(o, d)] for o in old]
        try:
            ax = [x.get("axis") for x in t.get("dims", [])]
            s0, s1 = ALIGN(expdir, ax, old), ALIGN(expdir, ax, new)
        except Exception:
            s0 = s1 = None
        if s0 is not None and s1 is not None and s0 >= 0.3 and s0 >= s1 + 0.15:
            sp["axis_shift"] = cur
            sp.setdefault("frame_log", []).append(dict(when=now(), kept=True, not_moved=[round(x, 5) for x in d], on_spectrum=[round(s0, 3), round(s1, 3)],
                                                       axes=[x.get("axis") for x in t["dims"]], peaks=len(t.get("peaks", []))))
            return True
    for q in t.get("peaks", []):
        for pos, dx in zip(q.get("pos") or [], d):
            if pos.get("ppm") is not None:
                pos["ppm"] = float(pos["ppm"]) + dx
    sp["axis_shift"] = cur
    sp.setdefault("frame_log", []).append(dict(when=now(), moved=[round(x, 5) for x in d], axes=[x.get("axis") for x in t["dims"]], peaks=len(t.get("peaks", []))))
    return True


def load(expdir: str):
    p = peaks_path(expdir)
    if not os.path.isfile(p):
        return None
    t = json.load(open(p))
    if t.get("format") not in FORMATS:
        raise ValueError(f"{p} is not a Pheasant NMR peak table")
    t.pop("experimental", None)                        # sample information is kept apart (sampleinfo.py); an early table may still carry it
    if follow_frame(expdir, t):                        # the spectrum was shifted since: the peaks follow (written back, so that every reader sees the same positions)
        save(expdir, t)
    return t


def save(expdir: str, table: dict) -> str:
    table["format"] = FORMAT
    table["updated"] = now()
    cur = _frame_now(expdir, table)
    if cur is not None:
        table.setdefault("spectrum", {})["axis_shift"] = cur       # the positions saved now belong to the axes as they are now
    p = peaks_path(expdir)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(table, fh, indent=1)
    os.replace(tmp, p)
    return p


def from_analysis(analysis: dict, dims=None, job: str = "", experiment: str = "") -> dict:
    """The table of the peaks of an Analysis (``analysis.json``: x0 = 1H ppm, y0 = 15N ppm, label, residue number, fit result)."""
    t = new_table(job, dims or [dict(axis="1H"), dict(axis="15N")], experiment)
    for i, p in enumerate(analysis.get("peaks") or [], 1):
        q = new_peak(i, [p["x0"], p["y0"]], label=p.get("label") or "")
        if q["assignment"]["resn"] is None and p.get("resn") is not None:
            q["assignment"]["resn"] = int(p["resn"])
        q["origin"] = dict(kind="analysis")
        if p.get("use") is False:
            q["notes"] = "not used in the analysis"
        t["peaks"].append(q)
    return t


def to_analysis_peaks(table: dict) -> list:
    """The peaks as the Analysis tab takes them: x0 (1H ppm), y0 (15N ppm), label, residue number. Only 1H / 15N tables fit that tab."""
    ih, inn = dim_index(table, "1H"), het_index(table)
    if ih is None or inn is None:
        raise ValueError("the Analysis tab works on 1H / 15N peaks; this table has the dimensions " + ", ".join(str(d.get("axis")) for d in table["dims"]))
    out = []
    for p in table["peaks"]:
        a = p.get("assignment") or {}
        out.append(dict(x0=ppm_of(p, ih), y0=ppm_of(p, inn), use=True, manual={}, label=label_of(a) if is_assigned(a) else "", resn=a.get("resn")))
    return out
