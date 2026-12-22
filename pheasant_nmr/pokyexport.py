"""Export a project to POKY / Sparky.

Writes ``<project>/poky/``:
- ``<job>_<experiment>.save`` for every job with a processed spectrum (.ucsf): a Sparky save file pointing at the job's .ucsf (relative path, so the project can be
  moved as a whole), its peaks as ornaments (position, height, and the assignment ``rs`` when every axis is assigned; the Pheasant probability / note as the peak note);
  a 2D gets a view with contour levels from the spectrum's noise, a 3D / 4D none (POKY opens the spectrum; ``vt`` makes a view);
- ``<job>_<experiment>.list``: the same peaks as a POKY peak list (``rp`` reads it), with partial assignments (``?`` per unassigned axis) that a save file cannot hold;
- with ``proj``: ``<project>.proj``, a Sparky project listing the save files and the assigned resonances of the last SpinWeave run (p >= 0.5) under one molecule /
  condition, so POKY opens everything at once.
The format follows the examples shipped with POKY (example/Save, example/Projects). Nothing outside ``poky/`` is written; an existing ``poky/`` is moved to
``poky-<time>/`` first.
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import time
from typing import List, Optional

import numpy as np

from . import peaktable as pt

AA1 = pt.AA1 if hasattr(pt, "AA1") else {}


def _header(path: str):
    """(dimension, points per axis (file order w1 ... wn), nucleus labels) of a UCSF file, from its headers only"""
    with open(path, "rb") as fh:
        raw = fh.read(180 + 128 * 4)
    if raw[:8] != b"UCSF NMR":
        raise ValueError("not a UCSF file: %s" % path)
    nd = raw[10]
    pts, nucs = [], []
    for i in range(nd):
        o = 180 + 128 * i
        nuc, _, n, size, bsize, obs, sw, center = struct.unpack(">6s h 3I 3f", raw[o:o + 32])
        pts.append(int(n))
        nucs.append(nuc.rstrip(b"\0").decode())
    return nd, pts, nucs


def _noise(path: str) -> float:
    from .ucsf import read_ucsf
    d = np.asarray(read_ucsf(path).data, float).reshape(-1)
    d = d[np.random.default_rng(0).integers(0, d.size, min(d.size, 400000))]
    d = d[d != 0]
    return float(1.4826 * np.median(np.abs(d - np.median(d)))) if len(d) else 1.0


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", s).strip("_") or "spectrum"


def axis_map(table: dict, nucs: List[str]) -> List[int]:
    """for every axis of the .ucsf (w1 ... wn) the index of the table position that holds it: the table is written in reverse file order (Pheasant convention);
    checked against the nuclei, else matched by nucleus"""
    labs = [str(d.get("axis") or "") for d in table["dims"]]
    nd = len(labs)
    rev = list(range(nd - 1, -1, -1))
    if [labs[i] for i in rev] == list(nucs):
        return rev
    if labs == list(nucs):
        return list(range(nd))
    left, out = list(range(nd)), []
    for nuc in nucs:
        k = next((i for i in rev if i in left and labs[i] == nuc), None)
        if k is None:
            raise ValueError("the peak table axes %s do not match the spectrum %s" % (labs, list(nucs)))
        left.remove(k)
        out.append(k)
    return out


def _rs(table: dict, p: dict, amap: Optional[List[int]] = None) -> Optional[str]:
    """``|Q4|HA| |L5|HN|`` (w1 ... wn of the .ucsf) when every axis is assigned, else None"""
    from .peakio import _poky_label
    lab = _poky_label(table, p)
    parts = lab.split("-")                                  # in the reverse table order
    nd = len(table["dims"])
    if len(parts) != nd or any("?" in x for x in parts):
        return None
    if amap is not None:
        parts = [parts[nd - 1 - i] for i in amap]
    out, last = [], None
    for x in parts:                                         # "K6N-H": a part without a group shares the previous one (Sparky shorthand)
        m = re.match(r"^([A-Za-z]{0,3}-?\d+)(.+)$", x)
        if m:
            last = m.group(1)
            out.append("|%s|%s|" % (last, m.group(2)))
        elif last and re.match(r"^[A-Za-z][A-Za-z0-9']*$", x):
            out.append("|%s|%s|" % (last, x))
        else:
            return None
    return " ".join(out)


def save_text(name: str, ucsf_rel: str, nd: int, pts: List[int], table: Optional[dict], noise: Optional[float], nucs: Optional[List[str]] = None,
              molecule: Optional[str] = None, condition: str = "pheasant") -> str:
    """a Sparky save file (see the POKY examples): user defaults, the spectrum (pathname, dimension, points), a view (2D), the peaks"""
    L = ["<sparky save file>", "<version 3.115>", "<user>", "set mode 10", "set saveprompt 0", "set saveinterval 1200",
         "default label 2.000000 2 0 0 white", "default line 0.400000 0 2 0 white", "default peak 1.200000 0 1 0 black", "<end user>", "<spectrum>"]
    if molecule:                                   # the same molecule / condition as the project file: POKY puts the peaks' resonances together with its list
        L += ["molecule %s" % molecule, "condition %s" % condition]
    L += ["name %s" % name, "pathname %s" % ucsf_rel, "dimension %d" % nd, "shift " + " ".join("0.000000" for _ in range(nd)), "points " + " ".join(str(n) for n in pts),
         "assignMultiAxisGuess 0", "assignGuessThreshold 0.000000"]
    L += ["assignRange %d 0.100000" % (k + 1) for k in range(nd)]
    L += ["assignFormat " + "-".join("%%a%d" % (k + 1) for k in range(nd))]
    if nd == 2 and noise:
        lo = 8.0 * noise
        L += ["<view>", "name %s" % name, "precision 0", "precision_by_units 0 0 0", "viewmode 0", "show 1 label peak grid peakgroup", "axistype 2",
              "flags crosshair crosshair2 crosshairx atomaxes", "contour.pos 10 %.6g 1.400000 0.000000 red" % lo, "contour.neg 10 %.6g 1.400000 0.000000 green" % -lo,
              "<params>", "orientation 1 0", "location 200 100", "size 600 600", "offset 0.000000 0.000000", "scale 1.000000 1.000000", "zoom 1.000000", "flags 0",
              "<end params>", "<end view>"]
    if table and table.get("peaks") and len(table["dims"]) == nd:
        amap = axis_map(table, nucs) if nucs else list(range(nd - 1, -1, -1))      # w1 = the last position of the table (checked by nucleus)
        L.append("<ornament>")
        for i, p in enumerate(table["peaks"]):
            pos = [p["pos"][k].get("ppm") for k in amap]
            if any(v is None for v in pos):
                continue
            L += ["type peak", "color 0 1 0 black", "flags 0 0 0 0", "id %d" % (p.get("id") or i + 1), "pos " + " ".join("%.4f" % v for v in pos)]
            if p.get("height") is not None:
                L.append("height %.6g %.6g" % (p["height"], p["height"]))
            rs = _rs(table, p, amap)
            if rs:
                L.append("rs " + rs)
            o = p.get("origin") or {}
            note = ("P %.2f" % o["p"]) if isinstance(o.get("p"), (int, float)) else ""
            if p.get("notes"):
                note = (note + " " if note else "") + str(p["notes"]).replace("\n", " ")
            if note:
                L.append("note %s" % note)
        L.append("<end ornament>")
    L.append("<end spectrum>")
    return "\n".join(L) + "\n"


def resonances(project: str, min_p: float = 0.5) -> List[tuple]:
    """(group, atom, ppm) of the last SpinWeave run: backbone N / H / CA / CB / CO and the side-chain C-H groups with p >= min_p"""
    try:
        from .autoassign import service
        R = service.load_result(project)
    except Exception:
        R = None
    if not R:
        return []
    res = R.get("result") or {}
    seq, first = (R.get("inputs") or {}).get("sequence") or "", int((R.get("inputs") or {}).get("first") or 1)
    one = lambda r: seq[r - first] if 0 <= r - first < len(seq) else "X"
    out = {}
    for r in res.get("rows") or []:
        if (r.get("p") or 0) < min_p or r.get("residue") is None:
            continue
        g = "%s%d" % (one(r["residue"]), r["residue"])
        for k, a in (("N", "N"), ("H", "H"), ("CA", "CA"), ("CB", "CB"), ("CO", "C")):
            if r.get(k) is not None:
                out[(g, a)] = float(r[k])
    for x in (res.get("sidechain") or {}).get("rows") or []:
        if x.get("C") is None or (x.get("p") or 0) < min_p:
            continue
        g = "%s%d" % (one(x["residue"]), x["residue"])
        c = x["carbon"]
        out.setdefault((g, c), float(x["C"]))
        h = "H" + c[1:] + {"x": "2", "y": "3"}.get(x.get("tag") or "", "")
        out[(g, h)] = float(x["H"])
    return [(g, a, v) for (g, a), v in sorted(out.items(), key=lambda kv: (int(re.sub(r"\D", "", kv[0][0]) or 0), kv[0][1]))]


def proj_text(saves: List[str], name: str, res: List[tuple]) -> str:
    L = ["<sparky project file>", "<version 3.115>", "<savefiles>"] + saves + ["<end savefiles>", "<options>", "<end options>", "<molecule>", "name %s" % _safe(name),
                                                                              "<condition>", "name pheasant", "<resonances>"]
    L += ["%-12s %10.4f" % ("|%s|%s|" % (g, a), v) for g, a, v in res]
    L += ["<end resonances>", "<end condition>", "<end molecule>"]
    return "\n".join(L) + "\n"


def export(project: str, jobs: Optional[List[str]] = None, proj: bool = False, name: Optional[str] = None) -> dict:
    """Write ``<project>/poky/`` (see the module text). ``jobs``: the jobs to export (default every job with a processed spectrum). Returns dict(folder, files, skipped, notes)."""
    from . import paths
    from .phaser import list_jobs
    from .peakio import write_poky
    project = os.path.realpath(project)
    out = os.path.join(project, "poky")
    notes = []
    if os.path.isdir(out):
        old = out + "-" + time.strftime("%Y%m%d-%H%M%S")
        shutil.move(out, old)
        notes.append("the previous poky/ folder was moved to %s" % os.path.basename(old))
    os.makedirs(out)
    allj = list_jobs(project)
    want = set(jobs) if jobs else None
    files, skipped, saves = [], [], []
    for j in allj:
        if want is not None and j["name"] not in want:
            continue
        d = os.path.join(project, j["name"])
        u = paths.ucsf_path(d)
        if not os.path.isfile(u):
            from .autoassign.tocsy_pick import find_ucsf
            u = find_ucsf(d) or ""
        if not u or not os.path.isfile(u):
            skipped.append("%s: no processed spectrum (.ucsf)" % j["name"])
            continue
        nd, pts, nucs = _header(u)
        if nd < 2:
            skipped.append("%s: 1D" % j["name"])
            continue
        table = pt.load(d)
        base = _safe("%s_%s" % (j["name"], j.get("title") or "/".join(nucs)))
        try:
            noise = _noise(u) if nd == 2 else None
        except Exception:
            noise = None
        rel = os.path.relpath(os.path.realpath(u), out) if not os.path.islink(d) else os.path.relpath(u, out)
        with open(os.path.join(out, base + ".save"), "w") as fh:
            fh.write(save_text(base, rel, nd, pts, table, noise, nucs, molecule=_safe(name or os.path.basename(project)) if proj else None))
        files.append(base + ".save")
        saves.append(base + ".save")
        if table and table.get("peaks") and nd in (2, 3, 4):
            txt, _ = write_poky(table)
            with open(os.path.join(out, base + ".list"), "w") as fh:
                fh.write(txt)
            files.append(base + ".list")
    if proj:
        res = resonances(project)
        pname = _safe(name or os.path.basename(project))
        with open(os.path.join(out, pname + ".proj"), "w") as fh:          # POKY resolves the save files of a project file only by their full path (checked with POKY batch)
            fh.write(proj_text([os.path.join(out, x) for x in saves], pname, res))
        files.append(pname + ".proj")
        notes.append("%d assigned resonances of the last SpinWeave run (p >= 0.5) in the project file" % len(res) if res else "no SpinWeave result: the project file has no resonances")
    notes.append("the save files point at the .ucsf files by relative paths, the project file at the save files by full paths: after moving the project, export again for the .proj")
    return dict(folder=out, files=files, skipped=skipped, notes=notes)
