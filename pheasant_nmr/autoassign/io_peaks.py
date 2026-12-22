"""Readers for peak lists.  Formats seen so far:

* Sparky / Poky ``.list`` as written by ARTINA: header ``Assignment w1 w2 [w3]``,
  rows ``?-?-? x y z`` (no height column in the R4 example).
* XEASY ``.peaks`` (2D HSQC from ARTINA): ``#INAME`` lines + rows
  ``idx w1 w2 color type volume ...``.
* CSV with a header naming the axes (N,H,C...) - for hand-made lists.
"""
from __future__ import annotations

import os
import re
import numpy as np
from typing import List, Optional

from .model import EXPERIMENTS, PeakList, canonical_kind


def _kind_from_name(path: str) -> Optional[str]:
    stem = os.path.basename(path)
    head = re.split(r"[_.]", stem)[0]
    return canonical_kind(head)


def read_sparky_list(path: str, kind: str, name: Optional[str] = None) -> PeakList:
    d = len(EXPERIMENTS[kind])
    rows, heights = [], []
    for line in open(path):
        p = line.split()
        if not p or p[0].lower().startswith("assignment"):
            continue
        try:
            vals = [float(x) for x in p[1:]]
        except ValueError:
            continue
        if len(vals) < d:
            continue
        rows.append(vals[:d])
        heights.append(vals[d] if len(vals) > d else np.nan)
    h = np.array(heights)
    return PeakList(name or os.path.basename(path), kind, np.array(rows),
                    None if np.all(np.isnan(h)) else h, path)


def read_xeasy(path: str, kind: Optional[str] = None, name: Optional[str] = None) -> PeakList:
    inames, rows = [], []
    for line in open(path):
        if line.startswith("#INAME"):
            inames.append(line.split()[2])
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        rows.append([float(x) for x in p[1:1 + len(inames)]])
    if kind is None:
        names = tuple(x.upper() for x in inames)
        if names == ("N", "H"):
            kind = "HSQC"
        else:
            raise ValueError(f"cannot infer experiment from INAME {inames}; pass kind=")
    return PeakList(name or os.path.basename(path), kind, np.array(rows), None, path)


NEF_KIND = {"3d hnco": "HNCO", "3d hn(ca)co": "HNcaCO", "3d cbcaconh": "CBCAcoNH", "3d hnca": "HNCA",
            "3d hn(co)ca": "HNcoCA", "3d hncacb": "CBCANH", "3d (h)n(ca)nnh": "HNCANNH", "3d hncannh": "HNCANNH",
            "3d c(co)nh": "CcoNH", "3d hcconh": "HcoNH"}


def read_nef(path: str, kind: Optional[str] = None, name: Optional[str] = None) -> PeakList:
    """Pheasant NMR / NEF spectrum.  Axis order is taken from ``_nef_spectrum_dimension.axis_code`` and re-ordered to
    EXPERIMENTS[kind].  Heights keep their sign.  For (H)N(CA)NNH the detected 15N (the one paired with the 1H,
    dimension 2 in Pheasant NMR files) becomes F2 and the second 15N becomes F1 ("N1", the origin)."""
    lines = open(path).read().splitlines()
    exp = next((re.search(r"experiment_type\s+'?([^']*?)(?: NUS)?'?\s*$", l).group(1) for l in lines if "experiment_type" in l), "")
    kind = kind or NEF_KIND.get(exp.strip().lower()) or _kind_from_name(path)
    if kind is None:
        raise ValueError(f"unknown NEF experiment type {exp!r}")
    dim_cols, peak_cols, dim_rows, peak_rows = [], [], [], []
    mode = None
    for l in lines:
        t = l.strip()
        if t.startswith("_nef_spectrum_dimension."):
            mode = "dim"; dim_cols.append(t.split(".")[1]); continue
        if t.startswith("_nef_peak."):
            mode = "peak"; peak_cols.append(t.split(".")[1]); continue
        if not t or t.startswith(("loop_", "save_", "#")):
            continue
        if t.startswith("stop_"):
            mode = None; continue
        if mode == "dim": dim_rows.append(t.split())
        elif mode == "peak": peak_rows.append(t.split())
    ax = [r[dim_cols.index("axis_code")] for r in dim_rows]
    cols = peak_cols; rows = [("peak", r) for r in peak_rows]
    h_i = cols.index("height"); pos_i = [cols.index(f"position_{k + 1}") for k in range(len(ax))]
    xs, hs = [], []
    for r in rows:
        if r[0] != "peak": continue
        v = r[1]
        xs.append([float(v[i]) for i in pos_i]); hs.append(float(v[h_i]) if v[h_i] != "." else np.nan)
    xs = np.array(xs); hs = np.array(hs)
    frames = EXPERIMENTS[kind]
    order = []
    used = set()
    if kind == "HNCANNH":
        want = {"H": [0], "N": [1], "N1": [2]}
        order = [want[f][0] for f in frames]
    else:
        for f in frames:
            code = {"H": "1H", "N": "15N", "CALI": "13C", "CO": "13C", "HALI": "1H", "N1": "15N"}[f]
            k = next(i for i, a in enumerate(ax) if a == code and i not in used)
            used.add(k); order.append(k)
    return PeakList(name or os.path.basename(path), kind, xs[:, order], hs, path)


def read_csv_peaks(path: str, kind: str, name: Optional[str] = None) -> PeakList:
    """Pheasant NMR CSV table: header ppm_1H, ppm_15N, ppm_X (+ height).  Columns are in acquisition order H, N, X;
    they are re-ordered to EXPERIMENTS[kind] (X first)."""
    import csv
    rows = list(csv.reader(open(path)))
    head = rows[0]
    pc = [i for i, h in enumerate(head) if h.startswith("ppm_")]
    hi = head.index("height")
    xyz = np.array([[float(r[pc[2]]), float(r[pc[1]]), float(r[pc[0]])] for r in rows[1:] if r])
    ht = np.array([float(r[hi]) for r in rows[1:] if r])
    return PeakList(name or os.path.basename(path), kind, xyz, ht, path)


def read_list(path: str, kind: Optional[str] = None, name: Optional[str] = None) -> PeakList:
    if path.endswith(".nef"):
        return read_nef(path, kind, name)
    kind = kind or _kind_from_name(path)
    if path.endswith(".peaks"):
        return read_xeasy(path, kind, name)
    if kind is None:
        raise ValueError(f"cannot infer experiment type from file name: {path}")
    return read_sparky_list(path, kind, name)


BACKBONE = ("HSQC", "HNCA", "HNcoCA", "HNCO", "HNcaCO", "CBCANH", "CBCAcoNH", "HNCANNH")


def read_dir(directory: str, verbose: bool = True, kinds=BACKBONE) -> List[PeakList]:
    """Read every file whose name maps to one of ``kinds`` (backbone experiments by default;
    side-chain lists and 13C-HSQC are skipped on purpose)."""
    out = []
    for fn in sorted(os.listdir(directory)):
        if not fn.endswith((".list", ".peaks")):
            continue
        kind = _kind_from_name(fn)
        if kind is None or (kinds is not None and kind not in kinds):
            if verbose:
                print(f"  skip {fn}: not a backbone experiment")
            continue
        out.append(read_list(os.path.join(directory, fn), kind))
    return out


def read_backbone_set(directory: str, hsqc: Optional[str] = None):
    """The peak lists of the backbone experiments of a folder of Pheasant NMR exports (NEF; the HSQC as a Sparky / Poky ``.list``): ``(lists, hnn_lists)`` where ``lists`` has the HSQC first and
    ``hnn_lists`` the (H)N(CA)NNH ones. ``hsqc``: the file name of the HSQC list; default the only ``.list`` whose name has ``hsqc`` and ``15N`` (an assigned list of another sample is not read as
    input). A NEF file of another kind (side chain, NOESY) is skipped."""
    names = sorted(os.listdir(directory))
    if hsqc is None:
        c = [n for n in names if n.lower().endswith((".list", ".csv", ".nef")) and "hsqc" in n.lower() and "15n" in n.lower() and "13c" not in n.lower()]
        if len(c) != 1:
            raise ValueError("choose the HSQC list: %s" % (", ".join(c) if c else "no file with hsqc and 15N in its name in " + directory))
        hsqc = c[0]
    lists, hnn_lists = [read_list(os.path.join(directory, hsqc), "HSQC", "HSQC")], []
    for fn in names:
        if not fn.lower().endswith(".nef") or fn == hsqc:
            continue
        try:
            pl = read_nef(os.path.join(directory, fn))
        except (ValueError, StopIteration):
            continue
        if pl.kind not in BACKBONE or pl.kind == "HSQC":
            continue
        pl.name = os.path.splitext(fn)[0]
        (hnn_lists if pl.kind == "HNCANNH" else lists).append(pl)
        if pl.kind != "HNCANNH":
            pl.name = pl.kind
    return lists, hnn_lists


_SC_RULES = [("CcoNH", re.compile(r"^c\(?co\)?nh$|^cconh$")), ("HBHAcoNH", re.compile(r"hbha\(?co\)?nh")), ("HBHANH", re.compile(r"hbhanh")), ("HcoNH", re.compile(r"^h\(?cco\)?nh$|^hcconh$")),
             ("TOCSY", re.compile(r"(15n|n15).*tocsy|tocsy.*(15n|n15)")), ("NOESY", re.compile(r"(15n|n15).*noesy|noesy.*(15n|n15)"))]


def side_chain_kind(filename: str) -> Optional[str]:
    """The kind of a side-chain list by its file name (``27-CCONH.csv``, ``29-N15-TOCSY.csv``, ``30-HBHACONH.csv``, ``36-N15-NOESY.csv``, ``63-H(CCO)NH.csv``): ``CcoNH``, ``HBHAcoNH``,
    ``HcoNH``, ``TOCSY`` or ``NOESY`` (15N-edited ones); None for the others (13C-NOESY, HCCH-TOCSY, 13C-HSQC)."""
    stem = re.sub(r"^\d+[-_ ]*", "", os.path.splitext(os.path.basename(filename))[0]).lower().replace(" ", "")
    for kind, rx in _SC_RULES:
        if rx.search(stem):
            return kind
    return None


def read_side_chain_set(directory: str) -> List[PeakList]:
    """The 15N-edited side-chain lists of a folder (CSV tables of the Peaks tab, or NEF): C(CO)NH, 15N-TOCSY-HSQC, HBHA(CO)NH, H(CCO)NH, 15N-NOESY-HSQC. Each list is named by its kind."""
    out = []
    for fn in sorted(os.listdir(directory)):
        kind = side_chain_kind(fn)
        if kind is None or not fn.lower().endswith(".csv"):
            continue
        out.append(read_csv_peaks(os.path.join(directory, fn), kind, kind))
    return out
