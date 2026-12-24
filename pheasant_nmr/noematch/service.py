"""NOEmatch in Pheasant NMR (TEST, off by default). The author's role for it: an independent second opinion next to autoNOE (validation, guidance
for the assignment guesses, a consensus), not a claim that it improves the structures.

``run_case``: the HSQC peaks (roots), the NOESY peaks and a template -> NOEmatch's own resonance assignment (assignment.csv, shifts_noematch.nef). Step 1 (features)
runs in the Python with OpenMM (hydrogens for a template without them), step 2 (the model) in a Python with torch (``PHEASANT_TORCH_PYTHON``, this Python, or a
known one); the two may be the same (bin/install.sh --4d). ``calibrated``: NOEmatch's table moved onto the SpinWeave frame (median offsets per nucleus, robust).
The consensus with autoNOE in the structure calculation is ``structure/calc3d/consensus.py``."""
from __future__ import annotations

import collections
import glob
import json
import os
import subprocess
import sys
from typing import Callable, List, Optional

import numpy as np

from .. import userdirs

TORCH_CANDIDATES = ("/opt/software/anaconda3/bin/python3",)
_TORCH: Optional[dict] = None


def package_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def search_dirs() -> List[str]:
    return userdirs.model_dirs() + [os.path.join(sys.prefix, "share", "pheasant", "models"), os.path.join(package_root(), "data", "models")]


def models() -> List[str]:
    """the NOEmatch model files (``NOEmatch*.pt``) of the first folder that has any"""
    for d in search_dirs():
        g = sorted(glob.glob(os.path.join(d, "NOEmatch*.pt")))
        if g:
            return g
    return []


def _can_torch(py: str) -> Optional[dict]:
    try:
        r = subprocess.run([py, "-c", "import torch, scipy, numpy, json; print(json.dumps(dict(torch=torch.__version__, cuda=torch.cuda.is_available())))"],
                           capture_output=True, text=True, timeout=120)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def torch_python(refresh: bool = False) -> dict:
    """the Python that runs the model: ``PHEASANT_TORCH_PYTHON``, this Python, or a known one; ``ok`` False when none can import torch"""
    global _TORCH
    if _TORCH is not None and not refresh:
        return _TORCH
    tried = []
    for py in [userdirs.env("PHEASANT_TORCH_PYTHON"), sys.executable] + list(TORCH_CANDIDATES):
        if not py or not os.path.isfile(py) or py in tried:
            continue
        tried.append(py)
        info = _can_torch(py)
        if info:
            _TORCH = dict(ok=True, python=py, tried=tried, **info)
            return _TORCH
    _TORCH = dict(ok=False, python=None, tried=tried, install="NOEmatch needs torch: the installer with --4d (bin/install.sh, install_mac.sh), or set PHEASANT_TORCH_PYTHON to a Python with torch and scipy")
    return _TORCH


def _step(py: str, args: List[str], log_path: str) -> dict:
    env = dict(os.environ, PYTHONPATH=package_root() + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUTF8="1")
    r = subprocess.run([py, "-X", "utf8", "-m", "pheasant_nmr.noematch.case"] + args, capture_output=True, text=True, env=env)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write("$ %s %s\n%s%s\n" % (py, " ".join(args), r.stdout, r.stderr))
    if r.returncode != 0:
        raise RuntimeError("NOEmatch %s failed (%s): %s" % (args[0], os.path.basename(log_path), (r.stderr.strip().splitlines() or ["?"])[-1][:300]))
    return json.loads(r.stdout.strip().splitlines()[-1])


def hsqc_dirs(project: str) -> dict:
    """the 15N-HSQC and 13C-HSQC experiment folders of the project's SpinWeave run (its inputs)"""
    from ..autoassign import service as aas
    sw = aas.load_result(project)
    if not sw:
        raise ValueError("NOEmatch needs the project's SpinWeave run (its 15N-HSQC and 13C-HSQC lists are the roots)")
    lists = sw["inputs"].get("lists") or []
    out, ro = {}, {}
    spec = {x.get("job"): x for x in sw["result"].get("spectra") or []}
    for kind, key in (("HSQC", "hsqc15"), ("HSQC13C", "hsqc13")):
        j = next((u["job"] for u in lists if u.get("kind") == kind), None)
        if j is None:
            raise ValueError("NOEmatch needs a %s list in the SpinWeave run" % ("15N-HSQC" if kind == "HSQC" else "13C-HSQC"))
        out[key] = aas._expdir(project, j)
        ro[key] = (spec.get(j) or {}).get("offsets") or {}          # SpinWeave's offsets of the list (13C-HSQC: onto the CA / CB of the backbone assignment)
    out["root_offsets"] = ro
    return out


def anchors_from(case_npz: str, assigned: dict, first: int, off: dict, p_min: float = 0.9, tol=dict(N=0.2, H=0.02, C=0.2)) -> List[List[int]]:
    """SpinWeave's confident atoms (p >= p_min) as NOEmatch anchors [[root, node], ...]: an amide (H, N) or a CH / methyl (C, H) whose position, moved into the frame of
    the HSQC peaks (SpinWeave + ``off``, the median offsets of ``calibrated``), has exactly one root within ``tol`` that is not nearer to another atom. CH2 protons and the
    Val / Leu methyl pairs are not anchored (their names are not stereospecific in SpinWeave)."""
    from .features import METHYL_PAIRS, AA3
    D = np.load(case_npz, allow_pickle=False)
    roots = D["roots"]
    nk = {str(k): i for i, k in enumerate(D["node_key"])}
    seq = str(D["seq"])
    want = []                                                  # (kind, X, H, node index)
    for r in assigned.get("rows") or []:
        if r.get("N") is None or r.get("H") is None or (r.get("p") or 0) < p_min:
            continue
        s = int(r["residue"]) - first + 1
        j = nk.get("%d:H" % s)
        if j is not None:
            want.append((0, float(r["N"]) + off.get("N", 0.0), float(r["H"]) + off.get("H", 0.0), j))
    for r in ((assigned.get("sidechain") or {}).get("rows") or []):
        if (r.get("p") or 0) < p_min or r.get("tag") not in (None, "") or r.get("C") is None or r.get("H") is None:
            continue
        s = int(r["residue"]) - first + 1
        if not 1 <= s <= len(seq):
            continue
        c = r["carbon"]
        j = nk.get("%d:H%s" % (s, c[1:]))
        if j is None:
            if (AA3[seq[s - 1]], "M" + c) in METHYL_PAIRS:
                continue
            j = nk.get("%d:M%s" % (s, c))
        if j is not None:
            want.append((2, float(r["C"]) + off.get("C", 0.0), float(r["H"]) + off.get("HC", 0.0), j))
    out, used_r, used_n = [], set(), set()
    for kind, X, Hh, j in want:
        k = np.where(roots[:, 0] == kind)[0]
        tx = tol["N"] if kind == 0 else tol["C"]
        d = np.hypot((roots[k, 1] - X) / tx, (roots[k, 2] - Hh) / tol["H"])
        hit = k[d <= 1.0]
        if len(hit) != 1 or hit[0] in used_r or j in used_n:
            continue
        rr = int(hit[0])
        near = [w for w in want if w[0] == kind and w[3] != j and np.hypot((roots[rr, 1] - w[1]) / tx, (roots[rr, 2] - w[2]) / tol["H"]) < np.hypot((roots[rr, 1] - X) / tx, (roots[rr, 2] - Hh) / tol["H"])]
        if near:
            continue
        used_r.add(rr)
        used_n.add(j)
        out.append([rr, int(j)])
    return out


def merge_tables(sw: dict, nm: dict, p_min: float = 0.9) -> dict:
    """NOEmatch guides the assignment: SpinWeave's atoms with p >= p_min are kept; a residue whose amide SpinWeave has with p < p_min (or not at all) takes NOEmatch's
    backbone row, a side-chain carbon group (all protons of one carbon) that SpinWeave has with p < p_min (or not at all) takes NOEmatch's group. Both tables in the
    SpinWeave frame (``calibrated``)."""
    import copy
    rows = {int(r["residue"]): r for r in sw["rows"]}
    nrow = {int(r["residue"]): r for r in nm["rows"] if r.get("N") is not None and r.get("H") is not None}
    out_rows, n_bb = [], 0
    for res in sorted(set(rows) | set(nrow)):
        a = rows.get(res)
        if a is not None and a.get("N") is not None and a.get("H") is not None and (a.get("p") or 0) >= p_min:
            out_rows.append(a)
        elif res in nrow:
            b = dict(nrow[res], aa=(a or nrow[res]).get("aa"), source="NOEmatch")
            out_rows.append(b)
            n_bb += 1
        elif a is not None:
            out_rows.append(a)
    sc_sw = collections.defaultdict(list)
    for r in ((sw.get("sidechain") or {}).get("rows") or []):
        sc_sw[(int(r["residue"]), r["carbon"])].append(r)
    sc_nm = collections.defaultdict(list)
    for r in ((nm.get("sidechain") or {}).get("rows") or []):
        sc_nm[(int(r["residue"]), r["carbon"])].append(r)
    sc, n_sc = [], 0
    for key in sorted(set(sc_sw) | set(sc_nm)):
        g = sc_sw.get(key)
        if g and all((r.get("p") or 0) >= p_min for r in g):
            sc += g
        elif key in sc_nm:
            sc += [dict(r, source="NOEmatch") for r in sc_nm[key]]
            n_sc += 1
        elif g:
            sc += g
    side = copy.deepcopy(sw.get("sidechain") or {})
    side["rows"] = sc
    return dict(sw, rows=out_rows, sidechain=side, merged=dict(backbone_from_noematch=n_bb, carbon_groups_from_noematch=n_sc, p_min=p_min))


def run_case(C: dict, prep_python: str = None, log: Callable = print, anchor: dict = None) -> dict:
    """C = dict(name, out, seq, first, hsqc15, hsqc13, noesy15, noesy13, template) -> the summary (and the files in C['out']).
    ``anchor`` = dict(assigned, p_min): then a second prediction with SpinWeave's confident atoms fixed (``anchors_from``) in C['out']/anchored; its NEF is returned."""
    ms = models()
    if not ms:
        raise ValueError("no NOEmatch model (NOEmatch*.pt) in " + ", ".join(search_dirs()))
    tp = torch_python()
    if not tp["ok"]:
        raise ValueError(tp["install"])
    os.makedirs(C["out"], exist_ok=True)
    cj = os.path.join(C["out"], "case.json")
    json.dump(C, open(cj, "w"), indent=1)
    lp = os.path.join(C["out"], "noematch.log")
    info = _step(prep_python or sys.executable, ["prep", cj], lp)
    log("NOEmatch features: %d 15N roots (%d NH2 / indole), %d 13C roots, %d template protons; roots moved onto SpinWeave's frame by %s; NOESY: %s" % (
        info["roots15"], info["nh2_indole"], info["roots13"], info["nodes"], json.dumps(info.get("root_offsets") or {}),
        "; ".join("%s %d peaks, %.0f %% on a root, offsets %+.2f / %+.3f ppm" % (x["kind"], x["peaks"], 100 * x["match"], x["offset_heavy"], x["offset_H"]) for x in info["noesy"])))
    summ = _step(tp["python"], ["predict", cj] + ms, lp)
    log("NOEmatch assignment (%s, torch %s on %s): " % (", ".join(summ.get("models", [])), tp.get("torch"), summ.get("device")) +
        "; ".join("%s %d of %d roots (p >= 0.9: %d)" % (k, summ[k]["assigned"], summ[k]["roots"], summ[k]["p_ge_0_9"]) for k in ("amide", "NH2/indole", "CH")))
    res = dict(prep=info, summary=summ, nef=os.path.join(C["out"], "shifts_noematch.nef"))
    if anchor:
        _, off = calibrated(open(res["nef"]).read(), anchor["assigned"], C["seq"], int(C.get("first", 1)), log=lambda *a: None)
        A = anchors_from(os.path.join(C["out"], "case.npz"), anchor["assigned"], int(C.get("first", 1)), off, float(anchor.get("p_min", 0.9)))
        ad = os.path.join(C["out"], "anchored")
        os.makedirs(ad, exist_ok=True)
        json.dump(A, open(os.path.join(ad, "anchors.json"), "w"))
        C2 = dict(C, pred_out=ad, anchors=os.path.join(ad, "anchors.json"))
        cj2 = os.path.join(ad, "case.json")
        json.dump(C2, open(cj2, "w"), indent=1)
        s2 = _step(tp["python"], ["predict", cj2] + ms, lp)
        log("NOEmatch with SpinWeave's confident atoms fixed (p >= %g: %d anchors): " % (float(anchor.get("p_min", 0.9)), len(A)) +
            "; ".join("%s %d of %d roots" % (k, s2[k]["assigned"], s2[k]["roots"]) for k in ("amide", "NH2/indole", "CH")))
        res.update(anchored=s2, nef_free=res["nef"], nef=os.path.join(ad, "shifts_noematch.nef"), anchors=len(A))
    return res


def calibrated(nef: str, assigned: dict, seq: str, first: int, log: Callable = print):
    """NOEmatch's table moved onto the SpinWeave frame: median (NOEmatch - SpinWeave) over residues with both values, N from N, H from the amide H, C from CA + CB,
    side-chain protons on their own (SpinWeave's synced 1H vs the raw 13C-HSQC); robust (the median of the atoms within 0.5 ppm, wrong assignments out).
    Returns (nef text, offsets)."""
    from ..autoassign import writeback as WB
    rows = {int(r["residue"]): r for r in assigned["rows"]}
    ai = collections.defaultdict(dict)
    for l in nef.splitlines():
        t = l.split()
        if len(t) == 6 and t[0] == "A":
            ai[int(t[1])][t[3]] = float(t[4])
    d = collections.defaultdict(list)
    for r, a in ai.items():
        w = rows.get(r)
        if not w:
            continue
        for at, k, nuc in (("N", "N", "N"), ("H", "H", "H"), ("CA", "CA", "C"), ("CB", "CB", "C")):
            if at in a and w.get(k) is not None:
                d[nuc].append(a[at] - float(w[k]))
    A_ = WB.Assigned(assigned, seq, int(first), 0.3)
    for res, lst in A_.protons.items():
        for nm, c, tag, h, p_ in lst:
            if nm in ai.get(res, {}):
                d["HC"].append(ai[res][nm] - h)
    off = {}
    for n, v in d.items():
        v = np.array(v)
        o = float(np.median(v)) if len(v) >= 10 else 0.0
        for _ in range(3):
            w = v[np.abs(v - o) <= 0.5]
            if len(w) >= 10:
                o = float(np.median(w))
        off[n] = o
    log("NOEmatch table onto the SpinWeave frame (median NOEmatch - SpinWeave): " + ", ".join("%s %+.3f ppm (%d atoms, %d within 0.5 ppm)" % (
        n, off[n], len(d[n]), int(np.sum(np.abs(np.array(d[n]) - off[n]) <= 0.5))) for n in sorted(off)))
    out = []
    for l in nef.splitlines():
        t = l.split()
        if len(t) == 6 and t[0] == "A":
            nuc = t[3][0] if t[3][0] in "HNC" else ""
            nuc = "HC" if nuc == "H" and t[3] not in ("H", "HN") else nuc
            v = float(t[4]) - off.get(nuc, 0.0)
            l = "      %s %s %s %s %.4f %s" % (t[0], t[1], t[2], t[3], v, t[5])
        out.append(l)
    return "\n".join(out), off


def agreement(ai_assigned: dict, assigned: dict, tol=dict(H=0.03, N=0.3)) -> dict:
    """per residue: does NOEmatch put the same amide peak (H, N within tol) on the residue as SpinWeave? (counts, and the residues that differ)"""
    sw = {int(r["residue"]): r for r in assigned["rows"] if r.get("H") is not None and r.get("N") is not None}
    ai = {int(r["residue"]): r for r in ai_assigned["rows"] if r.get("H") is not None and r.get("N") is not None}
    same, diff, only_sw, only_ai = [], [], [], []
    for res in sorted(set(sw) | set(ai)):
        a, b = sw.get(res), ai.get(res)
        if a and b:
            ok = abs(float(a["H"]) - float(b["H"])) <= tol["H"] and abs(float(a["N"]) - float(b["N"])) <= tol["N"]
            (same if ok else diff).append(res)
        elif a:
            only_sw.append(res)
        else:
            only_ai.append(res)
    return dict(same=len(same), differ=len(diff), spinweave_only=len(only_sw), noematch_only=len(only_ai), differ_residues=diff)
