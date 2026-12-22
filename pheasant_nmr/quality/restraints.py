"""The restraints of a calculation against the ensemble that it made (numpy only): how many NOEs, H-bonds and torsion windows, by sequence separation, and where the ensemble violates them.

The ensemble is a file of ``auto NOE & Structure`` (``downloads/<step>-select_ensemble.pdb``, with hydrogens, residue numbers of the sequence); the restraints are those of the same run: the NOE table of the step
(``R1`` ... ``R5`` for the rounds, ``FINAL`` for Screen, Clean and Water) and, for Screen, Clean and Water, ``restraints/hbond.upl`` and ``restraints/torsion.aco``. An NOE is the r^-6 sum over the proton pairs of its two groups
(a methyl, a CH2, a single proton: the protons on one heavy atom), as in the calculation; it is violated by a model when the distance is more than ``VIOL`` A above its upper limit."""
from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

VIOL = 0.5                                         # A over the upper limit
STEP_TABLE = {"anchor": "R1", "backbone": "R2", "methyl": "R3", "side_chains": "R4", "ambiguous": "R5", "screen": "FINAL", "clean": "FINAL", "water": "FINAL"}
FINAL_STEPS = ("screen", "clean", "water")


def read_models(text: str):
    """(names, resnum, resname, element, X [models, atoms, 3]) of the ATOM records of a multi-model PDB text."""
    models, cur = [], []
    for ln in text.splitlines():
        if ln.startswith("ENDMDL"):
            if cur:
                models.append(cur)
            cur = []
        elif ln.startswith(("ATOM", "HETATM")):
            cur.append(ln)
    if cur:
        models.append(cur)
    if not models:
        raise ValueError("no atoms")
    n = len(models[0])
    models = [m for m in models if len(m) == n]
    f = models[0]
    names = [l[12:16].strip() for l in f]
    resnum = np.array([int(l[22:26]) for l in f])
    resname = [l[17:20].strip() for l in f]
    elem = [(l[76:78].strip() or l[12:16].strip()[:1]).upper() for l in f]
    X = np.array([[[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in m] for m in models])
    return names, resnum, resname, elem, X


def sites(names, resnum, elem, x0) -> Dict[Tuple[int, str], List[int]]:
    """``(residue, site)`` -> atom indices: the hydrogens on one heavy atom (``H`` the amide, ``HB`` the protons on CB, ``HG2`` those on CG2 ...), as in the calculation."""
    from scipy.spatial import cKDTree
    heavy = [i for i, e in enumerate(elem) if e != "H"]
    tree = cKDTree(x0[heavy])
    out: Dict[Tuple[int, str], List[int]] = {}
    for i, e in enumerate(elem):
        if e != "H":
            continue
        d, k = tree.query(x0[i], distance_upper_bound=1.35)
        if not np.isfinite(d):
            continue
        p = heavy[int(k)]
        nm = names[p]
        out.setdefault((int(resnum[i]), "H" if nm == "N" else "H" + nm[1:]), []).append(i)
    return out


def eff(X: np.ndarray, a, b) -> np.ndarray:
    """per model: (sum over the proton pairs of r^-6)^(-1/6) of the groups ``a`` and ``b`` (an atom is not a partner of itself)."""
    a, b = np.asarray(a), np.asarray(b)
    d = np.linalg.norm(X[:, a, None, :] - X[:, None, b, :], axis=-1)
    same = (a[:, None] == b[None, :])[None]
    s = np.where(same, 0.0, np.where(same, 1.0, d) ** -6.0).sum(axis=(1, 2))
    return s ** (-1.0 / 6.0)


def _dih(p: np.ndarray) -> np.ndarray:
    """dihedral angles (degrees) of p [models, 4, 3]."""
    b0, b1, b2 = p[:, 0] - p[:, 1], p[:, 2] - p[:, 1], p[:, 3] - p[:, 2]
    b1 = b1 / np.linalg.norm(b1, axis=1)[:, None]
    v = b0 - (b0 * b1).sum(1)[:, None] * b1
    w = b2 - (b2 * b1).sum(1)[:, None] * b1
    return np.degrees(np.arctan2((np.cross(b1, v) * w).sum(1), (v * w).sum(1)))


def sep_class(sep: int) -> str:
    return "intra" if sep == 0 else "sequential" if sep == 1 else "medium" if sep <= 4 else "long"


def noe_rows(run_dir: str, step: str) -> Tuple[List[dict], str]:
    sub = STEP_TABLE.get(step)
    if not sub:
        raise ValueError("no NOE table for the step %s" % step)
    f = os.path.join(run_dir, sub, "noe_table.csv")
    if not os.path.isfile(f):
        raise ValueError("the NOE table of the step is missing (%s)" % os.path.relpath(f, run_dir))
    return list(csv.DictReader(open(f, encoding="utf-8"))), sub


def parse_hbonds(path: str):
    """[(residue of the C=O, residue of the N-H, limit H...O, limit N...O)] from ``hbond.upl`` (lines ``8 ILE H 20 LEU O 2.40`` and ``8 ILE N 20 LEU O 3.40``)."""
    d: Dict[Tuple[int, int], list] = {}
    for ln in open(path):
        if ln.startswith("#") or not ln.strip():
            continue
        r1, _, a1, r2, _, a2, up = ln.split()
        e = d.setdefault((int(r2), int(r1)), [None, None])
        if a1 == "H":
            e[0] = float(up)
        elif a1 == "N":
            e[1] = float(up)
    return [(a, b, v[0] or 2.4, v[1] or 3.4) for (a, b), v in sorted(d.items())]


def parse_torsions(path: str):
    """[(residue, 'PHI' | 'PSI', lower, upper)] from ``torsion.aco``."""
    out = []
    for ln in open(path):
        if ln.startswith("#") or not ln.strip():
            continue
        n, _, nm, lo, hi = ln.split()
        out.append((int(n), nm, float(lo), float(hi)))
    return out


def analyze(run_dir: str, ens_name: str, text: str) -> dict:
    """The restraint analysis of the ensemble ``ens_name`` (``downloads/<step>-select_ensemble.pdb``) of the run in ``run_dir``; ``text`` is the cleaned PDB text."""
    step = os.path.basename(ens_name)[: -len("-select_ensemble.pdb")] if ens_name.endswith("-select_ensemble.pdb") else ""
    rows, sub = noe_rows(run_dir, step)
    names, resnum, resname, elem, X = read_models(text)
    S = sites(names, resnum, elem, X[0])
    nm = len(X)
    out_noes = []
    vused = []
    for r in rows:
        used = (r.get("removed", "0") in ("0", "")) if sub == "FINAL" and step in ("clean", "water") else True
        a, b = S.get((int(r["strip_res"]), r["strip_site"])), S.get((int(r["partner_res"]), r["partner_site"]))
        if not a or not b or set(a) == set(b):
            continue
        d = eff(X, a, b)
        up = float(r["upper"] or 6.0)
        v = d - up
        i, j = int(r["strip_res"]), int(r["partner_res"])
        if used:
            vused.append(v)
        out_noes.append(dict(id=r["id"], i=i, j=j, si=r["strip_site"], sj=r["partner_site"], kind=r["kind"], sep=abs(i - j), upper=up, klass=r.get("klass", ""), tier=int(r.get("tier") or 0), p=float(r.get("p") or 0), n_cand=int(r.get("n_cand") or 0),
                             dmed=round(float(np.median(d)), 2), dmax=round(float(d.max()), 2), dmin=round(float(d.min()), 2), frac=round(float((v > VIOL).mean()), 3), maxv=round(float(v.max()), 2), used=bool(used),
                             flags=[int(r.get(k) or 0) for k in ("flag_violation", "flag_holdout", "flag_reverse")] if sub == "FINAL" else None, r_tmpl=round(float(r["r_tmpl"]), 2) if r.get("r_tmpl") else None,
                             ai=[names[k] for k in a], aj=[names[k] for k in b], stype=r.get("strip_type", ""), ptype=r.get("partner_type", ""), sss=r.get("strip_ss", ""), pss=r.get("partner_ss", "")))
    res = sorted(set(int(x) for x in resnum))
    # H-bonds and torsion windows of the final restraints (Screen, Clean, Water)
    hb, tor, notes = [], [], []
    idx = {(int(resnum[i]), names[i]): i for i in range(len(names))}
    if step in FINAL_STEPS:
        fh, ft = os.path.join(run_dir, "restraints", "hbond.upl"), os.path.join(run_dir, "restraints", "torsion.aco")
        if os.path.isfile(fh):
            for a, b, lh, ln_ in parse_hbonds(fh):
                if (b, "H") in idx and (a, "O") in idx and (b, "N") in idx:
                    dh = np.linalg.norm(X[:, idx[(b, "H")]] - X[:, idx[(a, "O")]], axis=1)
                    dn = np.linalg.norm(X[:, idx[(b, "N")]] - X[:, idx[(a, "O")]], axis=1)
                    hb.append(dict(a=a, b=b, limH=lh, limN=ln_, dH=round(float(np.median(dh)), 2), dN=round(float(np.median(dn)), 2), frac=round(float(((dh - lh > VIOL) | (dn - ln_ > VIOL)).mean()), 3)))
        if os.path.isfile(ft):
            for n, nmx, lo, hi in parse_torsions(ft):
                q = [(n - 1, "C"), (n, "N"), (n, "CA"), (n, "C")] if nmx == "PHI" else [(n, "N"), (n, "CA"), (n, "C"), (n + 1, "N")]
                if not all(k in idx for k in q):
                    continue
                ang = _dih(X[:, [idx[k] for k in q]])
                width = (hi - lo) % 360.0
                c = lo + width / 2.0
                off = np.abs((ang - c + 180.0) % 360.0 - 180.0) - width / 2.0                # degrees outside the window
                tor.append(dict(res=n, kind=nmx, lo=lo, hi=hi, med=round(float(np.degrees(np.angle(np.exp(1j * np.radians(ang)).mean()))), 1), frac=round(float((off > 10.0).mean()), 3)))
    else:
        notes.append("the H-bonds and torsion windows of a round are not kept; they are listed for Screen, Clean and Water")
    # contact map of the structure: CB (CA for Gly) closer than 8 A in half of the models
    rep = {}
    for r in res:
        k = idx.get((r, "CB"), idx.get((r, "CA")))
        if k is not None:
            rep[r] = k
    keys = sorted(rep)
    P = X[:, [rep[r] for r in keys]]
    D = np.linalg.norm(P[:, :, None, :] - P[:, None, :, :], axis=-1)
    share = (D < 8.0).mean(axis=0)
    contacts = [[keys[a], keys[b], round(float(share[a, b]), 2), round(float(np.median(D[:, a, b])), 1)] for a in range(len(keys)) for b in range(a + 1, len(keys)) if share[a, b] >= 0.5]
    resn = {}
    for i in range(len(names)):
        resn[int(resnum[i])] = resname[i]
    per_model = None
    if vused:
        V = np.array(vused)                                                                 # NOEs used x models
        per_model = dict(gt05=[int(x) for x in (V > VIOL).sum(0)], gt03=[int(x) for x in (V > 0.3).sum(0)], max=[round(float(x), 2) for x in V.max(0)])
    pattern = None
    try:                                                                                    # the sequential / medium-range NOE pattern (noepattern.py)
        from . import noepattern as NP
        phi, psi = NP.phipsi(X, names, resnum)
        project = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(run_dir))))
        pattern = NP.analyze(out_noes, res, NP.cnn_ss_of(project), NP.ss_from_phipsi(phi, psi))
    except Exception as e:
        pattern = dict(error=str(e))
    return dict(step=step, per_model=per_model, source=("%s/noe_table.csv" % sub), n_models=nm, residues=[[r, resn[r]] for r in res], noes=out_noes, hbonds=hb, torsions=tor, contacts=contacts, viol=VIOL, notes=notes,
                n_removed=sum(1 for n in out_noes if not n["used"]), pattern=pattern)
