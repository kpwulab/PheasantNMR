"""Torsion windows, backbone H-bonds and the template reference (numpy only; atoms by (residue number, name))."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

HB_FLOOR, TOR_FLOOR, HB_CAP = 10, 40, 60


def dihedral(p) -> float:
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))


def phi_psi(names: dict, x: np.ndarray, res: int) -> Tuple[Optional[float], Optional[float]]:
    try:
        phi = dihedral(x[[names[(res - 1, "C")], names[(res, "N")], names[(res, "CA")], names[(res, "C")]]])
    except KeyError:
        phi = None
    try:
        psi = dihedral(x[[names[(res, "N")], names[(res, "CA")], names[(res, "C")], names[(res + 1, "N")]]])
    except KeyError:
        psi = None
    return phi, psi


def template_ss(text: str, chain: Optional[str], pdb_to_seq: dict) -> Dict[int, str]:
    """H / E / L by residue number of the sequence (DSSP rules of the template)."""
    from .. import dssp
    r = dssp.assign(text, chain or None)
    return {pdb_to_seq[n]: s for n, s in zip(r["nums"], r["ss3"]) if n in pdb_to_seq}


def torsion_windows(source: str, names: dict, x: np.ndarray, ss: Dict[int, str], cnnshift_rows: Optional[list], width: float = 40.0, fallback: bool = True) -> Tuple[List[dict], str]:
    """phi / psi windows (centre +- ``width`` degrees) as ``[dict(res, phi, psi, W)]``: ``cnnshift`` the residues with a confident phi / psi from the shifts (confidence >= 0.8), ``template`` the phi / psi of the
    template in its helices and strands, ``both`` the shifts where they are confident and the template elsewhere in the regular structure. Never empty: without any, every residue of the template gets
    +-60 degrees. Returns (list, note)."""
    out: Dict[int, dict] = {}
    n_cs = n_t = 0
    if source in ("cnnshift", "both") and cnnshift_rows:
        for r in cnnshift_rows:
            if r.get("phi_cs") is not None and r.get("psi_cs") is not None and (r.get("cs_conf") or 0) >= 0.8:
                out[int(r["resnum"])] = dict(res=int(r["resnum"]), phi=float(r["phi_cs"]), psi=float(r["psi_cs"]), W=width)
                n_cs += 1
    if source in ("template", "both") or (source == "cnnshift" and not out and fallback):
        for res, s in ss.items():
            if res in out or s not in ("H", "E"):
                continue
            phi, psi = phi_psi(names, x, res)
            if phi is not None and psi is not None:
                out[res] = dict(res=res, phi=phi, psi=psi, W=width)
                n_t += 1
    note = "%d residues from the shifts (CNNShift), %d from the template" % (n_cs, n_t)
    if len(out) < 10 and fallback:
        for res in sorted({k[0] for k in names}):
            phi, psi = phi_psi(names, x, res)
            if phi is not None and psi is not None and res not in out:
                out[res] = dict(res=res, phi=phi, psi=psi, W=60.0)
        note += "; fewer than 10 windows: every residue of the template with +-60 degrees"
    return [out[k] for k in sorted(out)], note


def torsion_restraints(names: dict, tors: List[dict]) -> list:
    r = []
    for t in tors:                                                          # phi or psi alone, and a width per angle (Wphi / Wpsi), for given restraints
        n = t["res"]
        for nm, q, key in (("PHI", [(n - 1, "C"), (n, "N"), (n, "CA"), (n, "C")], "phi"), ("PSI", [(n, "N"), (n, "CA"), (n, "C"), (n + 1, "N")], "psi")):
            if key in t and all(k in names for k in q):
                c, W = t[key], t.get("W" + key, t.get("W"))
                r.append((nm, [names[k] for k in q], list(t.get(key + "_ranges") or [(c - W, c + W)])))   # several ranges = alternatives (given restraints)
    return r


def template_hbonds(names: dict, x: np.ndarray, ss: Dict[int, str]) -> dict:
    """The backbone H-bonds of the template inside its helices and strands: H(b) ... O(a) <= 2.5 A and N(b) ... O(a) <= 3.4 A, |a - b| >= 3 (a: residue of the C=O, b: residue of the N-H)."""
    acc = []
    ress = sorted({k[0] for k in names})
    for b in ress:
        if ss.get(b) not in ("H", "E") or (b, "H") not in names or (b, "N") not in names:
            continue
        for a in ress:
            if abs(a - b) < 3 or ss.get(a) not in ("H", "E") or (a, "O") not in names:
                continue
            if np.linalg.norm(x[names[(b, "H")]] - x[names[(a, "O")]]) <= 2.5 and np.linalg.norm(x[names[(b, "N")]] - x[names[(a, "O")]]) <= 3.4:
                acc.append([a, b])
    return dict(accepted=acc)


def hbond_restraints(names: dict, hb: dict):
    from .noe import Restraint
    R = []
    for ra, rb in hb["accepted"]:
        if (rb, "H") in names and (ra, "O") in names and (rb, "N") in names:
            R.append(Restraint("hb%d_%d_H" % (ra, rb), [names[(rb, "H")]], [names[(ra, "O")]], 2.4, 1.7, "hbond"))
            R.append(Restraint("hb%d_%d_N" % (ra, rb), [names[(rb, "N")]], [names[(ra, "O")]], 3.4, 2.6, "hbond"))
    return R


def update_restraints(names: dict, X: np.ndarray, hb: dict, tors: List[dict]):
    """After a round: H-bonds that the ensemble does not keep (H...O > 2.9 A in half of the conformers) are dropped (never below ``HB_FLOOR``), new ones that the ensemble keeps are added (at most 10;
    support by NOEs is not required here); torsion windows violated by half of the conformers are widened by 20 degrees up to +-80, then dropped (never below ``TOR_FLOOR``)."""
    keepH, droppedH = [], []
    for ra, rb in hb["accepted"]:
        if (rb, "H") not in names or (ra, "O") not in names:
            continue
        v = float(np.mean([np.linalg.norm(x[names[(rb, "H")]] - x[names[(ra, "O")]]) > 2.9 for x in X]))
        (droppedH if v >= 0.5 else keepH).append((v, [ra, rb]))
    if len(keepH) < HB_FLOOR:
        droppedH.sort()
        need = HB_FLOOR - len(keepH)
        keepH += droppedH[:need]
        droppedH = droppedH[need:]
    have = {tuple(p) for _, p in keepH}
    added = []
    ress = sorted({k[0] for k in names})
    for i in ress:
        for j in ress:
            if abs(i - j) < 3 or (i, j) in have or len(added) >= 10 or len(keepH) + len(added) >= HB_CAP or (j, "H") not in names or (i, "O") not in names or (j, "N") not in names:
                continue
            dh = [np.linalg.norm(x[names[(j, "H")]] - x[names[(i, "O")]]) for x in X]
            dn = [np.linalg.norm(x[names[(j, "N")]] - x[names[(i, "O")]]) for x in X]
            if np.mean([d <= 2.5 for d in dh]) >= 0.8 and np.mean([d <= 3.4 for d in dn]) >= 0.8:
                added.append([i, j])
    new_hb = dict(accepted=[p for _, p in keepH] + added)
    newT, widened = [], 0
    for t in tors:
        n = t["res"]
        def viol(kind):
            q = [(n - 1, "C"), (n, "N"), (n, "CA"), (n, "C")] if kind == "phi" else [(n, "N"), (n, "CA"), (n, "C"), (n + 1, "N")]
            if not all(k in names for k in q):
                return 0.0
            return float(np.mean([abs((dihedral(x[[names[k] for k in q]]) - t[kind] + 180) % 360 - 180) > t["W"] + 10 for x in X]))
        v = max(viol("phi"), viol("psi"))
        t = dict(t)
        if v >= 0.5:
            if t["W"] < 80:
                t["W"] += 20
                widened += 1
            else:
                t["_drop"] = v
        newT.append(t)
    keepT = [t for t in newT if "_drop" not in t]
    if len(keepT) < TOR_FLOOR:
        dropped = sorted([t for t in newT if "_drop" in t], key=lambda t: t["_drop"])
        keepT += [dict(t, W=80) for t in dropped[:TOR_FLOOR - len(keepT)]]
    for t in keepT:
        t.pop("_drop", None)
    return new_hb, keepT, dict(hbond_dropped=len(droppedH), hbond_added=len(added), torsion_widened=widened, torsion_removed=len(newT) - len(keepT))


# ---- torsion windows and H-bonds against an ensemble: per item, and the counts of the cycle table
def torsion_dev(names: dict, X: np.ndarray, t: dict) -> np.ndarray:
    """Degrees by which every conformer of ``X`` lies outside the window of ``t`` (0 inside; the larger of phi and psi; -1 where the angle cannot be measured), and the distance to the
    nearer edge inside the window (negative numbers: -3 = 3 degrees inside the edge). Returns an array [n_conformers, 2]: (outside, inside_margin)."""
    n = t["res"]; out = np.zeros((len(X), 2))
    out[:, 1] = 999.0
    for kind, q in (("phi", [(n - 1, "C"), (n, "N"), (n, "CA"), (n, "C")]), ("psi", [(n, "N"), (n, "CA"), (n, "C"), (n + 1, "N")])):
        if kind not in t or not all(k in names for k in q):
            continue
        idx = [names[k] for k in q]
        for c, x in enumerate(X):
            ang = dihedral(x[idx])
            best = None
            for lo, hi in (t.get(kind + "_ranges") or [(t[kind] - t.get("W" + kind, t.get("W")), t[kind] + t.get("W" + kind, t.get("W")))]):
                w2 = ((hi - lo) % 360.0 or 360.0) / 2.0
                dd = abs((ang - (lo + w2) + 180) % 360 - 180) - w2               # degrees outside this range (negative inside)
                best = dd if best is None else min(best, dd)
            out[c, 0] = max(out[c, 0], best) if best > 0 else out[c, 0]
            out[c, 1] = min(out[c, 1], -best)
    return out


def hbond_dist(names: dict, X: np.ndarray, pair) -> Optional[np.ndarray]:
    """H(b) ... O(a) distance in every conformer (None if the atoms are missing)."""
    ra, rb = pair
    if (rb, "H") not in names or (ra, "O") not in names:
        return None
    return np.linalg.norm(X[:, names[(rb, "H")]] - X[:, names[(ra, "O")]], axis=1)


def restraint_stats(names: dict, X: np.ndarray, E: np.ndarray, hb: Optional[dict], tors: Optional[List[dict]], n_low: int = 20) -> dict:
    """The torsion-window and H-bond rows of the cycle table on the ``n_low`` lowest-energy conformers: windows (angles) used, windows violated by more than 5 / 20 degrees in at least half of
    those conformers; H-bonds used, H-bonds with H...O more than 0.5 A over 2.4 A in at least half of them."""
    if hb is None and tors is None:
        return {}
    Xl = X[np.argsort(E)[:n_low]]
    d = dict(tor_n=0, tor_v5=0, tor_v20=0, hb_n=0, hb_v05=0)
    for t in tors or []:
        dev = torsion_dev(names, Xl, t)[:, 0]
        d["tor_n"] += sum(1 for k in ("phi", "psi") if k in t)
        d["tor_v5"] += int(np.mean(dev > 5) >= 0.5)
        d["tor_v20"] += int(np.mean(dev > 20) >= 0.5)
    for p in (hb or {}).get("accepted", []):
        h = hbond_dist(names, Xl, p)
        if h is None:
            continue
        d["hb_n"] += 1
        d["hb_v05"] += int(np.mean(h > 2.9) >= 0.5)
    return d
