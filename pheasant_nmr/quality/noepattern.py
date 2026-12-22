"""The sequential and medium-range NOE pattern of a run (the classic NOE connectivity plot) and the secondary structure it suggests, as a reference and a flag, not a primary tool.

Rows: dNN, daN, dbN (i, i+1); dNN, daN (i, i+2); daN, dab (i, i+3); daN (i, i+4) - N = the amide H, a = HA (HA2 / HA3 / QA), b = HB* / QB. The bar weight is the
intensity class of the calibration (strong / medium / weak / very weak), not a measured strength.

Per residue:
* helix (H): a chain of at least ``HELIX_MIN`` helical NOEs (daN (i, i+3), dab (i, i+3), daN (i, i+4)) whose starts are at most ``HELIX_GAP`` apart, covering at least
  ``HELIX_LEN`` residues. One i, i+3 NOE with a few i, i+2 (a beta turn) is no helix.
* turn (T): the residues spanned by at least ``TURN_MIN`` distinct medium-range NOEs (i, i+2 / i+3) outside a helix, with a helix or strand residue within ``TURN_FLANK`` residues on both
  sides; at the chain ends (no structure on one side) it is loop ('-').
* strand (E): no medium-range NOE spans it and it has a long-range backbone NOE (HN / HA to HN / HA, |i - j| >= 5) or a daN (i, i+1) stronger than its dNN (i, i+1).
Compared with the CNNShift secondary structure (from the shifts) and with the phi / psi of the models: a residue where they disagree (helix against strand) is flagged;
``matched``: the helix / strand residues on which the NOE pattern, CNNShift and the models all agree.
"""
from typing import Dict, List, Optional

import numpy as np

ROWS = [("dNN", 1), ("daN", 1), ("dbN", 1), ("dNN", 2), ("daN", 2), ("daN", 3), ("dab", 3), ("daN", 4)]
CLASS_W = {"strong": 3, "medium": 2, "weak": 1, "very weak": 0.5}
HELIX_MIN = 3                   # helical NOEs (i, i+3 / i, i+4) in a chain
HELIX_GAP = 2                   # residues between the starts of two of them
HELIX_LEN = 6                   # residues a helix covers at least
TURN_MIN = 2                    # distinct medium-range NOE pairs over a turn residue (one i, i+2 inside a strand is no turn)
TURN_FLANK = 3                  # a turn needs helix / strand residues this close on both sides
HELICAL = ("daN(i,i+3)", "dab(i,i+3)", "daN(i,i+4)")


def _grp(site: str) -> Optional[str]:
    s = (site or "").upper()
    if s == "H":
        return "N"
    if s in ("HA", "HA2", "HA3", "QA"):
        return "a"
    if s.startswith("HB") or s in ("QB", "MB"):
        return "b"
    return None


def _kind(n: dict):
    """(row name, i, j) of an NOE with i < j, or None"""
    i, j, gi, gj = n["i"], n["j"], _grp(n.get("si")), _grp(n.get("sj"))
    if i > j:
        i, j, gi, gj = j, i, gj, gi
    d = j - i
    if gi is None or gj is None or d == 0:
        return None
    if gi == "N" and gj == "N" and d in (1, 2):
        return "dNN", i, j
    if gi == "a" and gj == "N" and d in (1, 2, 3, 4):
        return "daN", i, j
    if gi == "b" and gj == "N" and d == 1:
        return "dbN", i, j
    if gi == "a" and gj == "b" and d == 3:
        return "dab", i, j
    return None


def ss_from_phipsi(phi: Dict[int, float], psi: Dict[int, float]) -> Dict[int, str]:
    """H / E / - per residue from the (median) phi / psi of the models; a helix needs 3 in a row, a strand 2"""
    raw = {}
    for r in phi:
        f, s = phi.get(r), psi.get(r)
        if f is None or s is None:
            continue
        raw[r] = "H" if (-100 < f < -30 and -80 < s < -10) else "E" if (-180 <= f < -45 and (s > 90 or s < -150)) else "-"
    out = dict(raw)
    for k, need in (("H", 3), ("E", 2)):
        rs = sorted(raw)
        run = []
        for r in rs + [None]:
            if r is not None and raw[r] == k and (not run or r == run[-1] + 1):
                run.append(r)
                continue
            if 0 < len(run) < need:
                for x in run:
                    out[x] = "-"
            run = [r] if (r is not None and raw[r] == k) else []
    return out


def analyze(noes: List[dict], residues: List[int], cnn_ss: Optional[Dict[int, str]] = None, model_ss: Optional[Dict[int, str]] = None) -> dict:
    """``noes``: the NOE rows of restraints.analyze (i, j, si, sj, klass, used); returns dict(rows, call, cnn, model, flags, note)"""
    used = [n for n in noes if n.get("used", True)]
    rows = {"%s(i,i+%d)" % (k, d): [] for k, d in ROWS}
    medium_span = {r: 0 for r in residues}
    seq_w = {}
    lr = set()
    for n in used:
        g = _kind(n)
        w = CLASS_W.get(n.get("klass") or "", 1)
        if g:
            k, i, j = g
            key = "%s(i,i+%d)" % (k, j - i)
            if key in rows:
                rows[key].append([i, j, w, n.get("klass") or ""])
            if j - i >= 2:
                for r in range(i, j + 1):
                    if r in medium_span:
                        medium_span[r] += 1
            if j - i == 1 and k in ("dNN", "daN"):
                seq_w.setdefault((k, i), 0)
                seq_w[(k, i)] = max(seq_w[(k, i)], w)
        gi, gj = _grp(n.get("si")), _grp(n.get("sj"))
        if abs(n["i"] - n["j"]) >= 5 and gi in ("N", "a") and gj in ("N", "a"):
            lr.update((n["i"], n["j"]))
    spans = {}
    for k, v in rows.items():
        if "i+1)" not in k:
            for it in v:
                for r in range(it[0], it[1] + 1):
                    spans.setdefault(r, set()).add((it[0], it[1]))
    hel = sorted({(it[0], it[1]) for k in HELICAL for it in rows[k]})
    helix = set()
    chain = []
    for a, b in hel + [(None, None)]:
        if a is not None and (not chain or a - chain[-1][0] <= HELIX_GAP):
            chain.append((a, b))
            continue
        if len(chain) >= HELIX_MIN:
            lo, hi = min(x[0] for x in chain), max(x[1] for x in chain)
            if hi - lo + 1 >= HELIX_LEN:
                helix.update(range(lo, hi + 1))
        chain = [(a, b)] if a is not None else []
    call = {}
    for r in residues:
        if r in helix:
            call[r] = "H"
        elif medium_span[r] == 0 and (r in lr or seq_w.get(("daN", r), 0) > seq_w.get(("dNN", r), 0) or seq_w.get(("daN", r - 1), 0) > seq_w.get(("dNN", r - 1), 0)):
            call[r] = "E"
        else:
            call[r] = "-"
    for r in residues:                                                   # a turn: medium-range NOEs outside a helix, with structure on both sides (not at the chain ends)
        if call[r] == "-" and len(spans.get(r, ())) >= TURN_MIN:
            left = any(call.get(x) in ("H", "E") for x in range(r - TURN_FLANK, r))
            right = any(call.get(x) in ("H", "E") for x in range(r + 1, r + TURN_FLANK + 1))
            if left and right:
                call[r] = "T"
    flags = []
    for r in residues:
        c, s, m = call.get(r, "-"), (cnn_ss or {}).get(r), (model_ss or {}).get(r)
        why = []
        for name, other in (("CNNShift", s), ("models", m)):
            if other in ("H", "E") and c in ("H", "E") and other != c:
                why.append("NOE pattern %s, %s %s" % ("helix" if c == "H" else "strand", name, "helix" if other == "H" else "strand"))
        if why:
            flags.append(dict(res=r, why="; ".join(why)))
    matched = []
    for r in residues:
        c, o = call[r], [x for x in ((cnn_ss or {}).get(r), (model_ss or {}).get(r)) if x is not None] if (cnn_ss or model_ss) else []
        matched.append([r, c if c in ("H", "E") and o and all(x == c for x in o) else ""])
    return dict(rows=[dict(name=k, items=v) for k, v in rows.items()], call=[[r, call[r]] for r in residues], matched=matched,
                cnn=[[r, (cnn_ss or {}).get(r, "")] for r in residues] if cnn_ss else None, model=[[r, (model_ss or {}).get(r, "")] for r in residues] if model_ss else None,
                flags=flags, note="bar weight = the intensity class of the calibration, not a measured strength: a reference and a flag, not a primary tool")


def cnn_ss_of(project_dir: str) -> Optional[Dict[int, str]]:
    """H / E / L per residue number from the project's CNNShift result (L -> '-'), or None"""
    import json
    import os
    p = os.path.join(project_dir, "PheasantNMR", "structure", "cnnshift.json")
    try:
        res = json.load(open(p))["result"]["residues"]
    except Exception:
        return None
    return {int(r["resnum"]): ("H" if r.get("ss") == "H" else "E" if r.get("ss") == "E" else "-") for r in res if r.get("ss")}


def phipsi(X: np.ndarray, names, resnum) -> tuple:
    """median phi / psi per residue over the models (degrees)"""
    idx = {(int(resnum[i]), names[i]): i for i in range(len(names))}
    res = sorted(set(int(r) for r in resnum))

    def dih(q):
        p = X[:, [idx[k] for k in q]]
        b0, b1, b2 = p[:, 0] - p[:, 1], p[:, 2] - p[:, 1], p[:, 3] - p[:, 2]
        b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
        v = b0 - (b0 * b1n).sum(1, keepdims=True) * b1n
        w = b2 - (b2 * b1n).sum(1, keepdims=True) * b1n
        x = (v * w).sum(1)
        y = (np.cross(b1n, v) * w).sum(1)
        a = np.degrees(np.arctan2(y, x))
        return float(np.degrees(np.angle(np.exp(1j * np.radians(a)).mean())))
    phi, psi = {}, {}
    for r in res:
        q1 = [(r - 1, "C"), (r, "N"), (r, "CA"), (r, "C")]
        q2 = [(r, "N"), (r, "CA"), (r, "C"), (r + 1, "N")]
        if all(k in idx for k in q1):
            phi[r] = dih(q1)
        if all(k in idx for k in q2):
            psi[r] = dih(q2)
    return phi, psi
