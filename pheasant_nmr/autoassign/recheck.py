"""Recheck of residues whose backbone CA / CB look wrong after SpinWeave (for example a CB taken as the CA).

CNNShift does not guide the assignment: the assignment runs first; afterwards a residue is looked at alone when CNNShift marks it atypical for its residue type
(level >= ``LEVEL``) or its CA / CB lie far outside the range of the type (``TYPE_Z`` x refdata.SIGMA from the random-coil value). The rules:

* CA found, no CB: CNNShift decides among the candidates (the chosen CA and CA candidates of equal support in the strips, ``rows[i]["alts"]``).
* CA and CB found: the side-chain spectra are asked first (when side chains were assigned): the C(CO)NH, HCCH-TOCSY and CCH-TOCSY evidence of the side-chain rows at
  the same carbon (``SIDE_EVIDENCE``). If they agree with the backbone values, these are kept. If they agree with each other (>= ``SIDE_STRONG`` spectra) on another
  value and the HNCACB / CBCA(CO)NH value has none, CNNShift makes the final call between the two. If no candidate passes, a CB that no side-chain spectrum has is
  dropped when the CA passes alone; if nothing supports either value, CA / CB are dropped (the old values stay in ``rows[i]["recheck"]``).
* The final call is CNNShift's residue-type check with the candidate in place of the residue's shifts (secondary structure from the neighbours only); a candidate passes
  below ``LEVEL``. Without the CNNShift bundle, the neighbours' dCA - dCB (residues -6 .. +6, within ``Z_FIT`` robust SD) is used.
* Exactly one distinct candidate passes: it is taken (or kept). None or several: "unresolved", nothing changes, check by hand.
"""
from itertools import product
from typing import Callable, Dict, List, Optional

import numpy as np

from .refdata import RC, SIGMA

WINDOW = 6                      # residues on each side (the fallback test)
Z_FIT = 2.5                     # within this many SD of the neighbours = fits
SD_MIN = 1.0                    # ppm: the floor of the neighbours' SD (a very regular helix would otherwise reject everything)
MIN_NEIGHBOURS = 4
LEVEL = 2                       # CNNShift assign level from which a residue is rechecked / at which a candidate fails (2 strongly, 3 very strongly atypical)
TYPE_Z = 3.0                    # CA / CB this many SIGMA from the random-coil value of the type: rechecked too
SIDE_EVIDENCE = ("cconh", "hcch", "cch")
SIDE_STRONG = 2                 # side-chain spectra that agree on a value: "highly consistent"
TOL = 0.3                       # ppm: the same carbon


def _sec(aa: str, ca: Optional[float], cb: Optional[float], use_cb: bool) -> Optional[float]:
    rc = RC.get(aa)
    if rc is None or ca is None:
        return None
    if not use_cb:
        return ca - rc[0]
    if cb is None or rc[1] is None:
        return None
    return (ca - rc[0]) - (cb - rc[1])


def _local(rows: List[dict], i: int, use_cb: bool):
    vals = [_sec(rows[j]["aa"], rows[j].get("CA"), rows[j].get("CB"), use_cb) for j in range(max(0, i - WINDOW), min(len(rows), i + WINDOW + 1)) if j != i]
    vals = np.array([v for v in vals if v is not None])
    if len(vals) < MIN_NEIGHBOURS:
        return None
    m = float(np.median(vals))
    return m, max(SD_MIN, 1.4826 * float(np.median(np.abs(vals - m)))), len(vals)


def _window_judge(rows: List[dict], i: int, ca, cb):
    use_cb = cb is not None and RC.get(rows[i]["aa"], (0, None))[1] is not None
    loc = _local(rows, i, use_cb)
    if loc is None:
        return None
    m, sd, n = loc
    z = abs(_sec(rows[i]["aa"], ca, cb, use_cb) - m) / sd
    return dict(passes=z <= Z_FIT, z=round(z, 2), how="neighbours' %s (median %.2f, SD %.2f, n %d)" % ("dCA - dCB" if use_cb else "dCA", m, sd, n))


def cnn_judge(rows: List[dict], side_rows: Optional[List[dict]] = None) -> Optional[Callable]:
    """CNNShift's residue-type check for one residue with candidate CA / CB: judge(i, ca, cb) -> dict(passes, level, score); None without the bundle"""
    try:
        from ..structure.cnnshift import bundle as B, checks as K, net as N
        b = B.load_bundle()
        if not b.has_assign:
            return None
    except Exception:
        return None
    mu, sd, thr = b.assign_tables()
    aa = np.array([N.AA20.index(r["aa"]) if r["aa"] in N.AA20 else 20 for r in rows])
    X = np.full((len(rows), 6), np.nan)
    ha = {}
    for x in side_rows or []:
        if x.get("carbon") == "CA" and x.get("H") is not None and not x.get("dup"):
            ha.setdefault(x["residue"], x["H"])
    for i, r in enumerate(rows):
        for k, key in enumerate(("H", None, "N", "CO", "CA", "CB")):
            v = ha.get(r["residue"]) if key is None else r.get(key)
            if v is not None:
                X[i, k] = v
    pos, feat = N.positions(len(aa)), N.features(aa, X, b.med, b.scale)

    def judge(i, ca, cb):
        if aa[i] >= 20:
            return None
        x = X[i].copy()
        x[4], x[5] = (np.nan if ca is None else ca), (np.nan if cb is None else cb)
        if np.isfinite(x).sum() < 3:
            return None
        score = K.aa_post(mu, sd, int(aa[i]), x, N.hidden_ss(b, aa, pos, feat, i))[0]
        level = int(score >= thr[2]) + int(score >= thr[1]) + int(score >= thr[0])
        return dict(passes=level < LEVEL, level=level, score=round(score, 2), how="CNNShift residue-type check")
    return judge


def _side(side_rows: Optional[List[dict]]) -> Dict[tuple, list]:
    """(residue, carbon) -> [(value, number of side-chain spectra behind it)] for CA / CB"""
    out: Dict[tuple, list] = {}
    for x in side_rows or []:
        if x.get("carbon") in ("CA", "CB") and x.get("C") is not None:
            n = len(set(x.get("evidence") or []) & set(SIDE_EVIDENCE))
            out.setdefault((x["residue"], x["carbon"]), []).append((float(x["C"]), n))
    return out


def _support(side: Dict[tuple, list], res: int, atom: str, v) -> int:
    if v is None:
        return 0
    return max([n for c, n in side.get((res, atom), []) if abs(c - v) <= TOL] or [0])


def _odd_type(r: dict) -> bool:
    rc = RC.get(r["aa"])
    if rc is None:
        return False
    return any(r.get(k) is not None and rc[j] is not None and abs(r[k] - rc[j]) > TYPE_Z * SIGMA[k] for j, k in ((0, "CA"), (1, "CB")))


def recheck(rows: List[dict], flagged: Dict[int, str], side_rows: Optional[List[dict]] = None, judge: Optional[Callable] = None) -> List[dict]:
    """``rows``: SpinWeave rows (sequence order; changed in place); ``flagged``: residue number -> CNNShift label; ``side_rows``: the side-chain rows (None = side chains not
    assigned); ``judge``: the final call (cnn_judge; None = the neighbours' test). Returns one record per rechecked residue: residue, aa, label, case, status
    (changed | kept | CB dropped | dropped | unresolved | no alternatives | no test), the candidates with their verdicts, old and new values."""
    out = []
    side = _side(side_rows)
    todo = dict(flagged)
    for r in rows:                                                    # far outside the range of the residue type: rechecked even when CNNShift did not score it
        if r["residue"] not in todo and _odd_type(r):
            todo[r["residue"]] = "outside the range of the residue type"
    at = {r["residue"]: i for i, r in enumerate(rows)}
    for res, label in sorted(todo.items()):
        i = at.get(res)
        if i is None or rows[i].get("CA") is None:
            continue
        r = rows[i]
        ca0, cb0 = r.get("CA"), r.get("CB")
        rec = dict(residue=res, aa=r["aa"], label=label, old=dict(CA=ca0, CB=cb0))
        ca_opts = [ca0] + [x for x in (r.get("alts") or {}).get("CA", []) if abs(x - ca0) > TOL]
        cb_opts = [cb0] + [x for x in (r.get("alts") or {}).get("CB", []) if cb0 is None or abs(x - cb0) > TOL]
        sup_cur = dict(CA=_support(side, res, "CA", ca0), CB=_support(side, res, "CB", cb0))
        case = "CA, no CB" if cb0 is None else "CA and CB"
        rec.update(case=case, side_support=sup_cur if side_rows is not None else None)
        if case == "CA and CB" and side_rows is not None:
            if sup_cur["CA"] >= 1 and sup_cur["CB"] >= 1:
                rec.update(status="kept", note="the side-chain spectra agree with the CA and CB (%d / %d spectra)" % (sup_cur["CA"], sup_cur["CB"]))
                r.setdefault("recheck", {}).update(status="kept", label=label)
                out.append(rec)
                continue
            for atom, opts in (("CA", ca_opts), ("CB", cb_opts)):            # the side-chain spectra agreeing on another value become a candidate
                for c, n in side.get((res, atom), []):
                    if n >= SIDE_STRONG and all(o is None or abs(c - o) > TOL for o in opts):
                        opts.append(c)
        opts = [(a, b) for a, b in product(ca_opts, cb_opts) if a is not None]
        if len(opts) < 2 and case == "CA, no CB":
            rec.update(status="no alternatives", note="one CA candidate only: nothing to choose from")
            out.append(rec)
            continue
        tested = []
        for a, b in opts:
            v = (judge(i, a, b) if judge else None) or _window_judge(rows, i, a, b)
            if v is not None:
                tested.append(dict(CA=a, CB=b, side=_support(side, res, "CA", a) + _support(side, res, "CB", b), **v))
        rec["options"] = tested
        if not tested:
            rec.update(status="no test", note="neither CNNShift nor the neighbours can judge this residue")
            out.append(rec)
            continue
        ok = [t for t in tested if t["passes"]]
        distinct = []
        for t in sorted(ok, key=lambda t: -t["side"]):
            if all(abs(t["CA"] - u["CA"]) > TOL or abs((t["CB"] or 0) - (u["CB"] or 0)) > TOL for u in distinct):
                distinct.append(t)
        if len(distinct) > 1 and side_rows is not None and distinct[0]["side"] > distinct[1]["side"]:
            distinct = distinct[:1]                                         # the side-chain spectra separate the candidates that pass
        alone = None
        if not distinct and case == "CA and CB" and side_rows is not None and sup_cur["CB"] == 0:
            alone = (judge(i, ca0, None) if judge else None) or _window_judge(rows, i, ca0, None)
            rec["ca_alone"] = alone
        if alone and alone["passes"]:                                       # the CB alone is the trouble: no side-chain spectrum has it, and the CA passes without it
            r["CB"] = None
            (r.get("stats") or {}).pop("CB", None)
            r.setdefault("recheck", {})["from"] = rec["old"]
            rec.update(status="CB dropped", new=dict(CA=ca0, CB=None), note="no side-chain spectrum supports the CB and no CB candidate passes, the CA alone does: the CB is dropped")
        elif not distinct and case == "CA and CB" and side_rows is not None and sup_cur["CA"] == 0 and sup_cur["CB"] == 0 and not any(t["side"] for t in tested):
            r["CA"] = r["CB"] = None
            for k in ("CA", "CB"):
                (r.get("stats") or {}).pop(k, None)
            r.setdefault("recheck", {})["from"] = rec["old"]
            rec.update(status="dropped", note="no side-chain spectrum supports the CA / CB and no candidate passes: very inconsistent, the CA / CB are dropped")
        elif len(distinct) != 1:
            rec.update(status="unresolved", note=("no candidate passes" if not distinct else "%d candidates pass" % len(distinct)) + ": no solution, check by hand")
        else:
            t = distinct[0]
            if t["CA"] == ca0 and t["CB"] == cb0:
                rec.update(status="kept", note="the chosen values are the only ones that pass")
            else:
                for k in ("CA", "CB"):
                    if t[k] != r.get(k):
                        (r.get("stats") or {}).pop(k, None)               # the mean / SD / n were of the old value
                r["CA"], r["CB"] = t["CA"], t["CB"]
                r.setdefault("recheck", {})["from"] = rec["old"]
                rec.update(status="changed", new=dict(CA=t["CA"], CB=t["CB"]), note="the only candidate that passes (%s)" % t["how"])
        r.setdefault("recheck", {}).update(status=rec["status"], label=label)
        out.append(rec)
    return out


def flagged_from_cnnshift(result: dict, level: int = LEVEL) -> Dict[int, str]:
    """residue number -> label of the residues whose CNNShift assignment check is at ``level`` or above"""
    return {int(r["resnum"]): (r.get("assign") or {}).get("label", "") for r in (result.get("residues") or [])
            if ((r.get("assign") or {}).get("level") or 0) >= level}
