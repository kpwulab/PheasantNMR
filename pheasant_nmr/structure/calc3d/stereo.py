"""Stereospecific swapping of prochiral pairs during the 3D structure calculation (off by default; ``options.stereo_swap`` = True for research only, not validated).

The assignment does not tell which of the two shifts of a CH2 / Gly CA (shifts differing by > 0.02 ppm), Val HG1* / HG2* or Leu HD1* / HD2* belongs to which proton or methyl;
it is decided here from the NOEs and the structure. Each pair is in one state: ``named`` (as assigned), ``swapped`` or ``union`` (both members together, no stereospecific assumption).
autoNOE runs with ``stereo_free``, so Val / Leu methyl partners are chosen with the distance of both methyls together. A CH2 on the partner side becomes the one proton whose shift
matches the peak (<= 0.03 ppm and >= 0.02 ppm closer than the other), else stays the group.
In the first two rounds every pair is ``union``. After each later round's ensemble, per pair and conformer, the sum over its restraints of (distance as named - distance swapped) is taken;
``swapped`` is chosen when it is preferred in >= 90 % of the conformers with a mean >= 0.5 A, ``named`` likewise, else ``union``. After Screen the decision from the ensemble with all
NOEs is fixed in the restraints. The result (``FINAL/stereo_decisions.json`` and ``.csv``) is a proposal; the assignment is changed only on request (``apply_to_result``).
"""
from __future__ import annotations

import collections
import copy
import csv
import json
import os
from typing import Dict, List, Optional

import numpy as np

from . import noe as N

TOL_MATCH, TOL_GAP, RES_MIN = 0.03, 0.02, 0.02
FRAC, MEAN_A = 0.9, 0.5
METHYLS = {"VAL": ("HG1", "HG2", "CG1", "CG2"), "LEU": ("HD1", "HD2", "CD1", "CD2")}
CHECK_ROUNDS = ("T2", "T3", "T4", "T5")


class Stereo:
    def __init__(self, M, assigned: dict, seq: str, first: int, log=None, apply_in_rounds: bool = True):
        from ...autoassign import writeback as WB
        self.M, self.log = M, (log or (lambda *a: None))
        A = WB.Assigned(assigned, seq, first, 0.3)
        self.pairs: Dict[tuple, dict] = {}
        for res, lst in A.protons.items():
            byc = collections.defaultdict(dict)
            for nm, c, tag, h, p in lst:
                byc[c][nm] = h
            for c, d in byc.items():
                ks = sorted(d)
                if len(ks) == 2 and ks[0][:-1] == ks[1][:-1] and ks[0][-1] in "23" and ks[1][-1] in "23" and abs(d[ks[0]] - d[ks[1]]) > RES_MIN:
                    i0, i1 = M.names.get((res, ks[0])), M.names.get((res, ks[1]))
                    if i0 is not None and i1 is not None:
                        self.pairs[(res, c)] = dict(kind="CH2", members=[[i0], [i1]], names=ks, carbons=[c, c], shifts=[d[ks[0]], d[ks[1]]])
        for res, aa in M.resname.items():
            m = METHYLS.get(aa)
            if not m:
                continue
            g1 = sorted(i for (r_, n_), i in M.names.items() if r_ == res and n_[:-1] == m[0] and n_[-1] in "123")
            g2 = sorted(i for (r_, n_), i in M.names.items() if r_ == res and n_[:-1] == m[1] and n_[-1] in "123")
            if len(g1) == 3 and len(g2) == 3:
                self.pairs[(res, m[2][:2])] = dict(kind="methyl", members=[g1, g2], names=[m[0] + "*", m[1] + "*"], carbons=[m[2], m[3]], shifts=[None, None])
        self.state = {k: "union" for k in self.pairs}
        self.apply_in_rounds = apply_in_rounds                              # False (research): every pair stays both members until Screen, checked but not applied
        self.fixed = False
        self.history: Dict[tuple, List[str]] = collections.defaultdict(list)
        self.peaks: Dict[str, dict] = {}
        self.rows: List[dict] = []
        self.log("stereo: %d pairs (%d CH2 / Gly HA with two shifts, %d Val / Leu methyl pairs); T1-T2 both members, checked after T2-T5, fixed after Screen" % (
            len(self.pairs), sum(1 for v in self.pairs.values() if v["kind"] == "CH2"), sum(1 for v in self.pairs.values() if v["kind"] == "methyl")))

    # ---- state that survives a resume (checkpoint before Screen)
    def dump(self) -> dict:
        return dict(state={"%s|%s" % k: v for k, v in self.state.items()}, history={"%s|%s" % k: v for k, v in self.history.items()})

    def load(self, d: Optional[dict]):
        if not d:
            return
        for k, v in (d.get("state") or {}).items():
            r, c = k.split("|")
            if (int(r), c) in self.state:
                self.state[(int(r), c)] = v
        for k, v in (d.get("history") or {}).items():
            r, c = k.split("|")
            self.history[(int(r), c)] = list(v)

    def set_peaks(self, peaks: List[dict]):
        self.peaks = {"%s:%s" % (p["job"], p["id"]): p for p in peaks}

    # ---- restraints
    def specs(self, r) -> List[tuple]:
        """[(side, key, which)]: the pair members the sides of restraint r hold"""
        out = []
        p = self.peaks.get(r.id)
        for side in ("a", "b"):
            g = set(getattr(r, side))
            for key, pr in self.pairs.items():
                m0, m1 = set(pr["members"][0]), set(pr["members"][1])
                if pr["kind"] == "methyl":
                    if g == m0:
                        out.append((side, key, 0))
                    elif g == m1:
                        out.append((side, key, 1))
                elif g == (m0 | m1) and side == "b" and p is not None and p.get("delta") is not None:
                    d0, d1 = abs(p["delta"] - pr["shifts"][0]), abs(p["delta"] - pr["shifts"][1])
                    if d0 <= TOL_MATCH and d1 - d0 >= TOL_GAP:
                        out.append((side, key, 0))
                    elif d1 <= TOL_MATCH and d0 - d1 >= TOL_GAP:
                        out.append((side, key, 1))
        return out

    def mapped(self, r, sp, how):
        q = copy.copy(r)
        for side, key, w in sp:
            m = self.pairs[key]["members"]
            st = how[key]
            setattr(q, side, list(m[0]) + list(m[1]) if st == "union" else list(m[w] if st == "named" else m[1 - w]))
        return q

    def apply(self, restraints) -> list:
        """the restraints as the current state says (copies; the originals are kept until the decision is fixed)"""
        if self.fixed:
            return list(restraints)
        how = self.state if getattr(self, "apply_in_rounds", True) else {k: "union" for k in self.pairs}
        out = []
        for r in restraints:
            sp = self.specs(r)
            out.append(self.mapped(r, sp, how) if sp else r)
        return out

    # ---- decisions
    def decide(self, restraints, X: np.ndarray, stage: str, Xtemplate: Optional[np.ndarray] = None) -> List[dict]:
        per = collections.defaultdict(list)
        for r in restraints:
            sp = self.specs(r)
            for x in sp:
                per[x[1]].append((r, sp))
        named = {k: "named" for k in self.pairs}
        changes, rows = collections.Counter(), []
        for key, pr in self.pairs.items():
            lst = per.get(key, [])
            frac = mean = 0.0
            tsc = None
            if len(lst) < 2:
                new = "union"
            else:
                swp = dict(named)
                swp[key] = "swapped"
                sc = np.zeros(len(X))
                tsc = 0.0
                for r, sp in lst:
                    rn, rs = self.mapped(r, sp, named), self.mapped(r, sp, swp)
                    for m in range(len(X)):
                        sc[m] += N.effective_distance(X[m:m + 1], rn.a, rn.b) - N.effective_distance(X[m:m + 1], rs.a, rs.b)
                    if Xtemplate is not None:
                        tsc += N.effective_distance(Xtemplate, rn.a, rn.b) - N.effective_distance(Xtemplate, rs.a, rs.b)
                fs, fn = float(np.mean(sc > 0)), float(np.mean(sc < 0))
                mean = float(np.mean(sc))
                if fs >= FRAC and mean >= MEAN_A:
                    new, frac = "swapped", fs
                elif fn >= FRAC and -mean >= MEAN_A:
                    new, frac = "named", fn
                else:
                    new, frac = "union", max(fs, fn)
            if new != self.state[key]:
                changes["%s -> %s" % (self.state[key], new)] += 1
            self.state[key] = new
            self.history[key].append(new)
            row = dict(residue=key[0], aa=self.M.resname.get(key[0], ""), kind=pr["kind"], carbon=key[1], names="/".join(pr["names"]),
                       shifts="/".join("%.3f" % s for s in pr["shifts"] if s is not None), restraints=len(lst), decision=new, support=round(frac, 2), named_minus_swapped=round(mean, 2))
            if tsc is not None and Xtemplate is not None:
                row["template_prefers"] = "swapped" if tsc > 0 else "named"
            rows.append(row)
        n = collections.Counter(self.state.values())
        self.log("stereo %s %s: named %d, swapped %d, both members %d; changes %s" % ("FIXED after" if stage == "A" else "check after", stage, n.get("named", 0), n.get("swapped", 0), n.get("union", 0), dict(changes) or "none"))
        self.rows = rows
        return rows

    def fix(self, restraints, X: np.ndarray, out_dir: str, Xtemplate: Optional[np.ndarray] = None):
        """the decision of Screen (A), fixed: the restraint objects are changed in place; writes stereo_decisions.json / .csv in ``out_dir``"""
        rows = self.decide(restraints, X, "A", Xtemplate)
        for r in restraints:
            sp = self.specs(r)
            if sp:
                q = self.mapped(r, sp, self.state)
                r.a, r.b = q.a, q.b
        self.fixed = True
        for row in rows:
            row["history"] = " ".join(self.history[(row["residue"], row["carbon"])])
        os.makedirs(out_dir, exist_ok=True)
        json.dump(dict(rows=rows, rule="T1-T2 both members; checked after %s; fixed after Screen (>= %d %% of the conformers and >= %.1f A)" % ("/".join(CHECK_ROUNDS), int(FRAC * 100), MEAN_A),
                       applied=False), open(os.path.join(out_dir, "stereo_decisions.json"), "w"), indent=1)
        cols = []
        for r_ in rows:
            cols += [k for k in r_ if k not in cols]
        with open(os.path.join(out_dir, "stereo_decisions.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, cols, restval="")
            w.writeheader()
            w.writerows(rows)
        return rows


# ---- the user's confirmation: the side-chain assignment and the peak labels
def apply_to_result(result: dict, rows: List[dict]) -> dict:
    """Swaps, in a SpinWeave result (``result["sidechain"]["rows"]``), the pairs decided ``swapped``: a CH2 / Gly HA: the H values of the two protons; a Val / Leu methyl: the C and H
    values of the two methyl rows. Every decided pair (named or swapped) is marked stereospecific (``stereo`` = 1, the NMR-STAR ambiguity code), the others keep 2. Returns the counts."""
    sc = (result.get("sidechain") or {}).get("rows", [])
    by = collections.defaultdict(list)
    for x in sc:
        by[(int(x["residue"]), x["carbon"])].append(x)
    n = collections.Counter()
    for row in rows:
        res, dec = int(row["residue"]), row["decision"]
        if row["kind"] == "CH2":
            lst = by.get((res, row["carbon"]), [])
            if len(lst) != 2:
                n["missing"] += 1
                continue
            if dec == "swapped":
                lst[0]["H"], lst[1]["H"] = lst[1]["H"], lst[0]["H"]
                n["swapped"] += 1
            for x in lst:
                x["stereo"] = 1 if dec in ("named", "swapped") else 2
        else:
            c1, c2 = METHYLS[row["aa"]][2:] if row["aa"] in METHYLS else (None, None)
            l1, l2 = by.get((res, c1), []), by.get((res, c2), [])
            if len(l1) != 1 or len(l2) != 1:
                n["missing"] += 1
                continue
            if dec == "swapped":
                for k in ("C", "H"):
                    l1[0][k], l2[0][k] = l2[0][k], l1[0][k]
                n["swapped"] += 1
            for x in (l1[0], l2[0]):
                x["stereo"] = 1 if dec in ("named", "swapped") else 2
        n["stereospecific" if dec in ("named", "swapped") else "ambiguous"] += 1
    return dict(n)
