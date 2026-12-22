"""Given restraints: the structure calculation
runs on a restraint list supplied with the setup (``setup["given"]``) instead of autoNOE's assignment. Distance restraints (NOE and hydrogen-bond lists; members joined
by OR become one r^-6 sum over the union of their atoms), phi / psi restraints. The template is used for the starting coordinates only (5a) or not at all (5b);
CNNShift windows and template H-bonds are not added, windows are not widened between rounds, and the Screen flags restraints without leaving any out.

    setup["given"] = dict(source=..., noe=[dict(id, pairs=[[res1, atom1, res2, atom2], ...], lo, up)], hbond=[same], torsion=[dict(res, kind "phi" | "psi", lo, hi)])

Atom names: IUPAC (HN = H), wildcards ``%``, ``*``, ``#`` and the pseudo-atoms Q* / M* / QQ* (QB = HB*, MG1 = HG1*, QQD = HD*). Residue numbers = positions in the
sequence of the setup (first residue = setup["first"])."""
from __future__ import annotations

import collections
from typing import Dict, List, Tuple


class Given:
    def __init__(self, run, given: dict):
        self.r = run
        M = run.M
        self.idx = collections.defaultdict(dict)                 # residue -> atom name -> index
        for a in M.atoms:
            self.idx[M.number[a.residue.index]][a.name] = a.index
        S = M.sites()
        self.site_of = {i: k for k, v in S.items() for i in v}
        self.S = S
        self.notes = collections.Counter()
        self.peaks, self.bounds = [], {}
        for kind, lst in (("NOE", given.get("noe") or []), ("HBOND", given.get("hbond") or [])):
            for g in lst:
                p = self._peak(kind, g)
                if p is not None:
                    self.peaks.append(p)
                    self.bounds["given:%s" % p["id"]] = [float(g.get("lo") or 1.8), float(g["up"]), "given"]
        self.tors = self._torsions(given.get("torsion") or [])
        self.source = given.get("source", "")
        for t in given.get("notes") or []:                                  # what the file reader (given_io.py) did: format, chain, numbering, left out
            run.log("restraint file: " + t)
        run.log("given restraints (%s): %d distance restraints used (%d NOE, %d H-bond), %d phi / psi windows; left out: %s" % (
            self.source, len(self.peaks), sum(p["kind"] != "HBOND" for p in self.peaks), sum(p["kind"] == "HBOND" for p in self.peaks), len(self.tors),
            dict(self.notes) or "none"))

    # ---- atoms
    def atoms(self, res: int, name: str) -> List[int]:
        d = self.idx.get(int(res)) or {}
        nm = name.strip().upper()
        nm = "H" if nm == "HN" else nm
        if nm in d:
            return [d[nm]]
        if nm[:2] == "QQ":
            pre = "H" + nm[2:]
        elif nm[0] in "QM" and len(nm) > 1:
            pre = "H" + nm[1:]
        elif nm[-1] in "%*#":
            pre = nm[:-1]
        else:
            return []
        return [i for a, i in d.items() if a.startswith(pre) and a[0] == "H"]

    def _site(self, i: int) -> Tuple[int, str]:
        k = self.site_of.get(i)
        if k is not None:
            return k
        a = self.r.M.atoms[i]                                        # a heavy atom (H-bond O / N): a site of its own
        k = (self.r.M.number[a.residue.index], a.name)
        self.S.setdefault(k, [i])
        return k

    def _peak(self, kind: str, g: dict):
        pairs = []
        for r1, a1, r2, a2 in g["pairs"]:
            i1, i2 = self.atoms(r1, a1), self.atoms(r2, a2)
            if not i1 or not i2:
                self.notes["atom not in the model"] += 1
                return None
            s1, s2 = sorted({self._site(i) for i in i1}), sorted({self._site(i) for i in i2})
            for x in s1:
                for y in s2:
                    if x != y and (x, y) not in pairs:
                        pairs.append((x, y))
        if not pairs:
            self.notes["within one proton group"] += 1
            return None
        (sa, sb), rest = pairs[0], pairs[1:]
        has_hn = any(x[1] == "H" or y[1] == "H" for x, y in pairs)
        p = dict(id=str(g["id"]), job="given", kind=("HBOND" if kind == "HBOND" else ("NOESY" if has_hn else "NOESY13C")), strip=(sa[0], sa[1]), state="assigned", p=1.0,
                 strip_src="assigned", height=None, overlap=[], delta=None,
                 candidates=[dict(res=y[0], site=y[1], label=y[1], p=1.0, src="assigned") for x, y in pairs],
                 alts=[dict(strip=list(x), res=y[0], site=y[1]) for x, y in rest])
        if kind == "HBOND":
            p["tier_fixed"] = 1
        return p

    def _torsions(self, lst: List[dict]) -> List[dict]:
        by: Dict[int, dict] = {}
        for t in lst:                                                        # t: dict(res, kind, ranges=[[lo, hi], ...]) (alternatives, OR) or dict(res, kind, lo, hi)
            k = t["kind"].lower()
            if k not in ("phi", "psi"):
                continue
            rng = [(float(a), float(b)) for a, b in (t.get("ranges") or [[t["lo"], t["hi"]]])][:4]
            lo, hi = rng[0]
            w = (hi - lo) % 360.0 or 360.0
            c = ((lo + w / 2.0 + 180.0) % 360.0) - 180.0
            d = by.setdefault(int(t["res"]), dict(res=int(t["res"]), W=w / 2.0))
            d[k] = c
            d["W" + k] = w / 2.0
            d[k + "_ranges"] = rng
        return [by[k] for k in sorted(by)]
