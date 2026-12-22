"""CYANA-style cycle table (counts and percentages) of a run, from the per-stage summaries; numpy only."""
from __future__ import annotations

from typing import Dict, List


def rng(s: int) -> str:
    return "short" if s <= 1 else ("medium" if s < 5 else "long")


def cycle_counts(label: str, allpeaks: List[dict], rows: List[dict], removed: set) -> dict:
    """``allpeaks``: the peaks of the lists with the states of the stage (assigned = used, filtered = assigned but not yet used, diagonal ...); ``rows``: the restraint table of the stage; ``removed``: ids
    of restraints left out by the evidence filter (run B): their peaks count as unassigned, with the violation they have in the ensemble."""
    kind = lambda p: "n15" if p["kind"] == "NOESY" else "c13" if p["kind"] == "NOESY13C" else "d4"          # the 4D NOESY are their own class (they were counted as 13C)
    key = lambda a, b: tuple(sorted([a, b]))
    tb = {key((int(t["strip_res"]), t["strip_site"]), (int(t["partner_res"]), t["partner_site"])): t for t in rows}
    d = dict(label=label, selected=len(allpeaks), sel_n15=sum(kind(p) == "n15" for p in allpeaks), sel_c13=sum(kind(p) == "c13" for p in allpeaks), sel_4d=sum(kind(p) == "d4" for p in allpeaks))
    diag = [p for p in allpeaks if p["state"] == "diagonal"]
    used, unas = [], dict(noposs=[], deferred=[], lt05=[], b05_3=[], gt3=[])
    for p in allpeaks:
        if p["state"] == "diagonal":
            continue
        if p["state"] == "assigned" and p.get("candidates"):
            c = p["candidates"][0]
            t = tb.get(key((p["strip"][0], p["strip"][1]), (c["res"], c["site"])))
            if t is not None and t["id"] in removed:
                v = float(t["ens_viol"])
                unas["lt05" if v < 0.5 else "b05_3" if v <= 3.0 else "gt3"].append(p)
            else:
                used.append((p, t))
        elif p["state"] == "filtered":
            unas["deferred"].append(p)
        else:
            unas["noposs"].append(p)
    d.update(assigned=len(used), unassigned=sum(len(v) for v in unas.values()), u_noposs=len(unas["noposs"]), u_deferred=len(unas["deferred"]), u_lt05=len(unas["lt05"]), u_05_3=len(unas["b05_3"]), u_gt3=len(unas["gt3"]),
             u_n15=sum(kind(p) == "n15" for v in unas.values() for p in v), u_c13=sum(kind(p) == "c13" for v in unas.values() for p in v), u_4d=sum(kind(p) == "d4" for v in unas.values() for p in v), diag=len(diag), offdiag=len(used))
    d["unique"] = sum(1 for p, t in used if sum(1 for q in p["candidates"] if q["p"] >= 0.05) == 1)
    for k in ("short", "medium", "long"):
        d["x_" + k] = sum(1 for p, t in used if rng(abs(p["strip"][0] - p["candidates"][0]["res"])) == k)
    ev = [float(t["ens_viol"]) for p, t in used if t is not None]
    d.update(v_lt05=sum(0 < v < 0.5 for v in ev), v_05_3=sum(0.5 <= v <= 3.0 for v in ev), v_gt3=sum(v > 3.0 for v in ev))
    Ru = [t for t in rows if t.get("restrained", 1) in (1, "1") and t["id"] not in removed]
    d["limits"] = len(Ru)
    for k in ("short", "medium", "long"):
        d["l_" + k] = sum(1 for t in Ru if rng(int(t["sep"])) == k)
    d["avg_assign"] = float(sum(int(t["n_cand"]) for t in Ru) / len(Ru)) if Ru else 0.0
    return d


_L = [("  selected", "selected", "selected"), ("    in n15.peaks", "sel_n15", "selected"), ("    in c13.peaks", "sel_c13", "selected"), ("    in 4D peaks", "sel_4d", "selected"), ("  assigned", "assigned", "selected"), ("  unassigned", "unassigned", "selected"),
      ("    without assignment possibility", "u_noposs", "selected"), ("    deferred (assigned, tier / probability not used yet)", "u_deferred", "selected"),
      ("    with violation below 0.5 A (removed)", "u_lt05", "selected"), ("    with violation between 0.5 and 3.0 A (removed)", "u_05_3", "selected"), ("    with violation above 3.0 A (removed)", "u_gt3", "selected"),
      ("    in n15.peaks", "u_n15", "selected"), ("    in c13.peaks", "u_c13", "selected"), ("    in 4D peaks", "u_4d", "selected"), ("  with diagonal assignment", "diag", "selected"),
      ("  assigned and used with violation below 0.5 A (>0)", "v_lt05", "assigned"), ("  assigned and used with violation 0.5-3.0 A", "v_05_3", "assigned"), ("  assigned and used with violation above 3.0 A", "v_gt3", "assigned")]
_C = [("  with off-diagonal assignment", "offdiag", "selected"), ("  with unique assignment", "unique", "offdiag"), ("  with short-range assignment   |i-j|<=1", "x_short", "offdiag"),
      ("  with medium-range assignment 1<|i-j|<5", "x_medium", "offdiag"), ("  with long-range assignment   |i-j|>=5", "x_long", "offdiag")]
_U = [("  total", "limits", "limits"), ("  short-range, |i-j|<=1", "l_short", "limits"), ("  medium-range, 1<|i-j|<5", "l_medium", "limits"), ("  long-range, |i-j|>=5", "l_long", "limits")]
_G = [("  torsion angle windows (phi, psi) used", "tor_n", "tor_n"), ("    violated by more than 5 deg (half of the 20 lowest)", "tor_v5", "tor_n"), ("    violated by more than 20 deg", "tor_v20", "tor_n"),
      ("    left out after the checks of Screen", "tor_rel", "tor_n"), ("  backbone H-bonds used", "hb_n", "hb_n"), ("    H...O more than 0.5 A too long (half of the 20 lowest)", "hb_v05", "hb_n"),
      ("    left out after the checks of Screen", "hb_rel", "hb_n")]


def format_table(cols: List[dict], title: str = "") -> str:
    """The table (counts, then percentages) with one column per stage."""
    if not cols:
        return ""
    w = 54
    head = lambda: "Cycle".ljust(w) + ":" + "".join("%9s" % c["label"] for c in cols)
    row = lambda t, k: t.ljust(w) + ":" + "".join("%9d" % c.get(k, 0) for c in cols)
    prow = lambda t, k, den: t.ljust(w) + ":" + "".join("%8.1f%%" % (100.0 * c.get(k, 0) / max(c.get(den, 0), 1)) for c in cols)
    from .stages import STAGES
    legend = "steps: " + ", ".join("%s %s" % (k, n) for k, n, _ in STAGES)
    out = [title, legend, "", head(), "Peaks:"] if title else [legend, head(), "Peaks:"]
    out += [row(t, k) for t, k, _ in _L] + ["Cross peaks:"] + [row(t, k) for t, k, _ in _C] + ["Upper distance limits:"] + [row(t, k) for t, k, _ in _U]
    out.append("  Average assignments/constraint".ljust(w) + ":" + "".join("%9.2f" % c.get("avg_assign", 0) for c in cols))
    out += ["Torsion angle and H-bond restraints:"] + [row(t, k) for t, k, _ in _G]
    out.append("Average target function value (sum of squared NOE violations, A^2)".ljust(w) + ":" + "".join("%9.2f" % c.get("tf", 0) for c in cols))
    out += ["RMSD to the mean of the 20 lowest-energy conformers (core residues):", "  Average backbone RMSD to mean".ljust(w) + ":" + "".join("%9.2f" % c.get("rmsd_bb", 0) for c in cols),
            "  Average heavy atom RMSD to mean".ljust(w) + ":" + "".join("%9.2f" % c.get("rmsd_hv", 0) for c in cols), "", "--- percentages ---", head()]
    out += [prow(t, k, den) for t, k, den in _L] + ["Cross peaks:"] + [prow(t, k, den) for t, k, den in _C] + ["Upper distance limits:"] + [prow(t, k, den) for t, k, den in _U[1:]] + ["Torsion angle and H-bond restraints:"] + [prow(t, k, den) for t, k, den in _G if k not in ("tor_n", "hb_n")]
    return "\n".join(out) + "\n"
