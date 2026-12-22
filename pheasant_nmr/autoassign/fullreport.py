"""The full SpinWeave report as plain text. Every number is written with what it counts, once, so that the file can be read (and quoted) without the page.

Sections: inputs; summary (the three lines of the page); backbone; side chains; aromatic rings; NOESY; calibration; warnings and folded peaks; every residue."""
from __future__ import annotations

from typing import List

from .backbone import caveat_regions, overall

CONFIDENT = 0.8                      # the page's "confident" (p >= 0.8), the same threshold as the success rate


def summary_lines(result: dict) -> List[str]:
    """the three lines of the page: backbone, side chains, NOESY"""
    rows = result["rows"]
    o = result.get("overall") or overall(rows)
    nu = result.get("numbers") or {}
    exp = max(o["expected"], 1)
    check = sum(c["n"] for c in (result.get("caveats") or caveat_regions(rows)))     # the residues of the stretches listed under "to check"
    L = ["Backbone     %d of %d residues assigned (%.0f %%); %d confident (p >= %.1f, %.0f %%); %d to check" % (
        o["assigned"], o["expected"], 100.0 * o["assigned"] / exp, o["p80"], CONFIDENT, 100.0 * o["p80"] / exp, check)]
    if nu.get("side_atoms"):
        a, got = max(nu["side_atoms"], 1), nu.get("side_assigned") or nu.get("side_found") or 0
        L.append("Side chains  %d of %d aliphatic CH atoms assigned (%.0f %%); %d confident (p >= %.1f, %.0f %%)" % (
            got, nu["side_atoms"], 100.0 * got / a, nu.get("side_confident") or 0, CONFIDENT, 100.0 * (nu.get("side_confident") or 0) / a))
    else:
        L.append("Side chains  not run (no 13C-HSQC / TOCSY list in this run)")
    nz = result.get("noesy") or {}
    ns = nz.get("summary")
    if ns:
        L.append("NOESY        %d of %d NOE peaks on assigned strips explained (%.0f %%); %d confident (p >= %.1f, %.0f %%)" % (
            ns["assigned"], ns["tested"], ns["assigned_pct"], ns["success"], CONFIDENT, ns["success_pct"]))
    else:
        L.append("NOESY        not run" + (" (%s)" % nz["error"] if nz.get("error") else " (no NOESY list or no structure)"))
    return L


def full_report(run: dict, version: str = "") -> str:
    I, R = run["inputs"], run["result"]
    rows = R["rows"]
    o = R.get("overall") or overall(rows)
    nu = R.get("numbers") or {}
    L = ["Pheasant NMR SpinWeave report" + (" (Pheasant %s)" % version if version else ""), "run saved: %s, %s s" % (run.get("saved", "?"), R.get("seconds", "?")), ""]
    L += ["INPUTS", "  sequence: %d residues, first number %d" % (len(I["sequence"]), I.get("first", 1)), "  expected shifts: %s" % I.get("predictor", ""),
          "  peak lists: " + ", ".join("%s (job %s%s)" % (l["kind"], l["job"], ", %d peaks" % l["n_peaks"] if l.get("n_peaks") is not None else "") for l in I.get("lists", [])),
          "  HSQC roots: %d" % R.get("n_roots", 0),
          "  options: " + ", ".join("%s=%s" % (k, v) for k, v in sorted((I.get("options") or {}).items())), ""]
    L += ["SUMMARY"] + ["  " + x for x in summary_lines(R)]
    L += ["  assigned = probability >= 0.1; confident = probability >= %.1f; to check = the residues of the stretches listed under BACKBONE (not assigned, or low confidence); prolines (no HN) are not counted" % (
        CONFIDENT,), ""]

    L += ["BACKBONE",
          "  residues %d, prolines %d, residues that can have an HN %d" % (o["residues"], o["prolines"], o["expected"]),
          "  certain (p >= 0.98) %d; confident (p >= 0.8) %d; probable (p >= 0.5) %d; 0.1 <= p < 0.5 %d; failed (root placed, p < 0.1) %d; not assigned %d" % (
              o["certain"], o["p80"], o["p50"], o["below50"], o["failed"], o["not_assigned"]),
          "  mean probability %s (all residues with an HN), %s (assigned ones)" % ("%.2f" % o["mean_p"] if o.get("mean_p") is not None else "-",
                                                                             "%.2f" % o["mean_p_assigned"] if o.get("mean_p_assigned") is not None else "-"),
          "  shifts found (of those that can exist): " + ", ".join("%s %d/%d" % (k, v["found"], v["expected"]) for k, v in o["atoms"].items()),
          "  success rate (all residues incl. Pro with a score >= 0.8, score basis: %s): %d of %d (%.0f %%)" % (nu.get("basis", "backbone"), nu.get("success", 0),
                                                                                                             nu.get("residues", 0), nu.get("success_pct") or 0)]
    cv = R.get("caveats") or caveat_regions(rows)
    L.append("  to check (stretches): " + ("none" if not cv else ""))
    for c in cv:
        L.append("    %s (%d): %s%s" % (("residue %d" % c["first"]) if c["first"] == c["last"] else "residues %d-%d" % (c["first"], c["last"]), c["n"], c["kind"],
                                       "" if c.get("min_p") is None else ", lowest p %.2f" % c["min_p"]))
    L.append("")

    side = R.get("sidechain")
    L.append("SIDE CHAINS")
    if side and nu.get("side_atoms"):
        L += ["  aliphatic CH atoms %d: assigned %d, probable (p >= 0.5) %d, confident (p >= 0.8) %d, certain (p >= 0.9) %d" % (
            nu["side_atoms"], nu.get("side_assigned") or nu.get("side_found") or 0, nu.get("side_probable") or 0, nu.get("side_confident") or 0, nu.get("side_certain") or 0),
              "  method: %s" % ((side.get("summary") or {}).get("method", "?"))]
        low = [r for r in side.get("rows") or [] if r.get("p") is not None and r["p"] < 0.5 and r.get("status") != "aromatic"]
        if low:
            L.append("  below p 0.5 (%d): " % len(low) + ", ".join("%s%d %s (%.2f)" % (str(r.get("resname", ""))[:3], r["residue"], r.get("carbon", ""), r["p"]) for r in low))
        for w in side.get("warnings") or []:
            L.append("  note: %s" % w)
    else:
        L.append("  not run")
    L.append("")
    aro = (side or {}).get("aromatic")
    cov = (side or {}).get("aromatic_coverage")
    if cov:
        L.append("AROMATIC RING RANGE (is it in the data?)")
        L += ["  " + x for x in cov["lines"]]
        L.append("")
    if aro:
        L.append("AROMATIC RINGS")
        for kind, rep in (aro.get("positions") or {}).items():
            a = rep.get("assigned") or {}
            L.append("  %s: %d peaks, CB offset %+.2f ppm, %d residues: %s" % (kind, rep.get("peaks", 0), rep.get("cb_offset", 0.0), len(a),
                                                                            ", ".join("%s H %.2f C %.1f (%s, p %.2f)" % (k, v["H"], v["C"], v["C_source"], v["p"])
                                                                                      for k, v in a.items()) or "-"))
        L.append("")

    nz = R.get("noesy") or {}
    L.append("NOESY (autoNOE)")
    ns = nz.get("summary")
    if ns:
        L += ["  peaks %d; diagonal %d; not on an assigned strip %d; tested %d" % (ns["peaks"], ns["diagonal"], ns["no_strip"], ns["tested"]),
              "  explained %d (%.0f %%), confident %d (%.0f %%), unexplained %d (%.0f %%); median distance %s A" % (
                  ns["assigned"], ns["assigned_pct"], ns["success"], ns["success_pct"], ns["unexplained"], ns["unexplained_pct"], ns.get("median_distance", "-"))]
        if ns.get("ranges"):
            L.append("  ranges: " + ", ".join("%s %d" % kv for kv in ns["ranges"].items()))
        for k, b in (ns.get("by_kind") or {}).items():
            L.append("  %s: peaks %d, tested %d, explained %d, confident %d" % (k, b.get("peaks", 0), b.get("tested", 0), b.get("assigned", 0), b.get("success", 0)))
    else:
        L.append("  not run" + (": %s" % nz["error"] if nz.get("error") else ""))
    L.append("")

    L.append("CALIBRATION")
    L += ["  " + x for x in str(R.get("calibration") or "-").splitlines()]
    if R.get("offsets"):
        L.append("  13C of the data against the expected shifts (scoring only): " + ", ".join("%s %+.2f ppm" % kv for kv in R["offsets"].items()))
    L.append("")
    warn = list(R.get("warnings") or [])
    fold = list((R.get("folded") or {}).get("candidates") or [])
    if warn or fold:
        L.append("WARNINGS AND QUESTIONS")
        L += ["  " + str(w) for w in warn]
        for c in fold:
            obs = c.get("obs", c.get("N_obs"))
            unf = c.get("unfolded", c.get("N_unfolded"))
            L.append("  folded? %s%s %s seen %s, unfolded %s ppm: %s" % (c.get("aa", ""), c.get("residue"), c.get("atom", "N"), "%.2f" % obs if obs is not None else "-",
                                                                      "%.2f" % unf if unf is not None else "-", c.get("state") or "not answered"))
        L.append("")

    L += ["EVERY RESIDUE", "  %-6s %-3s %8s %7s %7s %7s %7s %6s  %s" % ("res", "aa", "N", "H", "CA", "CB", "CO", "p", "class")]
    f = lambda v, d: ("%.*f" % (d, v)) if v is not None else "-"
    for r in rows:
        L.append("  %-6d %-3s %8s %7s %7s %7s %7s %6s  %s" % (r["residue"], r.get("aa", ""), f(r.get("N"), 2), f(r.get("H"), 3), f(r.get("CA"), 2), f(r.get("CB"), 2),
                                                               f(r.get("CO"), 2), f(r.get("p"), 2), r.get("cls", "")))
    return "\n".join(L) + "\n"
