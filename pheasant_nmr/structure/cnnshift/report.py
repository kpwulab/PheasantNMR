"""Text, TSV and JSON outputs of a chemical shift result (``checks.analyse``)."""
from __future__ import annotations

import json
import os

from .checks import LEVELS, SS_NAME, VERDICTS


def _f(x, nd=2):
    return "NA" if x is None else ("%." + str(nd) + "f") % x


def to_text(res):
    L = []
    say = L.append
    inp, summ = res["input"], res["summary"]
    say("chemical shift check | shifts: %s (%s, %d residues, %d values)%s" % (
        inp["shifts"]["source"], inp["shifts"]["format"], inp["shifts"]["n_residues"], inp["shifts"]["n_values"],
        "" if inp["structure"] is None else " | structure: chain %s, %d residues" % (inp["structure"]["chain"], inp["structure"]["n_residues"])))
    nb = res["numbering"]
    if nb["name_agreement"] is not None:
        say("numbering offset (shift residue number = sequence number - offset): %d (residue names agree for %.0f%% of the shift residues)" % (nb["offset"], 100 * nb["name_agreement"]))
    say("residues with at least one backbone shift: %d of %d (%d with 4 or more of H, HA, N, C, CA, CB)" % (summ["n_with_shifts"], summ["n_residues"], summ["n_with_4plus_atoms"]))
    for w in res["warnings"]:
        say("warning: " + w)
    say("")
    ref = res["referencing"]
    if ref is not None:
        say("referencing check (offset = observed minus expected for the residue types; the correction is minus the offset):")
        for g, nd in (("13C", 2), ("1H", 3), ("15N", 2)):
            e = ref[g]
            if e["offset"] is None:
                say("  %-4s not enough residues" % g)
                continue
            tag = "   CORRECTED (subtracted before everything below)" if e["applied"] else (
                ("   <- looks mis-referenced" if g == "13C" else "   <- unusual (the 1H and 15N estimates are not validated)") if e["alarm"] else "")
            say(("  %-4s %+." + str(nd) + "f ppm  [%+." + str(nd) + "f, %+." + str(nd) + "f]%s") % (g, e["offset"], e["low"], e["high"], tag))
        say("  (the interval treats residues as independent and is too narrow; offsets below about 0.5 ppm in 13C are within the noise of the method)")
        say("")
    n = max(1, summ["n_with_shifts"])
    say("secondary structure predicted from sequence + shifts (residues with shifts; Q3 about 0.84 on held-out crystal chains)")
    for k in ("helix", "strand", "loop"):
        say("  %-7s %5d  (%.1f%%)" % (k, summ["ss_counts"][k], 100 * summ["ss_counts"][k] / n))
    say("predicted helix segments (>= 4 residues): %s" % (", ".join(summ["segments"]["helix"]) or "none"))
    say("predicted strand segments (>= 4 residues): %s" % (", ".join(summ["segments"]["strand"]) or "none"))
    say("")
    a = summ.get("assignment")
    if a is not None:
        say("assignment check: are the shifts of each residue typical for its residue type?  (scored: %d residues with 3 or more backbone shifts)" % a["scored"])
        for lv in (LEVELS[3], LEVELS[2], LEVELS[1]):
            say("  %-24s %4d residues   (about %.1f false flags expected among %d scored)" % (lv, a["flagged"][lv], a["expected_false_flags"][lv], a["scored"]))
        flagged = sorted([r for r in res["residues"] if r["assign"]["level"]], key=lambda r: -r["assign"]["score"])
        if flagged:
            say("  flagged residues, most atypical first (score = -log posterior of the residue type given the shifts):")
            for r in flagged[:40]:
                x = r["assign"]
                say("    %s%d: score %.1f (%s); the shifts fit %s best (posterior %.2f)" % (r["resname"], r["resnum"], x["score"], x["label"], x["best_type"], x["best_posterior"]))
            if len(flagged) > 40:
                say("    ... %d more" % (len(flagged) - 40))
        else:
            say("  no residue is atypical for its residue type.")
        say("")
    s = summ.get("structure")
    if s is not None:
        say("structure check (%s)" % ("with pLDDT from the B-factor column" if s["plddt_used"] else "without pLDDT"))
        for v in VERDICTS + ["uninformative"]:
            say("  %-18s %5d" % (v, s["counts"][v]))
        segs, cur = [], []
        rows = res["residues"]
        for i in range(len(rows) + 1):
            if i < len(rows) and rows[i]["structure"]["verdict"] in ("conflict", "strong conflict"):
                cur.append(rows[i])
            else:
                if cur:
                    segs.append(cur)
                cur = []
        if segs:
            say("  segments with conflict or strong conflict:")
            for g in segs:
                say("    %s%d-%s%d (%d residue%s)" % (g[0]["resname"], g[0]["resnum"], g[-1]["resname"], g[-1]["resnum"], len(g), "" if len(g) == 1 else "s"))
        say("")
    say("scope and limits")
    for x in res["scope"]:
        say("  - " + x)
    return "\n".join(L) + "\n"


def to_tsv(res):
    has_a = any("assign" in r for r in res["residues"])
    has_s = any("structure" in r for r in res["residues"])
    head = ["resnum", "resname", "n_shifts", "p_loop", "p_helix", "p_strand", "ss_pred", "ss_confidence", "phi_cs_mode", "psi_cs_mode", "cs_confidence"]
    if has_a:
        head += ["assign_score", "assign_flag", "best_fit_type", "best_fit_posterior"]
    if has_s:
        head += ["phi_struct", "psi_struct", "plddt", "p_struct", "inconsistency_u", "struct_score", "verdict"]
    out = ["\t".join(head)]
    for r in res["residues"]:
        c = [str(r["resnum"]), r["resname"], str(r["n_shifts"]), _f(r["p_loop"], 3), _f(r["p_helix"], 3), _f(r["p_strand"], 3), r["ss"], _f(r["ss_conf"], 3),
             _f(r["phi_cs"], 0), _f(r["psi_cs"], 0), _f(r["cs_conf"], 3)]
        if has_a:
            a = r["assign"]
            c += [_f(a["score"]), a["label"], a["best_type"] or "NA", _f(a["best_posterior"])]
        if has_s:
            s = r["structure"]
            c += [_f(s["phi"], 1), _f(s["psi"], 1), _f(s["plddt"], 1), _f(s["p_struct"], 3), _f(s["inconsistency"]), _f(s["score"]), s["verdict"]]
        out.append("\t".join(c))
    return "\n".join(out) + "\n"


def write_files(prefix, res):
    """<prefix>.json (the result), <prefix>.tsv (one line per residue), <prefix>.txt (the summary)"""
    d = os.path.dirname(prefix)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(prefix + ".json", "w") as f:
        json.dump(res, f, indent=1)
    with open(prefix + ".tsv", "w") as f:
        f.write(to_tsv(res))
    with open(prefix + ".txt", "w") as f:
        f.write(to_text(res))
    return [prefix + ".json", prefix + ".tsv", prefix + ".txt"]
