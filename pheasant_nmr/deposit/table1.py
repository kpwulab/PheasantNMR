"""The NMR "Table 1" of the final ensemble of a structure calculation (docs/DEPOSITION.md). Every number comes from the files of the run: the NOEs Clean / Water used
(``FINAL/noe_table.csv``), the final H-bonds and dihedral windows (``restraints/hbond.upl``, ``torsion.aco``), the ensemble (``downloads/water-select_ensemble.pdb``, else Clean)."""
from __future__ import annotations

import json
import os
import tempfile
from typing import Dict, List, Optional

import numpy as np

from ..quality import restraints as QR

ORDERED_CA = 1.0          # A: a residue is "ordered" when the CA spread of the models (RMSD to the mean after the fit) is at most this


def ensemble_name(run_dir: str) -> str:
    for nm in ("water-select_ensemble.pdb", "clean-select_ensemble.pdb"):
        if os.path.isfile(os.path.join(run_dir, "downloads", nm)):
            return nm
    raise ValueError("the run has no final ensemble (Water or Clean): is it finished?")


def _ms(v) -> Dict:
    v = np.asarray(v, float)
    return dict(mean=round(float(v.mean()), 3), sd=round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 3), min=round(float(v.min()), 3), max=round(float(v.max()), 3))


def _kabsch(P, Q):
    """rotation that fits P onto Q (both centred)"""
    U, s, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    return U @ D @ Vt


def _fit_to_mean(X: np.ndarray, idx: List[int], rounds: int = 3) -> np.ndarray:
    """models (n, atoms, 3) superposed on their mean over the atoms ``idx`` (iterative)"""
    Y = X - X[:, idx].mean(axis=1, keepdims=True)
    ref = Y[0, idx]
    for _ in range(rounds):
        Y = np.stack([y @ _kabsch(y[idx], ref) for y in Y])
        ref = Y[:, idx].mean(axis=0)
    return Y


def _rmsd_to_mean(Y, idx):
    m = Y[:, idx].mean(axis=0)
    return np.sqrt(((Y[:, idx] - m) ** 2).sum(-1).mean(-1))


def _ranges(nums: List[int]) -> str:
    nums = sorted(nums)
    out, s = [], None
    for i, n in enumerate(nums):
        if s is None:
            s = n
        if i == len(nums) - 1 or nums[i + 1] != n + 1:
            out.append(str(s) if s == n else "%d-%d" % (s, n))
            s = None
    return ", ".join(out)


def _ss_residues(run_dir: str):
    """The residues in a helix or a strand by CNNShift from the assigned shifts the calculation used (the author's choice, from the data, not DSSP of the models):
    (residues, note). Shifts with p >= 0.5, as autoNOE and the structure used them."""
    try:
        from ..autoassign import service as aas
        from ..structure.cnnshift import api
        setup = json.load(open(os.path.join(run_dir, "setup.json")))
        res = api.run(aas.rows_to_shifts((setup.get("assigned") or {}).get("rows") or [], 0.5), fmt="csv", sequence=setup["sequence"], first_residue=int(setup["first"]))
        rs = [int(r["resnum"]) for r in res["residues"] if r.get("ss") in ("H", "E")]
        nh, ne = sum(1 for r in res["residues"] if r.get("ss") == "H"), sum(1 for r in res["residues"] if r.get("ss") == "E")
        return rs, "helix + strand by CNNShift from the assigned shifts (p >= 0.5): %d helix, %d strand residues" % (nh, ne)
    except Exception as e:                                                  # no CNNShift model here: the row is left out
        return [], "CNNShift not available (%s)" % e


def compute(run_dir: str, quality: bool = True) -> Dict:
    from ..quality.service import clean_text
    ens = ensemble_name(run_dir)
    text = clean_text(open(os.path.join(run_dir, "downloads", ens)).read())
    A = QR.analyze(run_dir, ens, text)
    names, resnum, resname, elem, X = QR.read_models(text)
    nm = len(X)
    used = [n for n in A["noes"] if n["used"]]
    cls = dict(intra=sum(n["sep"] == 0 for n in used), sequential=sum(n["sep"] == 1 for n in used), medium=sum(2 <= n["sep"] <= 4 for n in used), long=sum(n["sep"] >= 5 for n in used))
    # violations per model: the NOEs used (r^-6 sum over the proton groups, as in the calculation)
    S = QR.sites(names, resnum, elem, X[0])
    rows, _ = QR.noe_rows(run_dir, ens[: -len("-select_ensemble.pdb")])
    V = []
    for r in rows:
        if r.get("removed", "0") not in ("0", ""):
            continue
        a, b = S.get((int(r["strip_res"]), r["strip_site"])), S.get((int(r["partner_res"]), r["partner_site"]))
        if not a or not b or set(a) == set(b):
            continue
        V.append(QR.eff(X, a, b) - float(r["upper"] or 6.0))
    V = np.array(V) if V else np.zeros((0, nm))
    over = np.clip(V, 0, None)
    src = None                                                          # the NOEs by the shifts of their atoms (strip_src / partner_src, runs from on)
    kept = [r for r in rows if r.get("removed", "0") in ("0", "")]
    if kept and kept[0].get("partner_src"):
        pair = [(r.get("strip_src") or "assigned", r["partner_src"]) for r in kept]
        src = dict(both_assigned=sum(a == "assigned" and b == "assigned" for a, b in pair), probable=sum("probable" in (a, b) and "predicted" not in (a, b) for a, b in pair),
                   predicted=sum("predicted" in (a, b) for a, b in pair))
    noe_v = dict(gt05=_ms((V > 0.5).sum(0)), gt03=_ms((V > 0.3).sum(0)), max=_ms(V.max(0) if len(V) else np.zeros(nm)), rms=_ms(np.sqrt((over ** 2).mean(0)) if len(V) else np.zeros(nm)))
    # dihedral windows and H-bonds per model
    idx = {(int(resnum[i]), names[i]): i for i in range(len(names))}
    tor_off, n_phi, n_psi = [], 0, 0
    ft, fh = os.path.join(run_dir, "restraints", "torsion.aco"), os.path.join(run_dir, "restraints", "hbond.upl")
    if os.path.isfile(ft):
        for n, nmx, lo, hi in QR.parse_torsions(ft):
            q = [(n - 1, "C"), (n, "N"), (n, "CA"), (n, "C")] if nmx == "PHI" else [(n, "N"), (n, "CA"), (n, "C"), (n + 1, "N")]
            if not all(k in idx for k in q):
                continue
            n_phi += nmx == "PHI"
            n_psi += nmx == "PSI"
            ang = QR._dih(X[:, [idx[k] for k in q]])
            width = (hi - lo) % 360.0
            tor_off.append(np.abs((ang - (lo + width / 2.0) + 180.0) % 360.0 - 180.0) - width / 2.0)
    T = np.array(tor_off) if tor_off else np.zeros((0, nm))
    tor_v = dict(gt5=_ms((T > 5).sum(0)), max=_ms(np.clip(T, 0, None).max(0) if len(T) else np.zeros(nm)))
    hb_over = []
    n_hb = 0
    if os.path.isfile(fh):
        for a, b, lh, ln_ in QR.parse_hbonds(fh):
            if (b, "H") in idx and (a, "O") in idx and (b, "N") in idx:
                n_hb += 1
                dh = np.linalg.norm(X[:, idx[(b, "H")]] - X[:, idx[(a, "O")]], axis=1)
                dn = np.linalg.norm(X[:, idx[(b, "N")]] - X[:, idx[(a, "O")]], axis=1)
                hb_over.append(np.maximum(dh - lh, dn - ln_))
    H = np.array(hb_over) if hb_over else np.zeros((0, nm))
    hb_v = dict(gt05=_ms((H > 0.5).sum(0)))
    # precision: RMSD to the mean structure over the ordered residues (and all)
    res_all = sorted(set(int(x) for x in resnum))
    ca = [idx[(r, "CA")] for r in res_all if (r, "CA") in idx]
    Y = _fit_to_mean(X, ca)
    spread = np.sqrt(((Y[:, ca] - Y[:, ca].mean(0)) ** 2).sum(-1).mean(0))
    ordered = [r for r, s in zip([r for r in res_all if (r, "CA") in idx], spread) if s <= ORDERED_CA]
    bb = lambda rs: [idx[(r, a)] for r in rs for a in ("N", "CA", "C") if (r, a) in idx]
    heavy = lambda rs: [i for i in range(len(names)) if int(resnum[i]) in set(rs) and elem[i] != "H"]
    prec = {}
    ss_res, ss_note = _ss_residues(run_dir)
    ss_res = [r for r in ss_res if (r, "CA") in idx]
    for lab, rs in (("ordered", ordered), ("ss", ss_res), ("all", res_all)):
        if len(rs) >= 3:
            Yo = _fit_to_mean(X, bb(rs))
            prec[lab] = dict(residues=_ranges(rs), n=len(rs), backbone=_ms(_rmsd_to_mean(Yo, bb(rs))), heavy=_ms(_rmsd_to_mean(Yo, heavy(rs))))
    out = dict(run=os.path.basename(run_dir.rstrip("/")), ensemble=ens, n_models=nm,
               restraints=dict(noe_total=len(used), **cls, noe_15n=sum(n["kind"] == "15N" for n in used), noe_13c=sum(n["kind"] == "13C" for n in used), noe_src=src,
                               hbond_pairs=n_hb, hbond_distances=2 * n_hb, dihedral_total=n_phi + n_psi, phi=n_phi, psi=n_psi, noe_left_out=sum(1 for n in A["noes"] if not n["used"])),
               violations=dict(noe=noe_v, dihedral=tor_v, hbond=hb_v), precision=prec, ordered_rule="CA spread <= %.1f A after the fit" % ORDERED_CA, ss_rule=ss_note)
    if quality:
        out["quality"] = _quality(text)
    return out


def _quality(text: str) -> Dict:
    """Ramachandran, bond / angle RMSZ and the clashscore of every model (the Structural quality code), mean +- sd."""
    from ..quality import ensemble as QE
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as fh:
        fh.write(text)
        p = fh.name
    try:
        e = QE.analyze_ensemble(p, hydrogens=True)                         # all-atom clashes need the hydrogens (the models have them; missing ones are added)
    finally:
        os.remove(p)
    av = e["average"]
    keep = ("rama_favored_pct", "rama_allowed_pct", "rama_outlier_pct", "rmsz_bonds", "rmsz_angles", "geometry_outliers", "rotamer_favored_pct", "rotamer_outlier_pct",
            "all_atom_clashscore", "all_atom_clashes", "heavy_unfavorable", "heavy_borderline", "flips_suggested")
    return {k: av[k] for k in keep if k in av}


def _pm(d, nd=2):
    return "%.*f +- %.*f" % (nd, d["mean"], nd, d["sd"])


def rows(t: Dict) -> List[List[str]]:
    """the table as [label, value] rows (section headers have an empty value)"""
    r, v, p, q = t["restraints"], t["violations"], t["precision"], t.get("quality", {})
    out = [["NMR distance and dihedral restraints", ""], ["Distance restraints (NOE)", str(r["noe_total"])], ["  intra-residue (|i-j| = 0)", str(r["intra"])],
           ["  sequential (|i-j| = 1)", str(r["sequential"])], ["  medium range (2 <= |i-j| <= 4)", str(r["medium"])], ["  long range (|i-j| >= 5)", str(r["long"])],
           ["  from 15N- / 13C-NOESY", "%d / %d" % (r["noe_15n"], r["noe_13c"])]] + ([
           ["  both atoms assigned (p >= 0.8)", str(r["noe_src"]["both_assigned"])], ["  an atom assigned with p 0.5-0.8", str(r["noe_src"]["probable"])],
           ["  an atom from the predicted shift (no SpinWeave assignment)", str(r["noe_src"]["predicted"])]] if r.get("noe_src") else []) + [["Hydrogen bonds (pairs; distance restraints)", "%d (%d)" % (r["hbond_pairs"], r["hbond_distances"])],
           ["Dihedral angle restraints (phi / psi)", "%d (%d / %d)" % (r["dihedral_total"], r["phi"], r["psi"])],
           ["Structure statistics (%d models, %s)" % (t["n_models"], t["ensemble"].split("-")[0]), ""], ["Violations per model (mean +- s.d.)", ""],
           ["  NOEs > 0.5 A", _pm(v["noe"]["gt05"], 1)], ["  NOEs > 0.3 A", _pm(v["noe"]["gt03"], 1)], ["  largest NOE violation (A)", _pm(v["noe"]["max"])],
           ["  RMS of the NOE violations (A)", _pm(v["noe"]["rms"], 3)], ["  dihedral windows exceeded > 5 deg", _pm(v["dihedral"]["gt5"], 1)],
           ["  largest dihedral violation (deg)", _pm(v["dihedral"]["max"], 1)], ["  H-bonds > 0.5 A", _pm(v["hbond"]["gt05"], 1)]]
    if q:
        groups = (("Deviations from ideal covalent geometry (mean over the models)", (("rmsz_bonds", "bond lengths, RMSZ", 2), ("rmsz_angles", "bond angles, RMSZ", 2), ("geometry_outliers", "bond / angle outliers per model", 1))),
                  ("Ramachandran (%)", (("rama_favored_pct", "favoured", 1), ("rama_allowed_pct", "allowed", 1), ("rama_outlier_pct", "outliers", 1))),
                  ("Side-chain rotamers (%)", (("rotamer_favored_pct", "favoured", 1), ("rotamer_outlier_pct", "outliers", 1))),
                  ("Clashes (per model)", (("all_atom_clashscore", "all-atom clashscore (per 1000 atoms)", 1), ("all_atom_clashes", "all-atom clashes", 1),
                                           ("heavy_unfavorable", "heavy-atom clashes, unfavourable", 1), ("heavy_borderline", "heavy-atom contacts, borderline", 1))),
                  ("Asn / Gln / His side chains", (("flips_suggested", "flips suggested per model", 1),)))
        for head, items in groups:
            got = [(k, lab, nd) for k, lab, nd in items if k in q]
            if got:
                out.append([head, ""])
                out += [["  " + lab, _pm(q[k], nd)] for k, lab, nd in got]
    out += [["Average RMSD to the mean structure (A)", ""]]
    for lab in ("ordered", "ss", "all"):
        if lab in p:
            name = {"ordered": "ordered residues (%s)" % p[lab]["residues"], "ss": "helix + strand residues (CNNShift; %s)" % p[lab]["residues"], "all": "all residues (%d)" % p[lab]["n"]}[lab]
            out += [["  " + name, ""], ["    backbone (N, CA, C)", _pm(p[lab]["backbone"])], ["    heavy atoms", _pm(p[lab]["heavy"])]]
    return out


def write(t: Dict, outdir: str) -> List[str]:
    import csv, html
    R = rows(t)
    w = max(len(a) for a, _ in R) + 2
    files = []
    txt = ["Table 1  NMR and refinement statistics (Pheasant NMR, run %s)" % t["run"], ""] + [(a.ljust(w) + b) if b else a for a, b in R] + ["", "ordered residues: %s" % t["ordered_rule"]] + \
          (["helix + strand residues: %s" % t["ss_rule"]] if t.get("ss_rule") else [])
    open(os.path.join(outdir, "table1.txt"), "w").write("\n".join(txt) + "\n")
    md = ["| | |", "|---|---|"] + ["| %s | %s |" % (("**%s**" % a) if not b else a.replace("  ", "&nbsp;&nbsp;"), b) for a, b in R]
    open(os.path.join(outdir, "table1.md"), "w").write("\n".join(md) + "\n")
    with open(os.path.join(outdir, "table1.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([["item", "value"]] + R)
    h = ["<html><head><meta charset='utf-8'><title>Table 1</title></head><body><table style='border-collapse:collapse;font-family:Arial;font-size:11pt'>",
         "<caption style='text-align:left;font-weight:bold'>Table 1. NMR and refinement statistics</caption>"]
    for a, b in R:
        h.append("<tr><td style='padding:1px 12px 1px %dpx;%s'>%s</td><td style='padding:1px 8px'>%s</td></tr>" % (4 + 10 * (len(a) - len(a.lstrip())), "font-weight:bold;border-top:1px solid #999" if not b else "", html.escape(a.strip()), html.escape(b)))
    h.append("</table></body></html>")
    open(os.path.join(outdir, "table1.html"), "w").write("\n".join(h))
    json.dump(dict(rows=R, run=t["run"], ensemble=t["ensemble"], n_models=t["n_models"], ordered_rule=t["ordered_rule"], ss_rule=t.get("ss_rule")), open(os.path.join(outdir, "table1.json"), "w"), indent=1)
    return ["table1.txt", "table1.md", "table1.csv", "table1.html", "table1.json"]
