"""The deposition folder of a run (docs/DEPOSITION.md): Table 1, NMR-STAR shifts, one NEF, the mmCIF ensemble, the checks, a README and a zip. Nothing outside the folder changes.

    python -m pheasant_nmr.deposit RUN_DIR [OUT_DIR]"""
from __future__ import annotations

import json
import os
import re
import time
import zipfile
from typing import Dict, List, Optional

from . import shifts as SH, table1 as T1, writers as W


def _structure_atoms(text: str):
    """{residue number: (residue name, set of atom names)} of the first model"""
    out: Dict[int, tuple] = {}
    for ln in text.splitlines():
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith(("ATOM", "HETATM")):
            r, rn, an = int(ln[22:26]), ln[17:20].strip(), ln[12:16].strip()
            out.setdefault(r, (rn, set()))[1].add("H" if an == "HN" else an)
    return out


def repaired_restraints(run_dir: str, rtext: str, seq: str, first: int) -> str:
    """final_restraints.nef with its NOE list made again from noe_clean.upl (runs before wrote a group with protons of several residues with the residue of its first atom;
    the CYANA file has every atom with its residue). Unchanged when there is no .upl or the restraints differ."""
    from ..structure.calc3d import export as E
    fu = os.path.join(run_dir, "restraints", "noe_clean.upl")
    if not os.path.isfile(fu):
        return rtext
    return E.replace_noe_frame(rtext, E.rows_from_upl(open(fu).read())) or rtext


def checks(setup: Dict, sh: Dict, t1: Dict, text: str, nef_text: str, analysis: Optional[Dict] = None) -> List[Dict]:
    seq, first = setup["sequence"], int(setup["first"])
    st = _structure_atoms(text)
    out = []

    def add(level, what, detail=""):
        out.append(dict(level=level, check=what, detail=detail))
    bad = [r for r, (rn, _) in st.items() if 0 <= r - first < len(seq) and SH.THREE.get(seq[r - first]) != rn]
    add("ok" if not bad else "warning", "the structure has the residues of the sequence at every number", "differ: " + ", ".join(map(str, bad)) if bad else "%d residues" % len(st))
    miss = ["%s%d %s" % (a["resname"], a["res"], a["atom"]) for a in sh["atoms"] if a["res"] in st and a["atom"] not in st[a["res"]][1]]
    nost = sorted({a["res"] for a in sh["atoms"] if a["res"] not in st})
    add("ok" if not miss else "warning", "every atom with a shift exists in the structure", ("missing: " + ", ".join(miss[:30]) + (" ..." if len(miss) > 30 else "")) if miss else "%d atoms" % len(sh["atoms"]))
    if nost:
        add("note", "shifts of residues the structure does not model (a tag)", ", ".join(map(str, nost)))
    rmiss = set()
    for ln in nef_text.splitlines():                                            # rows of the restraint loops: atoms against the structure (% expanded)
        p = ln.split()
        if len(p) >= 17 and p[0].isdigit() and p[3] == "A":
            for res, an in ((p[4], p[6]), (p[8], p[10])):
                if not res.lstrip("-").isdigit() or int(res) not in st:
                    continue
                names = st[int(res)][1]
                ok = any(n.startswith(an[:-1]) for n in names) if an.endswith("%") else an in names
                if not ok:
                    rmiss.add("%s %s" % (res, an))
    add("ok" if not rmiss else "warning", "every atom of a restraint exists in the structure", ", ".join(sorted(rmiss)[:30]) if rmiss else "")
    lo = sh["left_out"]
    add("note" if lo["tentative"] or lo["below_threshold"] else "ok", "left out of the shift list",
        "tentative (NOESY rescue, not confirmed): %s; residues below p %.2f: %d" % (", ".join(lo["tentative"]) or "none", sh["min_p"], lo["below_threshold"]))
    if analysis:
        viol = ["%d%s-%d%s (%.0f %% of the models, up to %.2f A)" % (n["i"], n["si"], n["j"], n["sj"], 100 * n["frac"], n["maxv"]) for n in analysis["noes"] if n["used"] and n["frac"] > 0.5]
        add("ok" if not viol else "note", "NOEs violated by more than 0.5 A in more than half of the models", "; ".join(viol[:40]) + (" ..." if len(viol) > 40 else ""))
        tv = ["%d %s (median %.0f, window %.0f..%.0f)" % (x["res"], x["kind"], x["med"], x["lo"], x["hi"]) for x in analysis["torsions"] if x["frac"] > 0.5]
        add("ok" if not tv else "note", "dihedral windows exceeded by more than 10 deg in more than half of the models", "; ".join(tv))
    rc = (setup.get("assigned") or {}).get("reference_check") or {}           # the 13C reference check of the SpinWeave run (possible baseline drift; applying it was the person's choice)
    if rc.get("lacs"):
        ap = rc.get("applied")
        add("note" if (rc["lacs"].get("suggest") and not ap) else "ok", "13C reference check (LACS-like)",
            rc["lacs"].get("verdict", "") + ("; applied: CA / CB %+.2f, CO %+.2f ppm" % (ap["CALI"], ap["CO"]) if ap else "; not applied (the shifts are as measured)"))
    have = {a["res"] for a in sh["atoms"]}
    no = [first + i for i, c in enumerate(seq) if (first + i) not in have and c != "P"]
    bbn = sum(1 for i, c in enumerate(seq) if c != "P" and any(a["res"] == first + i and a["atom"] == "H" for a in sh["atoms"]))
    add("ok" if not no else "note", "completeness", "backbone amides with a shift: %d of %d non-proline residues; residues without any shift: %s" % (bbn, sum(c != "P" for c in seq), ", ".join(map(str, no)) or "none"))
    return out


def build(run_dir: str, out_dir: Optional[str] = None, min_p: float = SH.MIN_P, quality: bool = True) -> Dict:
    from .. import __version__
    from ..quality.service import clean_text
    from ..quality import restraints as QR
    run_dir = os.path.abspath(run_dir)
    out = out_dir or os.path.join(run_dir, "deposition")
    os.makedirs(out, exist_ok=True)
    setup = json.load(open(os.path.join(run_dir, "setup.json")))
    title = setup.get("title") or os.path.basename(run_dir)
    ens = T1.ensemble_name(run_dir)
    text = clean_text(open(os.path.join(run_dir, "downloads", ens)).read())
    t1 = T1.compute(run_dir, quality=quality)
    files = T1.write(t1, out)
    sd = os.path.join(run_dir, "FINAL", "stereo_decisions.json")                  # the stereospecific decisions of the run, once the user confirmed them
    if os.path.isfile(sd):
        try:
            sdj = json.load(open(sd))
        except ValueError:
            sdj = {}
        if sdj.get("applied"):
            import copy
            from ..structure.calc3d import stereo as ST
            setup = dict(setup, assigned=copy.deepcopy(setup.get("assigned") or {}))
            ST.apply_to_result(setup["assigned"], sdj.get("rows") or [])
    sh = SH.collect(setup, setup.get("project"), min_p)
    open(os.path.join(out, "shifts.str"), "w").write(W.nmrstar_shifts(sh["atoms"], int(setup["first"]), title))
    files.append("shifts.str")
    fr = os.path.join(run_dir, "restraints", "final_restraints.nef")
    rtext = repaired_restraints(run_dir, open(fr).read(), setup["sequence"], int(setup["first"])) if os.path.isfile(fr) else ""
    nef_name = re.sub(r"[^A-Za-z0-9_]+", "_", title)[:40] + ".nef"
    nef = W.nef_combined(setup["sequence"], int(setup["first"]), title, sh["atoms"], rtext)
    open(os.path.join(out, nef_name), "w").write(nef)
    files.append(nef_name)
    try:
        nmod = W.mmcif(text, setup["sequence"], os.path.join(out, "ensemble.cif"), title)
        files.append("ensemble.cif")
    except Exception as e:
        nmod = None
        open(os.path.join(out, "ensemble.cif.error.txt"), "w").write(str(e))
    A = QR.analyze(run_dir, ens, text)
    ck = checks(setup, sh, t1, text, nef, A)
    json.dump(ck, open(os.path.join(out, "checks.json"), "w"), indent=1)
    open(os.path.join(out, "checks.txt"), "w").write("\n".join("[%s] %s%s" % (c["level"], c["check"], (": " + c["detail"]) if c["detail"] else "") for c in ck) + "\n")
    files += ["checks.txt", "checks.json"]
    readme = ["Deposition files of the structure calculation %s (Pheasant NMR %s, %s)" % (os.path.basename(run_dir), __version__, time.strftime("%Y-%m-%d %H:%M")), "",
              "table1.*        NMR and refinement statistics of the ensemble %s (%d models)" % (ens, t1["n_models"]),
              "shifts.str      NMR-STAR 3.1 assigned chemical shifts (BMRB): %d atoms; p >= %.2f; tentative residues left out" % (len(sh["atoms"]), min_p),
              "%-15s NEF 1.1: molecular system, chemical shifts, the NOE / H-bond / dihedral restraints of the final calculation (wwPDB OneDep)" % nef_name,
              "ensemble.cif    the ensemble as mmCIF (%s models)" % nmod,
              "checks.txt      the checks before deposition", "",
              "Not included (options): peak lists, NMR-STAR restraints, raw data. Author, sample and instrument records are entered in OneDep.", "",
              "Non-stereo-specific pairs (CH2 protons, Leu / Val methyls, NH2 protons): NMR-STAR ambiguity code 2; NEF x / y names."]
    open(os.path.join(out, "README.txt"), "w").write("\n".join(readme) + "\n")
    files.append("README.txt")
    zp = os.path.join(out, "deposition_%s.zip" % os.path.basename(run_dir))
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(os.path.join(out, f), f)
    man = dict(files=files, zip=os.path.basename(zp), n_shifts=len(sh["atoms"]), n_models=t1["n_models"], created=time.strftime("%Y-%m-%d %H:%M"), version=__version__)
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)             # what the page shows without making the files again
    return dict(folder=out, files=files, zip=os.path.basename(zp), n_shifts=len(sh["atoms"]), n_models=t1["n_models"], checks=ck, table1=T1.rows(t1), created=man["created"])
