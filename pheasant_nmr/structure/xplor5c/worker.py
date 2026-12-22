"""The worker of method 5c (runs in the OpenMM Python; ``python -m pheasant_nmr.structure.xplor5c.worker <run folder>``):
  1. Xplor-NIH annealing protocol (fold_protocol.py.tmpl) on ``smp`` processes in ``fold/`` (progress = the structures written);
  2. the ``top`` lowest by Xplor total energy -> ``xplor-select_ensemble.pdb`` (Xplor names made PDB-like: HN -> H, chain A);
  3. each of them refined in water by OpenMM, exactly as step W of 5a (``engine.Model.refine_water``: ff19SB + OPC, 20 ps at 300 K, the restraints at full strength):
     the heavy atoms of the Xplor structure, the hydrogens rebuilt by PDBFixer (Amber names), the NOE / H-bond / torsion restraints read from the source run's tables;
  4. the analysis of both ensembles with the restraints of the source run (``quality.restraints.analyze``: r^-6 sum, the NOEs used in Clean), the geometry (Ramachandran,
     rotamers, clashscore, RMSZ), the precision, the distance to the template and to the source run's water ensemble -> ``result.json``."""
from __future__ import annotations

import fnmatch
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

from ... import procutil

D = os.path.abspath(sys.argv[1])
CFG = json.load(open(os.path.join(D, "setup.json")))


def log(*a):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), " ".join(str(x) for x in a))
    open(os.path.join(D, "log.txt"), "a").write(s + "\n")
    print(s, flush=True)


def status(**kw):
    p = os.path.join(D, "status.json")
    try:
        st = json.load(open(p))
    except (OSError, ValueError):
        st = {}
    st.update(kw, pid=os.getpid())
    json.dump(st, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)


def cancelled():
    return os.path.exists(os.path.join(D, "cancel.flag"))


def std(text):
    """an Xplor PDB as Pheasant reads it: chain A, HN -> H, element column, no REMARK; the CH2 protons from the Xplor-NIH topology names to IUPAC (X1 -> X3: Gly HA1 ->
    HA3, Lys HB1 -> HB3, Ile HG11 -> HG13; ``export.xplor_name`` the other way) so the analysis and the water refinement (OpenMM, IUPAC) see the same protons"""
    from ..calc3d.export import CH2
    out = []
    for ln in text.splitlines():
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        name = ln[12:16].strip()
        nm = {"HN": "H", "HT1": "H1", "HT2": "H2", "HT3": "H3", "OT1": "O", "OT2": "OXT"}.get(name, name)
        for base in CH2.get(ln[17:20].strip(), ()):
            if nm == base + "1":
                nm = base + "3"
        el = "H" if re.match(r"^\d?H", name) else name[0]
        out.append(ln[:12] + (" %-3s" % nm if len(nm) < 4 else nm) + ln[16:21] + "A" + ln[22:54] + "  1.00  0.00          " + el.rjust(2))
    return "\n".join(out)


def ens_text(models):
    return "\n".join("MODEL %8d\n%s\nENDMDL" % (k + 1, t) for k, t in enumerate(models)) + "\nEND\n"


# ---------------------------------------------------------------- 1. Xplor-NIH
def run_xplor(fd="fold", cyc=1):
    fd = os.path.join(D, fd)
    status(state="running", stage="xplor%d" % cyc, message="cycle %d: Xplor-NIH fold.py, %d structures on %d processes" % (cyc, CFG["n"], CFG["smp"]), progress=dict(done=0, total=CFG["n"]))
    log("Xplor-NIH %s: annealing protocol (fold_protocol.py.tmpl), %d structures from an extended chain, -smp %d; %s (NOE + H-bond table of this cycle, torsion.tbl), gyration %s" % (
        CFG["xplor"], CFG["n"], CFG["smp"], ("all NOEs assigned from the template with the peaks of %s" if CFG.get("noes") == "template" else "the clean restraints of %s") % os.path.basename(CFG["source"]), CFG["gyr"]))
    t0 = time.time()
    one = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")   # one thread per Xplor process (the worker's OMP 4 made each use ~2 cores: load 63 on 32 threads)
    p = subprocess.Popen([CFG["xplor"], "-smp", str(CFG["smp"]), "-py", "fold.py"], cwd=fd, stdin=subprocess.DEVNULL, env=one, stdout=open(os.path.join(fd, "xplor.out"), "w"), stderr=subprocess.STDOUT,
                         **procutil.detached())                      # stdin closed: the xplor launcher copies stdin to .xplorInput and waits for its end
    while p.poll() is None:
        time.sleep(10)
        n = len([f for f in glob.glob(os.path.join(fd, "fold_*.pdb")) if os.path.basename(f)[5:-4].isdigit()])
        el = time.time() - t0
        status(progress=dict(done=n, total=CFG["n"]), message="cycle %d of %d: Xplor-NIH fold.py, %d of %d structures%s" % (cyc, CFG.get("cycles", 1), n, CFG["n"], (", about %.0f min left in this cycle" % (el / n * (CFG["n"] - n) / 60)) if n else ""))
        if cancelled():
            procutil.end_group(p.pid)
            raise SystemExit("stopped")
    rows = []
    for f in glob.glob(os.path.join(fd, "fold_*.pdb")):
        if not os.path.basename(f)[5:-4].isdigit():
            continue
        t = open(f).read()
        m = re.search(r"summary total\s+([-\d.]+)", t)
        v = re.search(r"summary noe\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)", t)
        rows.append(dict(file=os.path.basename(f), energy=float(m.group(1)) if m else float("inf"), noe_viol=int(v.group(3)) if v else -1, text=t))
    rows.sort(key=lambda r: r["energy"])
    log("cycle %d: Xplor-NIH %d structures in %.0f min (exit %s)" % (cyc, len(rows), (time.time() - t0) / 60, p.returncode))
    if not rows:
        raise RuntimeError("Xplor-NIH wrote no structure: see fold/xplor.out")
    return rows


# ---------------------------------------------------------------- restraints of the source run on an OpenMM model
def _top_or(s):
    """the parts of '(A) or (B) ...' at the top level of a parenthesised selection, else None"""
    s = s.strip()
    if s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        parts, depth, cur = [], 0, ""
        i = 0
        while i < len(inner):
            ch = inner[i]
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and inner[i:i + 4].lower() == " or ":
                parts.append(cur); cur = ""; i += 4
                continue
            cur += ch
            i += 1
        parts.append(cur)
        if len(parts) > 1 and all(p.strip().startswith("(") for p in parts):
            return parts
    return None


def _sel(names_by_res, s):
    """atom indices of a selection of the exported tables: (resid N and name X) / (name X or name Y) / wildcards / ((resid N and ...) or (resid M and ...)) (ambiguous)"""
    parts = _top_or(s)
    if parts:
        out = []
        for p_ in parts:
            out += [i for i in _sel(names_by_res, p_) if i not in out]
        return out
    m = re.match(r"\s*\(?\s*resid\s+(-?\d+)\s+and\s+(.*)\)\s*$", s)
    if not m:
        return []
    res, rest = int(m.group(1)), m.group(2)
    pats = re.findall(r"name\s+([A-Za-z0-9*%#']+)", rest)
    have = names_by_res.get(res, {})
    pats = [p[:-1] + "3" if (p.endswith("1") and p not in have and p[:-1] + "3" in have and p[:-1] + "2" in have) else p for p in pats]   # Xplor-NIH CH2 X1 = IUPAC X3 (export.xplor_name)
    out = []
    for nm, idx in have.items():
        if any(fnmatch.fnmatch(nm, p.replace("%", "*").replace("#", "*")) or (p == "HN" and nm == "H") for p in pats):
            out.append(idx)
    return out


def _paren_groups(line):
    out, depth, cur = [], 0, ""
    for ch in line:
        if ch == "(":
            depth += 1
        if depth:
            cur += ch
        if ch == ")":
            depth -= 1
            if depth == 0:
                out.append(cur)
                cur = ""
    tail = line[line.rfind(")") + 1:].split()
    return out, tail


def read_restraints(M):
    from ..calc3d.noe import Restraint
    byres = {}
    for (res, nm), i in M.names.items():
        byres.setdefault(res, {})[nm] = i
    R, bad = [], 0
    for fname, tag in ((CFG.get("final_table") or "noe_hbond.tbl", "noe"),):
        for k, ln in enumerate(open(os.path.join(D, fname))):
            if not ln.lstrip().startswith("assign"):
                continue
            g, tail = _paren_groups(ln)
            if len(g) < 2 or len(tail) < 3:
                continue
            a, b = _sel(byres, g[0]), _sel(byres, g[1])
            if not a or not b:
                bad += 1
                continue
            dd, dm, dp = float(tail[0]), float(tail[1]), float(tail[2])
            R.append(Restraint("x%d" % k, a, b, dd + dp, max(dd - dm, 1.8), tag))
    tors = []
    for ln in open(os.path.join(D, "torsion.tbl")):
        if not ln.lstrip().startswith("assign"):
            continue
        g, tail = _paren_groups(ln)
        if len(g) < 4 or len(tail) < 3:
            continue
        q = [(_sel(byres, x) or [None])[0] for x in g[:4]]
        if None in q:
            bad += 1
            continue
        c, target, rng = float(tail[0]), float(tail[1]), float(tail[2])
        tors.append(("T", q, [(target - rng, target + rng)]))
    return R, tors, bad


# ---------------------------------------------------------------- 2b. the NOEs the ensemble violates consistently (excluded from the next cycle)
EXCL_V, EXCL_FRAC = 0.5, 0.5                    # violated by more than 0.5 A in at least half of the lowest-energy structures
EXCL_MIN = 10                                   # no exclusion judged from fewer structures (a test with 4: 2 unconverged models took 121 NOEs that the 5a ensemble satisfies)


def consistent_violations(models_text, tbl):
    """for every NOE line of ``tbl`` (not the H-bonds: the part after the line '! NOE restraints ... backbone H-bonds'), the share of the models that violate it by more than
    EXCL_V (r^-6 sum over the proton pairs of the two selections, as the tables are written); returns {line number: (share, max violation, line)}"""
    byres, X = {}, []
    for k, t in enumerate(models_text):
        xyz = []
        for l in t.splitlines():
            if l.startswith("ATOM"):
                if k == 0:
                    byres.setdefault(int(l[22:26]), {})[l[12:16].strip()] = len(xyz)
                xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        X.append(xyz)
    n0 = len(X[0])
    X = np.array([x for x in X if len(x) == n0])
    out, in_hb = {}, False
    for k, ln in enumerate(open(tbl)):
        if "backbone H-bonds" in ln:
            in_hb = True
        if in_hb or not ln.lstrip().startswith("assign"):
            continue
        g, tail = _paren_groups(ln)
        if len(g) < 2 or len(tail) < 3:
            continue
        a, b = _sel(byres, g[0]), _sel(byres, g[1])
        if not a or not b:
            continue
        up = float(tail[0]) + float(tail[2])
        A, B = np.array(a), np.array(b)
        d = np.linalg.norm(X[:, A, None, :] - X[:, None, B, :], axis=-1)
        same = A[:, None] == B[None, :]
        r6 = np.where(same[None], 0.0, np.where(same[None], 1.0, d) ** -6.0).sum(axis=(1, 2))
        de = r6 ** (-1.0 / 6.0)
        v = de - up
        out[k] = (float(np.mean(v > EXCL_V)), float(v.max()), ln.rstrip())
    return out


def exclude(models_text, tbl_in, tbl_out, cyc):
    if len(models_text) < EXCL_MIN:
        open(tbl_out, "w").write(open(tbl_in).read())
        log("after cycle %d: only %d structures to judge from (< %d): nothing left out, cycle %d uses the same table" % (cyc, len(models_text), EXCL_MIN, cyc + 1))
        return []
    V = consistent_violations(models_text, tbl_in)
    bad = {k for k, (f, m, _) in V.items() if f >= EXCL_FRAC}
    with open(tbl_out, "w") as fh:
        for k, ln in enumerate(open(tbl_in)):
            if k in bad:
                fh.write("! excluded after cycle %d: violated > %.1f A in %.0f %% of the lowest %d (max %.2f A)\n! %s" % (cyc, EXCL_V, 100 * V[k][0], len(models_text), V[k][1], ln))
            else:
                fh.write(ln)
    rows = [dict(line=k, share=round(V[k][0], 2), max=round(V[k][1], 2), restraint=V[k][2]) for k in sorted(bad, key=lambda k: -V[k][1])]
    log("after cycle %d: %d of %d NOEs violated > %.1f A in >= %.0f %% of the lowest %d -> left out of cycle %d" % (cyc, len(bad), len(V), EXCL_V, 100 * EXCL_FRAC, len(models_text), cyc + 1))
    return rows


# ---------------------------------------------------------------- 3. water refinement (OpenMM, as step W of 5a)
def water(top):
    from ..calc3d import engine
    from ... import gpu_queue
    status(stage="water", message="water refinement (OpenMM, as step W of 5a): waiting for the GPU", progress=dict(done=0, total=len(top)))
    slot = None
    dev = "cpu"
    if gpu_queue.list_gpus():
        slot = gpu_queue.acquire("5c water", os.path.basename(D), device="auto", cancel=cancelled)
        dev = "cuda:%d" % slot.index if slot.index is not None else "cpu"
    out = []
    try:
        for k, r in enumerate(top):
            if cancelled():
                raise SystemExit("stopped")
            heavy = "\n".join(l for l in std(r["text"]).splitlines() if not l.endswith(" H")) + "\nEND\n"
            t = time.time()
            M = engine.Model(heavy, None, CFG["sequence"], CFG["first"], "cuda" if dev.startswith("cuda") else "cpu")
            R, tors, bad = read_restraints(M)
            M.R, M.tors = R, tors
            x0 = M.start_xyz()
            x, e = M.refine_water(x0, np.ones(len(R), bool), 500 + k, ps=20.0, k=5000.0, water="opc")
            buf = []
            import io
            from openmm import app, unit
            fh = io.StringIO()
            app.PDBFile.writeModel(M.top, x / 10 * unit.nanometer, fh, keepIds=True)
            out.append(dict(text="\n".join(l for l in fh.getvalue().splitlines() if l.startswith(("ATOM", "HETATM"))), energy=e))
            if k == 0:
                log("water: restraints read %d NOE / H-bond, %d torsions (%d selections not found)" % (len(R), len(tors), bad))
            status(progress=dict(done=k + 1, total=len(top)), message="water refinement: %d of %d (%.0f s each)" % (k + 1, len(top), time.time() - t))
    finally:
        if slot is not None:
            slot.release()
    return out


# ---------------------------------------------------------------- 4. analysis
def analyse(name, models_text):
    from ...quality import restraints as RS
    from ...deposit import table1 as T1
    from ..calc3d import noe as N
    ens = ens_text(models_text)
    open(os.path.join(D, "%s-select_ensemble.pdb" % name), "w").write(ens)
    try:                                                                 # the restraints of the source run (a finished run); a run without its result: own table only
        r = RS.analyze(CFG["source"], "water-select_ensemble.pdb", ens)
    except Exception as e:
        log("the restraints of %s not read (%s): violations of the last table only" % (os.path.basename(CFG["source"]), str(e)[:80]))
        r = dict(noes=[], hbonds=[], torsions=[], per_model=dict(gt05=[0.0], max=[0.0]), unread=True)
    used = [n for n in r["noes"] if n["used"]]
    q = T1._quality(ens)

    def ca(t):
        d = {}
        for l in t.splitlines():
            if l.startswith("ATOM") and l[12:16].strip() == "CA":
                d[int(l[22:26])] = [float(l[30:38]), float(l[38:46]), float(l[46:54])]
        return d
    core = list(range(CFG["first"] + 3, CFG["first"] + len(CFG["sequence"]) - 1))
    C_ = [ca(t) for t in models_text]
    core = [k for k in core if all(k in c for c in C_)]
    X = np.array([[c[k] for k in core] for c in C_])

    def fit(a, b):
        a0, b0 = a - a.mean(0), b - b.mean(0)
        u, s, vt = np.linalg.svd(a0.T @ b0)
        dd = np.sign(np.linalg.det(u @ vt))
        return a0 @ (u @ np.diag([1, 1, dd]) @ vt) + b.mean(0)
    ref = X[0]
    for _ in range(5):
        A = [fit(x, ref) for x in X]
        ref = np.mean(A, 0)
    prec = float(np.sqrt(np.mean([((a - ref) ** 2).sum(1).mean() for a in A])))
    comp = {}
    for lab, path in (("source water ensemble", os.path.join(CFG["source"], "downloads", "water-select_ensemble.pdb")),):
        if os.path.isfile(path):
            t = open(path).read()
            ms = [m for m in re.split(r"^MODEL.*$", t, flags=re.M) if "ATOM" in m]
            S_ = [ca(m) for m in ms]
            Y = np.array([[s[k] for k in core] for s in S_ if all(k in s for k in core)])
            if len(Y):
                yref = Y[0]
                for _ in range(5):
                    yref = np.mean([fit(y, yref) for y in Y], 0)
                comp[lab] = dict(rmsd=round(float(N.rmsd(fit(ref, yref), yref)), 2), tm=round(float(N.tm_score(ref, yref)), 3))
    tem = (CFG.get("structure") or {}).get("text")
    if tem:
        T = ca(tem)
        if all(k in T for k in core):
            Y = np.array([T[k] for k in core])
            comp["template"] = dict(rmsd=round(float(N.rmsd(fit(ref, Y), Y)), 2), tm=round(float(N.tm_score(ref, Y)), 3))
    per = r["per_model"]
    ft = CFG.get("final_table") or "noe_hbond.tbl"                    # the table Xplor-NIH used in the last cycle (NOE lines; Xplor's own count)
    V = consistent_violations(models_text, os.path.join(D, ft))
    return dict(source_checked=not r.get("unread"), final_table=ft, final_noes=len(V), final_viol05_per_model=round(sum(v[0] for v in V.values()), 1), final_viol05_in30pct=sum(1 for v in V.values() if v[0] >= 0.3),
                final_max=round(max([v[1] for v in V.values()] or [0.0]), 2),models=len(models_text), noes_used=len(used), noe_viol05_per_model=round(float(np.mean(per["gt05"])), 1), noe_viol05_in30pct=sum(1 for n in used if n["frac"] >= 0.3),
                noe_max=round(float(max(per["max"])), 2), hbonds=len(r["hbonds"]), hbond_viol=sum(1 for h in r["hbonds"] if h["frac"] >= 0.3), torsions=len(r["torsions"]),
                torsion_viol=sum(1 for t in r["torsions"] if t["frac"] >= 0.3), precision_ca=round(prec, 2), core="%d-%d" % (core[0], core[-1]), compare=comp,
                quality={k: v for k, v in q.items() if isinstance(v, dict)},
                worst_noes=[dict(i=n["i"], si=n["si"], j=n["j"], sj=n["sj"], upper=n["upper"], frac=round(n["frac"], 2), maxv=round(n["maxv"], 2)) for n in sorted(used, key=lambda n: -n["maxv"])[:25]])


def main():
    open(os.path.join(D, "log.txt"), "a").close()
    try:
        res = dict(cycles=[])
        tbl = "noe_hbond.tbl"
        if CFG.get("noes") == "template":                                    # default (#5 protocol): every NOE assigned from the template, nothing screened
            status(state="running", stage="assign", message="assigning the NOESY peaks of %s from the template (every tier)" % os.path.basename(CFG["source"]))
            from . import assign_all
            res["assignment"] = assign_all.build(CFG["source"], D, log, uniform=bool(CFG.get("uniform_bounds")))
            a_ = res["assignment"]
            log("NOEs from the template: %d peaks assigned -> %d restraints (%d between more than two residues), classes %s; %d template H-bonds, %d phi/psi windows (%s)" % (
                a_["peaks_assigned"], a_["restraints"], a_["ambiguous"], a_["classes"], a_["hbonds"], a_["torsions"], a_["torsion_note"]))
            json.dump(res, open(os.path.join(D, "result.json"), "w"), indent=1)
        for cyc in range(1, int(CFG.get("cycles", 1)) + 1):
            fd = "fold" if cyc == 1 else "fold_c%d" % cyc
            if cyc > 1:                                                      # the same fold.py with the table of this cycle
                os.makedirs(os.path.join(D, fd), exist_ok=True)
                open(os.path.join(D, fd, "fold.py"), "w").write(open(os.path.join(D, "fold", "fold.py")).read().replace('"../noe_hbond.tbl"', '"../%s"' % tbl))
            rows = run_xplor(fd, cyc)
            top = rows[:CFG["top"]]
            cy = dict(cycle=cyc, folder=fd, table=tbl, n=len(rows), energies=[round(r["energy"], 1) for r in top], files=[r["file"] for r in top])
            if cyc < int(CFG.get("cycles", 1)):
                nxt = "noe_hbond_c%d.tbl" % (cyc + 1)
                cy["excluded"] = exclude([std(r["text"]) for r in top], os.path.join(D, tbl), os.path.join(D, nxt), cyc)
                if not cy["excluded"] and len(top) >= EXCL_MIN:                  # converged: the next cycle would use the same table
                    res["cycles"].append(cy)
                    res["converged_after"] = cyc
                    log("converged after cycle %d: no NOE left out, the remaining cycles are not run" % cyc)
                    break
                tbl = nxt
            res["cycles"].append(cy)
            json.dump(res, open(os.path.join(D, "result.json"), "w"), indent=1)
        res["xplor"] = dict(n=len(rows), energies=[round(r["energy"], 1) for r in top], files=[r["file"] for r in top], folder=fd, table=tbl)
        CFG["final_table"] = tbl                                             # the water refinement keeps the restraints of the last cycle
        status(stage="analysis", message="analysis of the Xplor-NIH ensemble")
        res["xplor_ensemble"] = analyse("xplor", [std(r["text"]) for r in top])
        X_ = res["xplor_ensemble"]
        log("Xplor ensemble (lowest %d): NOE > 0.5 A per model %.1f of the last table (%s, %d NOEs), %.1f of the source run's table; in >= 30 %% of the models %d / %d; precision %.2f A" % (
            len(top), X_["final_viol05_per_model"], tbl, X_["final_noes"], X_["noe_viol05_per_model"], X_["final_viol05_in30pct"], X_["noe_viol05_in30pct"], X_["precision_ca"]))
        json.dump(res, open(os.path.join(D, "result.json"), "w"), indent=1)
        if CFG.get("water"):
            W = water(top)
            status(stage="analysis", message="analysis of the water-refined ensemble")
            res["water_ensemble"] = analyse("water", [w["text"] for w in W])
            res["water_energies"] = [round(w["energy"], 1) for w in W]
            X_ = res["water_ensemble"]
            log("water ensemble: NOE > 0.5 A per model %.1f of the last table, %.1f of the source run's table; in >= 30 %% of the models %d / %d; precision %.2f A" % (
                X_["final_viol05_per_model"], X_["noe_viol05_per_model"], X_["final_viol05_in30pct"], X_["noe_viol05_in30pct"], X_["precision_ca"]))
        json.dump(res, open(os.path.join(D, "result.json"), "w"), indent=1)
        status(state="done", stage="done", message="finished")
        log("finished")
    except SystemExit as e:
        status(state="cancelled", message=str(e))
        log("stopped")
    except Exception as e:
        import traceback
        log("ERROR %s: %s" % (type(e).__name__, e))
        open(os.path.join(D, "worker.out"), "a").write(traceback.format_exc())
        status(state="error", message="%s: %s" % (type(e).__name__, e))


if __name__ == "__main__":
    main()
