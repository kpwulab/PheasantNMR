"""Method 5c: Xplor-NIH structure calculation from the restraints of an existing Pheasant structure run (its final NOE, H-bond and torsion tables).

Xplor-NIH ``fold.py`` (extended chain, torsion-angle dynamics) runs on ``smp`` processes; the lowest-energy 20 structures are refined in water by OpenMM (the same refinement as the
water step of the other structure methods); the violations of the run's restraints and the statistics are then reported.

    setup(project) the runs whose restraints can be used, Xplor-NIH and OpenMM, the cores
    start(project, body) body: source (run name), noes ("template" default | "clean"), n (100 / 150), smp, cycles (1-7; default 7 / 2), water (bool), top (20)
    status(project, run) the state of a 5c run (or the last)
    result(project, run) its statistics

NOE source: ``template`` (default) = the peaks of the run's setup assigned from the template, every NOE, nothing screened (``assign_all``), then up to 7 exclusion cycles (stops when a
cycle leaves nothing out); ``clean`` = the final tables of a finished run (restraints/noe_clean.tbl + hbond.tbl + torsion.tbl), default 2 cycles.
Runs live in ``<project>/PheasantNMR/structure3d/xplor-<time>/`` next to the other structure runs; nothing outside changes.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import time
from typing import Optional

from ... import programs, procutil
from ..calc3d import service as C

HERE = os.path.dirname(os.path.abspath(__file__))
AA3 = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR",
           W="TRP", Y="TYR", V="VAL")


def physical_cores() -> int:
    """physical cores (not hardware threads): the default SMP is half of these (16 cores / 32 threads -> 8); Linux and macOS (parallel.physical_cores)"""
    from ...parallel import physical_cores as pc
    return pc()


def runs5c(project: str):
    return sorted(glob.glob(os.path.join(C.root(project), "xplor-*")), reverse=True)


def setup(project: str) -> dict:
    src = []
    for d in sorted(glob.glob(os.path.join(C.root(project), "run-*")), reverse=True):
        try:
            s = json.load(open(os.path.join(d, "setup.json")))
        except (OSError, ValueError):
            continue
        if not s.get("lists") or not s.get("structure"):
            continue
        rd = os.path.join(d, "restraints")
        clean = os.path.isfile(os.path.join(rd, "noe_clean.tbl"))
        kinds = sorted({u.get("kind") for u in s.get("lists", [])})
        try:
            state = json.load(open(os.path.join(d, "status.json"))).get("state")
        except (OSError, ValueError):
            state = "?"
        src.append(dict(run=os.path.basename(d), method=C.method_of(s), title=s.get("title") or "", kinds=kinds, only3d=all(k in ("NOESY", "NOESY13C") for k in kinds), state=state, has_clean=clean,
                        n_noe=sum(1 for l in open(os.path.join(rd, "noe_clean.tbl")) if l.lstrip().startswith("assign")) if clean else None))
    cpus = physical_cores()
    return dict(sources=src, xplor=programs.find("xplor"), openmm=C.environment(), cpus=cpus, threads=os.cpu_count() or 1, smp_default=max(1, cpus // 2),
                runs=[status(project, os.path.basename(r)) for r in runs5c(project)[:10]])


def _fold_script(n: int, seqfile: str, noefile: str, dihefile: str, gyr: str) -> str:
    """the annealing protocol of Pheasant NMR (fold_protocol.py.tmpl) with the file names, the number of structures and the gyration selection of this run"""
    t = open(os.path.join(HERE, "fold_protocol.py.tmpl")).read()
    for key, val in (("@NSTRUCT@", str(n)), ("@SEQFILE@", seqfile), ("@NOEFILE@", noefile), ("@DIHEFILE@", dihefile), ("@GYRSEL@", gyr)):
        if key not in t:
            raise RuntimeError("the protocol template changed: %s not found" % key)
        t = t.replace(key, val)
    return t


def start(project: str, body: dict) -> dict:
    xplor = programs.find("xplor")
    if not xplor:
        raise ValueError("Xplor-NIH was not found: choose it on the Projects page (Programs)")
    env = C.environment()
    if not env.get("ok"):
        raise ValueError("the OpenMM Python is not available (water refinement and analysis): " + str(env.get("install", "")))
    srcname = os.path.basename(str(body.get("source") or ""))
    src = os.path.join(C.root(project), srcname)
    rd = os.path.join(src, "restraints")
    noes = body.get("noes") or "template"
    if noes not in ("template", "clean"):
        raise ValueError("NOEs: template (all NOEs assigned from the template) | clean (the final tables of a finished run)")
    if not srcname or not os.path.isfile(os.path.join(src, "setup.json")):
        raise ValueError("choose a structure run (its peaks, shifts and template are used)")
    if noes == "clean" and not os.path.isfile(os.path.join(rd, "noe_clean.tbl")):
        raise ValueError("this run has no final restraint tables (restraints/noe_clean.tbl): choose a finished run, or the NOEs from the template")
    for r in runs5c(project):
        st = status(project, os.path.basename(r))
        if st.get("state") in ("running", "starting"):
            raise ValueError("a 5c run is going on (%s): wait or stop it" % st["run"])
    n = int(body.get("n") or 150)
    if n not in (100, 150):
        raise ValueError("structures: 100 or 150")
    cpus = physical_cores()
    smp = int(body.get("smp") or max(1, cpus // 2))
    if not 1 <= smp <= cpus:
        raise ValueError("SMP: 1 to %d processes (the physical cores)" % cpus)
    s = json.load(open(os.path.join(src, "setup.json")))
    seq, first = s["sequence"], int(s["first"])
    d = os.path.join(C.root(project), "xplor-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(os.path.join(d, "fold"))
    open(os.path.join(d, "seq.txt"), "w").write("".join(AA3.get(a, "UNK") + "\n" for a in seq))
    if noes == "clean":                                                   # the template mode: the worker writes the tables (assign_all) before the first cycle
        noe = open(os.path.join(rd, "noe_clean.tbl")).read()
        hb = open(os.path.join(rd, "hbond.tbl")).read() if os.path.isfile(os.path.join(rd, "hbond.tbl")) else ""
        open(os.path.join(d, "noe_hbond.tbl"), "w").write(noe + "\n" + hb)
        open(os.path.join(d, "torsion.tbl"), "w").write(open(os.path.join(rd, "torsion.tbl")).read())
    last = first + len(seq) - 1
    gyr = "resid %d:%d" % (first + 3, last - 1)                         # as the author's runs: the tails out (Ub 6:75 of 1-76 with GSGGS, ICV84 4:80 of 1-81)
    open(os.path.join(d, "fold", "fold.py"), "w").write(_fold_script(n, "../seq.txt", "../noe_hbond.tbl", "../torsion.tbl", gyr))
    cycles = int(body.get("cycles") or (7 if noes == "template" else 2))
    if not 1 <= cycles <= 7:
        raise ValueError("cycles: 1 to 7")
    cfg = dict(project=project, source=src, source_title=s.get("title", ""), noes=noes, n=n, smp=smp, water=bool(body.get("water", True)), top=int(body.get("top") or 20), xplor=xplor, cycles=cycles,
               sequence=seq, first=first, gyr=gyr, uniform_bounds=bool(body.get("uniform_bounds")), structure=s.get("structure"), created=time.strftime("%Y-%m-%dT%H:%M:%S"), version=__import__("pheasant_nmr").__version__,
               title=body.get("title") or "5c Xplor-NIH: %s of %s, %d structures x up to %d cycles" % ("all NOEs from the template" if noes == "template" else "the clean NOEs", srcname, n, cycles))
    json.dump(cfg, open(os.path.join(d, "setup.json"), "w"), indent=1)
    envv = dict(os.environ, PYTHONPATH=C.package_root() + os.pathsep + os.environ.get("PYTHONPATH", ""), OMP_NUM_THREADS="4", PYTHONUTF8="1")
    log = open(os.path.join(d, "worker.out"), "w")
    p = subprocess.Popen([env["python"], "-X", "utf8", "-m", "pheasant_nmr.structure.xplor5c.worker", d], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=envv, cwd=d, **procutil.detached())
    import threading
    threading.Thread(target=p.wait, daemon=True).start()
    json.dump(dict(state="starting", stage="", message="starting", pid=p.pid, started=time.strftime("%Y-%m-%dT%H:%M:%S")), open(os.path.join(d, "status.json"), "w"))
    return status(project, os.path.basename(d))


def status(project: str, run: Optional[str] = None) -> dict:
    rs = runs5c(project)
    d = os.path.join(C.root(project), os.path.basename(run)) if run else (rs[0] if rs else None)
    if not d or not os.path.isdir(d):
        return {}
    try:
        st = json.load(open(os.path.join(d, "status.json")))
    except (OSError, ValueError):
        st = dict(state="?")
    try:
        cfg = json.load(open(os.path.join(d, "setup.json")))
    except (OSError, ValueError):
        cfg = {}
    if st.get("state") in ("running", "starting") and not C._alive(int(st.get("pid") or 0)):
        st["state"] = "cancelled" if os.path.exists(os.path.join(d, "cancel.flag")) else "error"
        st["message"] = (st.get("message") or "") + " (the worker stopped)"
    done = len([f for f in glob.glob(os.path.join(d, "fold", "fold_*.pdb")) if os.path.basename(f)[5:-4].isdigit()])
    return dict(st, run=os.path.basename(d), title=cfg.get("title", ""), n=cfg.get("n"), smp=cfg.get("smp"), source=os.path.basename(cfg.get("source", "")), folded=done)


def stop(project: str, run: Optional[str] = None) -> dict:
    st = status(project, run)
    if not st:
        return {}
    d = os.path.join(C.root(project), st["run"])
    open(os.path.join(d, "cancel.flag"), "w").write("stop")
    procutil.end_group(st.get("pid"))                # a missing pid (0) no longer signals the server's own process group
    return status(project, st["run"])


def result(project: str, run: Optional[str] = None) -> dict:
    st = status(project, run)
    if not st:
        return {}
    d = os.path.join(C.root(project), st["run"])
    f = os.path.join(d, "result.json")
    return dict(status=st, result=json.load(open(f)) if os.path.isfile(f) else None,
                log=open(os.path.join(d, "log.txt")).read()[-6000:] if os.path.isfile(os.path.join(d, "log.txt")) else "")
