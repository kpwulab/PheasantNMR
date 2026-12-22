"""Structure > 3D structure: the server side (numpy only). The calculation itself runs in a worker process that has OpenMM (``runner.py``); this module prepares a run, starts it, reports its progress and serves
its files.

    setup(project)          what the page needs: the NOESY tables and the 3D cubes of the project, the SpinWeave / CNNShift results that can be inherited, the OpenMM Python, the presets
    start(project, body)    write ``<project>/PheasantNMR/structure3d/<run>/setup.json`` and start the worker
    status(project)         the state of the last run (progress, estimated time, the finished stages with the ensemble of each)
    stop(project)           ask the worker to stop after the conformer it is on
    result(project)         the last run in full: CYANA-style table, steps, final summary
    file(project, name)     a text file of the last run (ensembles, tables, log)

Nothing in a peak table of the project is changed: peaks that are picked here (presets) live in the run folder."""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional

from ... import userdirs, paths, peaktable as pt, procutil

FOLDER = "structure3d"
from .stages import STAGES
PICK_PRESETS = {"strong": dict(mult=6, contrast=10, label="strong peaks only"), "standard": dict(mult=5, contrast=6, label="standard"),
                "weak": dict(mult=4, contrast=5, label="weak peaks included"), "veryweak": dict(mult=3, contrast=4, label="very weak peaks included")}
# the NOESY peaks of a run:
# the saved tables, the autoPilot picking (CLIP with the contrast by HSQC-root decoys, FDR 10 %) or the same with weak signals (FDR 20 %); the fixed presets above
# (no HSQC roots, no error estimate) are no longer offered on the page
AUTOPICK_MODES = {"autopilot": dict(target=None, label="autoPilot picking (CLIP, HSQC-root decoys, FDR 10 %)"),
                  "weak": dict(target=0.20, label="weak signals included (CLIP, HSQC-root decoys, FDR 20 %)")}
SIZE_PRESETS = {"quick": dict(nconf=10, nfinal=20, nfold_conf=4, label="quick (10 conformers per round, 20 in Screen and Clean)"),
                "standard": dict(nconf=20, nfinal=50, nfold_conf=5, label="standard (20 per round, 50 in Screen and Clean)"),
                "full": dict(nconf=50, nfinal=100, nfold_conf=10, label="full (50 per round, 100 in Screen and Clean)")}
AB_PS = (20, 50, 200, 700)                       # step 5b (ab initio folding): the annealing of one conformer on a GPU (ps), from a stretched chain at 1000 K
GPU_PS = (50, 200, 700)                  # the length of the annealing of one conformer on a GPU (ps; 200 for autoPilot, author); the CPU is fixed at 20 ps (runner.protocol)
CANDIDATES = (os.path.expanduser("~/.venvs/pheasant-openmm/bin/python"))
_ENV: Optional[dict] = None


def package_root() -> str:
    """The folder that holds the ``pheasant`` package (what the worker needs on its PYTHONPATH; absolute, the worker runs in the run folder)."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def root(project: str) -> str:
    return os.path.join(paths.out_dir(project), FOLDER)


# a GPU platform in OpenMM's list is not
# yet a GPU that works; each of CUDA / OpenCL is tried on a one-particle system, and only the ones that make a context count (gpu_platforms; the others in gpu_errors)
_PROBE = (
    "import openmm, pdbfixer, json, random\n"
    "names = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]\n"
    "ok, bad = [], {}\n"
    "for n in ('CUDA', 'OpenCL'):\n"
    "    if n in names:\n"
    "        try:\n"
    "            s = openmm.System(); s.addParticle(1.0)\n"
    "            s.addParticle(1.0); f = openmm.CustomBondForce('k*(r-r0)^2+%.12f*r' % random.random()); f.addGlobalParameter('k', 1.0); f.addGlobalParameter('r0', 0.3); f.addBond(0, 1, []); s.addForce(f)\n"
    "            c = openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName(n)); del c\n"      # a custom force with a new random constant is compiled by NVRTC (not read from OpenMM's kernel cache): a driver older than the NVRTC fails only here
    "            ok.append(n)\n"
    "        except Exception as e:\n"
    "            bad[n] = str(e)[:200]\n"
    "print(json.dumps(dict(openmm=openmm.__version__, platforms=names, gpu_platforms=ok, gpu_errors=bad)))\n")


def gpu_ok(env: Optional[dict]) -> bool:
    """a GPU platform of OpenMM that made a context (older probes without the test: CUDA / OpenCL in the list)"""
    env = env or {}
    if "gpu_platforms" in env:
        return bool(env["gpu_platforms"])
    return any(p in (env.get("platforms") or []) for p in ("CUDA", "OpenCL"))


def _can_openmm(py: str) -> Optional[dict]:
    try:
        r = subprocess.run([py, "-c", _PROBE], capture_output=True, text=True, timeout=120)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def environment(refresh: bool = False) -> dict:
    """The Python that runs OpenMM: ``PHEASANT_OPENMM_PYTHON``, this Python, or a known environment. ``ok`` False: the page says what to install."""
    global _ENV
    if _ENV is not None and not refresh:
        return _ENV
    tried = []
    from ... import programs
    own = [sys.executable] if sys.prefix != getattr(sys, "base_prefix", sys.prefix) else []      # Pheasant in its own environment (bin/install.sh) uses its own OpenMM first
    for py in [userdirs.env("PHEASANT_OPENMM_PYTHON")] + own + [programs.find("openmm"), sys.executable] + list(CANDIDATES):      # then the one chosen on the Projects screen
        if not py or not os.path.isfile(py) or py in tried:
            continue
        tried.append(py)
        info = _can_openmm(py)
        if info:
            _ENV = dict(ok=True, python=py, tried=tried, **info)
            return _ENV
    _ENV = dict(ok=False, python=None, tried=tried, install="pip install openmm pdbfixer in a Python environment, then set PHEASANT_OPENMM_PYTHON=/path/to/that/python before starting Pheasant NMR (Pheasant NMR itself needs only numpy and scipy)")
    return _ENV


def cubes(expdir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(paths.out_dir(expdir), "*-3D-*.ucsf")))


def setup(project: str) -> dict:
    from ..service import load_result as csn_result
    from ...autonoe import service as ano
    from ...phaser import list_jobs
    base = ano.list_tables(project)
    have = {j["job"] for j in base["jobs"]}
    extra = []
    for j in list_jobs(project):
        d = os.path.join(project, j["name"])
        if j["name"] not in have and cubes(d):
            extra.append(dict(job=j["name"], title=j.get("title", ""), label=j.get("title", ""), kind=None, ndim=3, n_peaks=0, cube=True))
    for j in base["jobs"]:
        j["cube"] = bool(cubes(os.path.join(project, j["job"])))
    cs = csn_result(project)
    st = status(project)
    return dict(jobs=base["jobs"] + extra, kinds=base["kinds"], spinweave=base["spinweave"], cnnshift=bool(cs and cs.get("result", {}).get("residues")), environment=environment(),
                pick_presets={k: v["label"] for k, v in PICK_PRESETS.items()}, autopick_modes={k: v["label"] for k, v in AUTOPICK_MODES.items()}, cpus=os.cpu_count() or 1, stages=[dict(key=k, name=n, text=t) for k, n, t in STAGES], size_presets={k: v["label"] for k, v in SIZE_PRESETS.items()}, gpu_ps=list(GPU_PS), ab_ps=list(AB_PS), status=st, runs=list_runs(project))


def pick_job(expdir: str, preset: str, out: str) -> int:
    """CLIP-pick the 3D NOESY cube of a job at a preset (threshold in times the noise, contrast) into a peak table in ``out`` (the project's table is not touched). Returns the number of peaks."""
    from ... import picking
    from ...ucsf import read_ucsf
    p = PICK_PRESETS[preset]
    files = cubes(expdir)
    if not files:
        raise ValueError("job %s has no processed 3D cube (*-3D-*.ucsf): process the NOESY first, or use its saved peak table" % os.path.basename(expdir))
    s = read_ucsf(files[-1])
    r = picking.pick(s.data, s.axes, mult=p["mult"], contrast=p["contrast"], noise=picking.noise_estimate(s.data), max_peaks=30000)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "acqus"), "w").write("##$PULPROG= <x>\n")
    t = pt.new_table(dims=[dict(axis={"1H": "1H", "15N": "15N", "13C": "13C"}.get(a.label, a.label)) for a in s.axes[::-1]])
    for i, q in enumerate(r["peaks"], 1):
        t["peaks"].append(pt.new_peak(i, [float(x) for x in q["pos"][::-1]], height=float(q["height"])))
    pt.FRAME = None
    pt.save(out, t)
    return len(r["peaks"])


def autopick_job(project: str, expdir: str, kind: str, mode: str, out: str) -> str:
    """the autoPilot picking of a job's 3D NOESY (autopick, in its own process) into a peak table in ``out`` (the project's table is not touched); returns the text for
    the run's list"""
    from ... import autopick as AP, peaktable
    from ...autopilot import picking as PK
    files = cubes(expdir)
    if not files:
        raise ValueError("job %s has no processed 3D cube (*-3D-*.ucsf): process the NOESY first, or use its saved peak table" % os.path.basename(expdir))
    roots = AP.hsqc_roots_of(project, kind)
    import numpy as np
    pos, hs, ps, ax, info = PK._decoy_one(files[-1], kind, roots if roots is not None else np.zeros((0, 2)), os.path.join(out, "tmp"), AUTOPICK_MODES[mode]["target"])
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "acqus"), "w").write("##$PULPROG= <x>\n")
    t = peaktable.new_table(os.path.basename(expdir), [dict(axis=lab, sf_mhz=sf) for lab, sf in ax[::-1]], kind + " (" + AUTOPICK_MODES[mode]["label"] + ")")
    t["peaks"] = [peaktable.new_peak(i + 1, p_, height=h, pos_source="picked", origin=dict(kind="autopick", mode=mode, p=round(pr, 3))) for i, (p_, h, pr) in enumerate(zip(pos, hs, ps))]
    peaktable.FRAME = None
    peaktable.save(out, t)
    how = ("contrast %.0f, FDR %.0f %%, %d on HSQC peaks" % (info["contrast"], 100 * info["fdr"], info.get("n_on", 0))) if info.get("method") == "HSQC-root decoys" else \
        "%s (no HSQC-root decoys: no HSQC peak table)" % info.get("method", "")
    return "%s: %d peaks (%s)" % (AUTOPICK_MODES[mode]["label"], len(pos), how)


def check_noematch(project: str, mode: str = "template") -> None:
    """before a run with the NOEmatch consensus: the model, a Python with torch and SpinWeave's HSQC lists are there (a clear message now, not after minutes)"""
    from ...noematch import service as NM
    if mode == "abinitio":
        raise ValueError("the NOEmatch consensus (test) is for the template-based refinement (5a) only")
    if not NM.models():
        raise ValueError("NOEmatch: no model file (NOEmatch*.pt) in " + ", ".join(NM.search_dirs()))
    tp = NM.torch_python()
    if not tp["ok"]:
        raise ValueError(tp["install"])
    NM.hsqc_dirs(project)


def method_of(setup: dict) -> str:
    """5a / 5b; a research run with another engine says so"""
    m = "5b" if setup.get("mode") == "abinitio" else "5a"
    return m + (" Xplor" if "xplor" in str(setup.get("engine", "")).lower() else "") + (" + NOEmatch" if (setup.get("options") or {}).get("noematch") else "")


def list_runs(project: str) -> List[dict]:
    out = []
    for d in sorted(glob.glob(os.path.join(root(project), "run-*")), reverse=True)[:20]:
        try:
            st = json.load(open(os.path.join(d, "status.json")))
        except (OSError, ValueError):
            st = {}
        try:
            sj = json.load(open(os.path.join(d, "setup.json")))
        except (OSError, ValueError):
            sj = {}
        o = sj.get("options") or {}
        alive = st.get("state") not in ("running", "preparing", "starting") or _alive(int(st.get("pid") or 0))
        state = st.get("state", "?") if alive else ("cancelled" if os.path.exists(os.path.join(d, "cancel.flag")) else "error")
        out.append(dict(name=os.path.basename(d), method=method_of(sj), state=state, started=st.get("started", ""), stages=[s["label"] for s in st.get("stages", [])],
                        size="%s / %s conformers%s" % (o.get("nconf", "?"), o.get("nfinal", "?"), ", water" if o.get("water") else "")))
    return out


def _last(project: str) -> Optional[str]:
    runs = sorted(glob.glob(os.path.join(root(project), "run-*")))
    return runs[-1] if runs else None


def _alive(pid: int) -> bool:
    return procutil.alive(pid)                       # os.kill(pid, 0) ENDS the process on Windows


def status(project: str, run: Optional[str] = None) -> Optional[dict]:
    if run and not __import__("re").fullmatch(r"run-[0-9]{8}-[0-9]{6}", run):
        raise ValueError("no such run")
    d = os.path.join(root(project), run) if run else _last(project)
    if not d or not os.path.isfile(os.path.join(d, "status.json")):
        return None
    try:
        st = json.load(open(os.path.join(d, "status.json")))
        setup_ = json.load(open(os.path.join(d, "setup.json")))
    except (OSError, ValueError):
        return None
    if st.get("state") in ("running", "preparing", "starting") and not _alive(int(st.get("pid") or 0)):
        if os.path.exists(os.path.join(d, "cancel.flag")):
            st["state"], st["message"] = "cancelled", "stopped by the user"
        else:
            tail = ""
            try:
                tail = " | " + open(os.path.join(d, "worker.out"), encoding="utf-8", errors="replace").read().strip().splitlines()[-1][:300]
            except (OSError, IndexError):
                pass
            st["state"], st["message"] = "error", "the worker stopped without a result (see log.txt and worker.out in the run folder): " + st.get("message", "") + tail
    o = setup_.get("options") or {}
    nconf, nfin, rounds, nfold, nfc = int(o.get("nconf", 20)), int(o.get("nfinal", 50)), int(o.get("rounds", 5)), int(o.get("nfold", 5)), int(o.get("nfold_conf", 5))
    nw = min(20, nfin) if o.get("water", True) else 0                                           # the conformers of the water refinement: the 20 lowest of Clean
    planned = rounds * nconf + nfin + nfold * nfc + nfin + nw
    done = sum(nconf for s in st.get("stages", []) if s["label"].startswith("T")) + (nfin if any(s["label"] == "A" for s in st.get("stages", [])) else 0) + (nfin if any(s["label"] == "B" for s in st.get("stages", [])) else 0) \
        + (nw if any(s["label"] == "W" for s in st.get("stages", [])) else 0)
    stage = st.get("stage", "") or ""
    pr = st.get("progress") or {}
    cur = int(pr.get("done", 0)) if st.get("state") == "running" else 0
    if stage.startswith("R") or stage in ("A", "B", "W"):
        done += cur
    if stage.startswith("hold-out"):
        k = int(stage.split()[1].split("/")[0])
        done += (k - 1) * nfc + cur
    if stage in ("reverse", "B", "W"):
        done += nfold * nfc
    left = max(planned - done, 0)
    st["planned_conformers"], st["done_conformers"] = planned, (planned if st.get("state") == "done" else min(done, planned))
    per = st.get("last_conformer_s")
    st["eta_s"] = int(left * per / max(1, int(st.get("workers") or 1))) if per and st.get("state") == "running" else None
    st["run"] = os.path.basename(d)
    st["title"] = setup_.get("title", "")
    return st


def protocol_options(device: str, ps, mode: str = "template") -> dict:
    """The options of the length of one conformer: on a GPU ``ps`` (50 or 700, 1400 ps is ``scale`` 1), on the CPU fixed at 20 ps by the worker. ``mode`` ``abinitio`` (step 5b): a stretched chain,
    1000 K in the first phase, 20, 50, 200 or 700 ps, a GPU only."""
    if mode == "abinitio":
        if device == "cpu":
            raise ValueError("ab initio folding (5b) needs a GPU: a stretched chain is folded in 50 to 200 ps per conformer, which is far too slow on a CPU")
        ps = int(ps or 200)
        if ps not in AB_PS:
            raise ValueError("ab initio folding: %s ps" % " or ".join(str(x) for x in AB_PS))
        return dict(scale=ps / 1400.0, start="extended", t_hot=1000.0)
    if device == "cpu":
        return {}
    ps = int(ps or 700)
    if ps not in GPU_PS:
        raise ValueError("protocol on a GPU: %s ps" % " or ".join(str(x) for x in GPU_PS))
    return dict(scale=ps / 1400.0)


def start(project: str, body: dict) -> dict:
    from ...autoassign import service as aas, shifts_io
    from ...autonoe import service as ano
    from ..service import load_result as csn_result
    env = environment()
    if not env["ok"]:
        raise ValueError("OpenMM is not available: " + env["install"])
    cur = status(project)
    if cur and cur.get("state") in ("running", "preparing", "starting"):
        raise ValueError("a calculation is already running in this project (%s): stop it first" % cur["run"])
    st = body.get("structure") or {}
    if not st.get("text"):
        raise ValueError("the template structure is required (PDB / mmCIF)")
    restraints = body.get("restraints") or "autonoe"                      # "given" = the restraint lists of a NEF / NMR-STAR file (given_io.py, given.py), no NOE assignment
    if restraints not in ("autonoe", "given"):
        raise ValueError("restraints: autonoe | given")
    if restraints == "given":
        if not (body.get("given") or {}).get("text"):
            raise ValueError("choose the restraint file (NEF or wwPDB NMR-STAR)")
        body = dict(body, lists=[], noematch=False)                           # the NOESY peaks are not used: nothing is picked or assigned
    elif not body.get("lists"):
        raise ValueError("choose at least one NOESY (15N-NOESY-HSQC or 13C-NOESY-HSQC)")
    source = body.get("source") or "spinweave"
    if source == "spinweave":
        sw = aas.load_result(project)
        if not sw:
            raise ValueError("there is no SpinWeave result in this project: run SpinWeave first, or give a shift table")
        seq, first = sw["inputs"]["sequence"], int(sw["inputs"]["first"])
        assigned = dict(rows=sw["result"]["rows"], sidechain=sw["result"].get("sidechain"), reference_check=sw["result"].get("reference_check"))
        offsets = {x["job"]: x.get("offsets") or {} for x in sw["result"].get("spectra", [])}
        note = "SpinWeave result"
    elif source == "table":
        seq, first = aas.clean_sequence(body.get("sequence", "")), int(body.get("first") or 1)
        shifts, names, notes = shifts_io.read_shifts((body.get("shifts") or {}).get("text", ""))
        assigned, _ = shifts_io.to_result(shifts, names, seq, first)
        offsets, note = None, "shift table"
    else:
        raise ValueError("source: spinweave | table")
    given = None
    if restraints == "given":
        from .given_io import read_given
        gf = body["given"]
        given, gnotes = read_given(gf["text"], seq, first, gf.get("name") or "", gf.get("chain") or None)
        given["notes"] = gnotes
    name = "run-" + time.strftime("%Y%m%d-%H%M%S")
    d = os.path.join(root(project), name)
    os.makedirs(d)
    lists = []
    for u in body["lists"]:
        job, kind, mode = u["job"], u["kind"], u.get("mode") or "table"
        if kind not in ano.NOE_KINDS:
            raise ValueError("kind of %s: %s" % (job, " | ".join(ano.NOE_KINDS)))
        ed = aas._expdir(project, job)
        if kind in ano.KINDS_4D and mode != "table":
            raise ValueError("job %s: a 4D NOESY is used with its saved peak table (pick it in the 4D tab and save the picks)" % job)
        if mode == "table":
            lists.append(dict(job=job, kind=kind, dir=ed, picked="saved peak table"))
        elif mode in AUTOPICK_MODES:
            od = os.path.join(d, "peaks", job)
            lists.append(dict(job=job, kind=kind, dir=od, picked=autopick_job(project, ed, kind, mode, od)))
        else:
            if mode not in PICK_PRESETS:
                raise ValueError("NOESY peaks: table | " + " | ".join(AUTOPICK_MODES) + " (or a fixed preset: " + " | ".join(PICK_PRESETS) + ")")
            n = pick_job(ed, mode, os.path.join(d, "peaks", job))
            lists.append(dict(job=job, kind=kind, dir=os.path.join(d, "peaks", job), picked="%s: %d peaks" % (PICK_PRESETS[mode]["label"], n)))
    size = dict(SIZE_PRESETS[body.get("size") or "standard"])
    size.pop("label")
    mode = body.get("mode") or "template"
    if mode not in ("template", "abinitio"):
        raise ValueError("mode: template (5a) | abinitio (5b)")
    dev0 = body.get("device") or "gpu"
    if dev0 in ("gpu", "cuda") and not gpu_ok(env):
        raise ValueError("OpenMM has no working GPU on this computer (platforms: %s%s): choose the CPU, or run `pheasant repair-gpu` in a terminal (it matches OpenMM's CUDA to the NVIDIA driver)" % (", ".join(env.get("platforms") or []),
                         "; " + "; ".join("%s: %s" % kv for kv in (env.get("gpu_errors") or {}).items()) if env.get("gpu_errors") else ""))
    opts = dict(size, **protocol_options("cpu" if dev0 == "cpu" else "gpu", body.get("ps"), mode))
    if mode == "abinitio":
        opts["seed"] = int(body.get("seed") or 0)
    dev = body.get("device") or "gpu"
    cpus = int(body.get("cpus") or 1)
    if cpus < 1 or cpus > (os.cpu_count() or 1):
        raise ValueError("CPUs: choose 1 to %d" % (os.cpu_count() or 1))
    opts.update(water=bool(body.get("water", dev != "cpu")) and dev != "cpu", water_ps=float(body.get("water_ps") or 20.0), cpus=cpus, rounds=5, nfold=5, remove_min=int(body.get("remove_min") or 2), device=dev, gpu_index=body.get("gpu") or "auto")
    opts["noematch"] = bool(body.get("noematch"))                        # (TEST, off by default): the autoNOE + NOEmatch consensus (consensus.py)
    if opts["noematch"]:
        check_noematch(project, mode)
    opts["stereo_swap"] = False                                          # off; the code stays (stereo.py), not validated
    opts.update(body.get("options") or {})
    if body.get("resume_from"):                                          # go on from the checkpoint before Screen of an earlier run of this project
        rf = os.path.join(root(project), os.path.basename(str(body["resume_from"])))
        if not os.path.isfile(os.path.join(rf, "checkpoint_final.pkl")):
            raise ValueError("%s has no checkpoint before Screen" % os.path.basename(rf))
        opts["resume_from"] = rf
    tors = dict(source="cnnshift" if mode == "abinitio" else (body.get("torsions") or "both"))          # 5b: nothing of the template but the NOE candidates
    cs = csn_result(project)
    if tors["source"] in ("cnnshift", "both") and cs and cs.get("result", {}).get("residues"):
        tors["cnnshift_rows"] = [dict(resnum=r["resnum"], phi_cs=r.get("phi_cs"), psi_cs=r.get("psi_cs"), cs_conf=r.get("cs_conf")) for r in cs["result"]["residues"]]
    setup_ = dict(title=body.get("title") or os.path.basename(project.rstrip("/")), project=project, sequence=seq, first=first, structure=dict(text=st["text"], chain=st.get("chain") or None, name=st.get("name", "")),
                  assigned=assigned, offsets=offsets, lists=lists, torsions=tors, options=opts, note=note, created=time.strftime("%Y-%m-%dT%H:%M:%S"), version=__import__("pheasant_nmr").__version__, mode=mode)
    if given is not None:
        setup_["given"] = given
    with open(os.path.join(d, "setup.json"), "w") as fh:
        json.dump(setup_, fh)
    envv = dict(os.environ, PYTHONPATH=package_root() + os.pathsep + os.environ.get("PYTHONPATH", ""), OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"), PYTHONUTF8="1")
    log = open(os.path.join(d, "worker.out"), "w")
    p = subprocess.Popen([env["python"], "-X", "utf8", "-m", "pheasant_nmr.structure.calc3d.runner", d], stdout=log, stderr=subprocess.STDOUT, env=envv, cwd=d, **procutil.detached())
    import threading
    threading.Thread(target=p.wait, daemon=True).start()                          # collect the worker when it ends (no zombie)
    with open(os.path.join(d, "status.json"), "w") as fh:
        json.dump(dict(state="starting", stage="", message="starting the worker", started=time.strftime("%Y-%m-%dT%H:%M:%S"), stages=[], progress=dict(done=0, total=0), pid=p.pid), fh)
    return status(project)


def stop(project: str, force: bool = False) -> dict:
    """Ask the worker to stop after the conformer it is on (``cancel.flag``); ``force``: end it at once (SIGKILL of its process group; the conformers that are finished stay on disk)."""
    d = _last(project)
    if not d:
        raise ValueError("there is no run")
    open(os.path.join(d, "cancel.flag"), "w").write("stop\n")
    if force:
        try:
            st = json.load(open(os.path.join(d, "status.json")))
            procutil.end_group(int(st.get("pid") or 0), force=True)
        except (OSError, ValueError):
            pass
        return dict(ok=True, forced=True, message="the worker was ended")
    return dict(ok=True, forced=False, message="stopping: a CPU run ends within a few seconds (the conformers that are finished are kept), a GPU run after the conformer it is on (seconds); press Stop again to end it at once")


def parameters(d: str, st: dict) -> List[List[str]]:
    """``[[group, name, value]]``: what a run was given and what the worker made of it (for the page: the parameters of an earlier run); only text, no coordinates."""
    try:
        S = json.load(open(os.path.join(d, "setup.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return []
    o, info, rows = S.get("options") or {}, st.get("info") or {}, []
    add = lambda g, k, v: rows.append([g, k, str(v)]) if v not in (None, "") else None
    add("Run", "started", S.get("created") or st.get("started")); add("Run", "Pheasant NMR version", S.get("version")); add("Run", "title", S.get("title")); add("Run", "time", "%d min" % round((st.get("elapsed_s") or 0) / 60))
    stc = S.get("structure") or {}
    add("Template", "file", stc.get("name")); add("Template", "chain", stc.get("chain") or "first"); add("Template", "residues", info.get("template_residues")); add("Template", "in helices / strands", info.get("template_regular"))
    add("Assigned atoms", "from", S.get("note")); add("Assigned atoms", "sequence", "%s residues, first %s" % (info.get("sequence_length", len(S.get("sequence") or "")), S.get("first")))
    for u in S.get("lists") or []:
        add("NOESY", "job %s (%s)" % (u.get("job"), {"NOESY13C": "13C-NOESY", "NOESY": "15N-NOESY"}.get(u.get("kind"), str(u.get("kind")).replace("NOESY4D_", "4D NOESY "))), u.get("picked"))
    t = S.get("torsions") or {}
    if S.get("given"):                                                   # given restraints: the file and what was read from it, not the torsion source of autoNOE
        add("Restraints", "given restraints", S["given"].get("source"))
        for n_ in S["given"].get("notes") or []:
            add("Restraints", "restraint file", n_)
    add("Restraints", "torsion angles from", "the restraint file" if S.get("given") else {"both": "template and CNNShift", "template": "template", "cnnshift": "CNNShift"}.get(t.get("source"), t.get("source")))
    add("Restraints", "torsion windows (start)", info.get("torsion_windows")); add("Restraints", "torsion windows, how", info.get("torsion_note")); add("Restraints", "H-bonds (start)", info.get("hbonds"))
    ab = o.get("start") == "extended"
    add("Calculation", "step", "5b ab initio folding and refinement" if ab else "5a template-based refinement")
    if ab:
        add("Calculation", "start of every conformer", "a stretched chain with generic rotamers (nothing of the template's coordinates, torsions or H-bonds)"); add("Calculation", "first phase", "%g K" % float(o.get("t_hot", 1000.0)))
        add("Calculation", "H-bonds", "none until the secondary structure of the calculation agrees with the template's (at least %d %% of its helix / strand residues), then the template H-bonds between residues that are regular in both" % round(100 * float(o.get("ss_match", 0.75))))
        add("Calculation", "NOE assignment", "the template proposes the candidates in every round (not the ensemble)"); add("Calculation", "seed", o.get("seed", 0))
    add("Calculation", "device", info.get("device")); add("Calculation", "CPUs / parallel conformers", st.get("workers"))
    add("Calculation", "protocol per conformer", ("%g ps" % st["protocol_ps"]) if st.get("protocol_ps") else (("%g ps (from the size; the GPU protocol)" % (1400.0 * float(o["scale"]))) if o.get("scale") else None))
    add("Calculation", "conformers", "%s per round (5 rounds), %s in Screen and Clean" % (o.get("nconf"), o.get("nfinal")))
    add("Calculation", "hold-out", "%s folds of %s conformers" % (o.get("nfold"), o.get("nfold_conf")))
    add("Calculation", "NOE removed when", "%s of 3 checks fail (violated in %d %% of the conformers)" % (o.get("remove_min", 2), round(100 * float(o.get("flag_frac", 0.3)))))
    add("Calculation", "NOEmatch consensus (test)", "yes: autoNOE with SpinWeave's and with NOEmatch's table; agreeing peaks fixed, partner differences ambiguous, resonance differences set aside (FINAL/noematch_*)" if o.get("noematch") else "no")
    add("Calculation", "stereospecific swap", "CH2 / Gly HA with two shifts, Val / Leu methyls: both members in T1-T2, checked after T2-T5, fixed after Screen" if o.get("stereo_swap") else "no (SpinWeave's names)")
    add("Calculation", "water refinement", ("yes, %s ps, %s" % (o.get("water_ps", 20), str(o.get("water_model", "opc")).upper())) if o.get("water") else "no")
    return rows


def result(project: str, run: Optional[str] = None) -> Optional[dict]:
    st = status(project, run)
    if not st:
        return None
    d = os.path.join(root(project), st["run"])
    rd = lambda n: open(os.path.join(d, n), encoding="utf-8", errors="replace").read() if os.path.isfile(os.path.join(d, n)) else ""
    fs = os.path.join(d, "FINAL", "summary.json")
    try:
        cy = json.loads(rd("cyana_table.json") or "[]")
    except ValueError:
        cy = []
    noe_kinds, noe_round = None, None                                      # the NOE assignment of the run itself, by experiment (4D included), from its last round
    for k in range(9, 0, -1):
        f = os.path.join(d, "R%d" % k, "proj", "PheasantNMR", "autonoe.json")
        if os.path.isfile(f):
            try:
                bk = json.load(open(f))["result"]["summary"]["by_kind"]
                noe_kinds = {kk: dict(peaks=v.get("peaks"), tested=v.get("tested"), assigned=v.get("assigned"), success=v.get("success"), rho=v.get("rho")) for kk, v in bk.items()}
                noe_round = "T%d" % k
            except (OSError, ValueError, KeyError):
                pass
            break
    try:
        stereo = json.load(open(os.path.join(d, "FINAL", "stereo_decisions.json")))
    except (OSError, ValueError):
        stereo = None
    return dict(status=st, params=parameters(d, st), stereo=stereo, cyana=rd("cyana_table.txt"), cyana_rows=cy, noe_by_kind=noe_kinds, noe_round=noe_round, steps=rd("steps.tsv"), log=rd("log.txt")[-6000:], final=json.load(open(fs)) if os.path.isfile(fs) else None,
                files=sorted(os.path.relpath(f, d) for f in glob.glob(os.path.join(d, "downloads", "*")) + glob.glob(os.path.join(d, "restraints", "*"))))


def stereo_apply(project: str, run: Optional[str] = None, relabel: bool = True) -> dict:
    """The user's confirmation of the stereospecific decisions of a run (options.stereo_swap): the project's SpinWeave side-chain rows are swapped where the run says
    ``swapped`` and every decided pair is marked stereospecific (``stereo`` = 1); the SpinWeave labels of the peak tables are written again from it (``autoassign.service.writeback``,
    preserve: your own labels are kept). Only pairs whose SpinWeave shifts are still the ones the run used are changed. The SpinWeave result is copied first
    (``autoassign.before-stereo-<run>.json``). Never run without the user's confirmation."""
    from . import stereo as ST
    from ...autoassign import service as aas
    st = status(project, run)
    if not st:
        raise ValueError("there is no run")
    d = os.path.join(root(project), st["run"])
    f = os.path.join(d, "FINAL", "stereo_decisions.json")
    if not os.path.isfile(f):
        raise ValueError("this run has no stereospecific decisions (it ran without the stereospecific swap, or it did not reach Screen)")
    dec = json.load(open(f))
    if dec.get("applied"):
        raise ValueError("the decisions of this run were applied already (%s)" % dec.get("applied_at", ""))
    setup = json.load(open(os.path.join(d, "setup.json")))
    if setup.get("note") != "SpinWeave result":
        raise ValueError("this run used a shift table, not the SpinWeave result: change the shift table yourself (the decisions are in FINAL/stereo_decisions.csv)")
    sw = aas.load_result(project)
    if not sw:
        raise ValueError("there is no SpinWeave result in this project")
    used = {(int(x["residue"]), x["carbon"]): x for x in ((setup.get("assigned") or {}).get("sidechain") or {}).get("rows", [])}
    now = (sw["result"].get("sidechain") or {}).get("rows", [])
    same = lambda x: (lambda u: u is not None and u.get("H") == x.get("H") and u.get("C") == x.get("C"))(used.get((int(x["residue"]), x["carbon"])))
    rows, changed = [], []
    by = {}
    for x in now:
        by.setdefault((int(x["residue"]), x["carbon"]), []).append(x)
    for r in dec.get("rows") or []:
        cs = [r["carbon"]] if r["kind"] == "CH2" else list(ST.METHYLS.get(r["aa"], (None, None, None, None))[2:])
        lst = [x for c in cs for x in by.get((int(r["residue"]), c), [])]
        if r["kind"] == "CH2":                                            # the two protons of one carbon: compare their H values as a set
            u = sorted(round(float(v), 4) for v in str(r.get("shifts") or "").split("/") if v)
            ok = len(lst) == 2 and sorted(round(float(x["H"]), 3) for x in lst if x.get("H") is not None) == [round(v, 3) for v in u]
        else:
            ok = len(lst) == 2 and all(same(x) for x in lst)
        (rows if ok else changed).append(r)
    bk = os.path.join(os.path.dirname(aas.result_path(project)), "autoassign.before-stereo-%s.json" % st["run"])
    if not os.path.isfile(bk):
        shutil.copy2(aas.result_path(project), bk)
    n = ST.apply_to_result(sw["result"], rows)
    with open(aas.result_path(project) + ".tmp", "w") as fh:
        json.dump(sw, fh)
    os.replace(aas.result_path(project) + ".tmp", aas.result_path(project))
    wb = None
    if relabel:
        try:
            wb = aas.writeback(project, dict(mode="preserve"))
        except Exception as e:
            wb = dict(error=str(e))
    dec.update(applied=True, applied_at=time.strftime("%Y-%m-%dT%H:%M:%S"), applied_counts=n, not_applied=["%s%d %s" % (r["aa"], r["residue"], r["carbon"]) for r in changed], backup=os.path.basename(bk))
    json.dump(dec, open(f, "w"), indent=1)
    return dict(counts=n, not_applied=dec["not_applied"], backup=bk, writeback=wb and {k: wb.get(k) for k in ("labelled", "preserved", "replaced", "error") if k in wb})


def file(project: str, name: str, run: Optional[str] = None):
    """(text, filename) of a text file inside the run folder (no path leaves the folder; only small text outputs)."""
    st = status(project, run)
    if not st:
        raise ValueError("there is no run")
    d = os.path.realpath(os.path.join(root(project), st["run"]))
    p = os.path.realpath(os.path.join(d, name))
    if not p.startswith(d + os.sep) or not os.path.isfile(p) or os.path.splitext(p)[1] not in (".pdb", ".txt", ".tsv", ".csv", ".json", ".nef", ".upl", ".tbl", ".str", ".cif", ".md", ".html"):
        raise ValueError("no such file in the run")
    if os.path.getsize(p) > 60 * 2 ** 20:
        raise ValueError("file too large")
    return open(p, encoding="utf-8", errors="replace").read(), os.path.basename(p)
