"""The worker of the 3D structure calculation (runs in its own process: ``python -m pheasant_nmr.structure.calc3d.runner RUN_DIR``; needs OpenMM). Everything it needs is in ``RUN_DIR/setup.json``; it writes

  status.json                 state, stage, progress (live), messages, one summary per finished stage
  R<r>/ ... FINAL/ ...        per stage: restraint table (noe_table.csv), distances of every conformer (dist.npz), conformers (npz), ``ensemble_lowest10.pdb`` (for a quick look), ``summary.json``
  cyana_table.txt, steps.tsv  the CYANA-style table and the step-by-step numbers
  downloads/<step>-all.pdb, downloads/<step>-select_ensemble.pdb   the conformers of every step (anchor, backbone ... screen, clean, water)

Stages: rounds R1 ... R5 (tiers T1 ... T5, ``nconf`` conformers each, flat 1.8 - 6.0 A bounds, a new assignment from the ensemble of the round before), then FINAL: intensity classes, run A (all NOEs,
``nfinal`` conformers), evidence per NOE (violation in A; hold-out folds; re-assignment from A), the NOEs with at least ``remove_min`` of the 3 flags are not restrained, run B (``nfinal`` conformers).
The template is the only reference: TM-score and RMSDs are against it."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import shutil
import signal
import sys
import time
import traceback
from typing import Dict, List

import numpy as np

from . import engine, geometry, noe as N, report, rmsd as RM, stereo as STEREO
from .stages import label as SL

ROUND_TIERS = [1, 2, 3, 4, 5]



# ---- conformers are independent: they are annealed in parallel by worker processes (every worker has its own copy of the model)
_W = {}


def _init_worker(cfg):
    from . import engine as E
    _W["M"] = E.Model(cfg["text"], cfg["chain"], cfg["seq"], cfg["first"], cfg["device"], cfg["threads"], cfg.get("disulfides"))
    _W["cfg"] = cfg


def anneal_safe(M, x0, use, seed, scale, k_cold, t_hot, min_pre, min_final, log=None, restart=None):
    """``M.anneal`` that survives a conformer that blows up (NaN coordinates, mostly at a high first-phase temperature): the same conformer is tried again with another random seed (up to 3 times, the later ones
    with a first phase at 70 % and 50 % of the temperature, never below 300 K); ``restart(attempt)`` gives another start (a new stretched chain) for the later attempts."""
    last = None
    for att in range(4):
        th = max(t_hot * (1.0, 1.0, 0.7, 0.5)[att], min(t_hot, 300.0))
        try:
            x_start = restart(att) if (restart is not None and att >= 1) else x0                # a stretched chain can start with an atomic overlap that no seed repairs: from the second attempt on another start
            x, e = M.anneal(x_start, use, seed + 100003 * att, scale, k_cold=k_cold, T_hot=th, min_pre=min_pre, min_final=min_final)
            if np.isfinite(x).all() and np.isfinite(e):
                return x, e
            last = FloatingPointError("coordinates are not finite")
        except Exception as ex:                                              # openmm.OpenMMException: Particle coordinate is NaN
            last = ex
        if log:
            log("a conformer diverged (%s): again with another seed%s" % (str(last)[:60], "" if att < 1 else " and a lower temperature"))
    raise last


def _anneal_task(a):
    k, x0, R, tors, use, seed, scale, k_cold, min_pre, min_final, t_hot = a
    M = _W["M"]
    M.R, M.tors = R, tors
    t = time.time()
    x, e = anneal_safe(M, x0, use, seed, scale, k_cold, t_hot, min_pre, min_final)
    return k, x, e, time.time() - t




def protocol(cpu: bool, o: dict) -> dict:
    """The length of the annealing of one conformer: the GPU runs ``scale`` of the size preset (0.5 = 700 ps: 50 000 steps at 300 K and 300 000 while the temperature falls and the restraints grow, 2 fs); the CPU runs
    ``cpu_ps`` (default 20 ps) with shorter minimisations (300 + 600 iterations instead of 1000 + 3000), because a CPU thread does 5.6 steps/s and 200 iterations take 96 s (ubiquitin, ff19SB + GBn2)."""
    t_hot = float(o.get("t_hot", 300.0))                    # temperature of the first phase (K); 300: a refinement of the template, 500 - 1000: a simulated annealing in Cartesian coordinates
    if cpu and not o.get("keep_protocol"):
        ps = float(o.get("cpu_ps", 20.0))
        return dict(scale=500.0 * ps / 700000.0, min_pre=int(o.get("cpu_min_pre", 300)), min_final=int(o.get("cpu_min_final", 600)), ps=ps, t_hot=t_hot)
    sc = float(o["scale"])
    return dict(scale=sc, min_pre=int(o.get("min_pre", 1000)), min_final=int(o.get("min_final", 3000)), ps=1400.0 * sc, t_hot=t_hot)



def kill_pool(pool) -> None:
    """End a ProcessPoolExecutor at once: its worker processes are killed (a conformer on a CPU takes tens of minutes, the Stop of the page must not wait for it); the conformers that are finished are on disk."""
    try:
        for p in list(getattr(pool, "_processes", {}).values()):
            try:
                p.kill()                                     # SIGKILL on POSIX, TerminateProcess on Windows (signal.SIGKILL does not exist there)
            except (OSError, AttributeError):
                pass
        pool.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass


class Cancelled(Exception):
    pass


class Run:
    def __init__(self, run_dir: str):
        self.dir = os.path.abspath(run_dir)
        self.s = json.load(open(os.path.join(self.dir, "setup.json")))
        self.o = dict(nconf=50, nfinal=100, rounds=5, scale=0.5, remove_min=2, flag_frac=0.30, nfold=5, nfold_conf=10, device="auto", min_p=0.5, k_cold=5000.0, cpus=1, gpu_workers=1, water=True, water_ps=20.0, water_model="opc", stereo_swap=False)
        self.o.update(self.s.get("options") or {})
        self.st = dict(state="starting", stage="", message="", started=time.strftime("%Y-%m-%dT%H:%M:%S"), stages=[], progress=dict(done=0, total=0), pid=os.getpid())
        self.t0 = time.time()
        self.cyana: List[dict] = []
        self.steps: List[dict] = []
        self.given = None                                               # given restraints (given.py), setup["given"]
        self.cons = None                                                # (TEST): the autoNOE + NOEmatch consensus (consensus.py), options.noematch
        self.stereo = None                                              # the stereospecific swap (stereo.py) is OFF: three validations failed; options.stereo_swap = True for research

    # ---- bookkeeping
    def save_status(self, **kw):
        self.st.update(kw)
        self.st["elapsed_s"] = round(time.time() - self.t0)
        p = os.path.join(self.dir, "status.json")
        with open(p + ".tmp", "w") as fh:
            json.dump(self.st, fh)
        os.replace(p + ".tmp", p)

    def log(self, *a):
        msg = " ".join(str(x) for x in a)
        with open(os.path.join(self.dir, "log.txt"), "a", encoding="utf-8") as fh:
            fh.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), msg))
        self.save_status(message=msg)

    def get_pool(self):
        if getattr(self, "pool", None) is None:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            s = self.s["structure"]
            cfg = dict(text=s["text"], chain=s.get("chain") or None, seq=self.s["sequence"], first=int(self.s["first"]), device=self.o.get("device"), threads=1 if self.M.platform_name == "CPU" else None,
                       disulfides=self.s.get("disulfides"))
            self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker, initargs=(cfg,))
        return self.pool

    def close_pool(self):
        if getattr(self, "pool", None) is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None

    def cancelled(self) -> bool:
        return os.path.exists(os.path.join(self.dir, "cancel.flag"))

    def check_cancel(self):
        if os.path.exists(os.path.join(self.dir, "cancel.flag")):
            raise Cancelled()

    # ---- the assignment of the NOESY peaks from a template (text of a structure or an ensemble PDB)
    # ---- option start = extended: the template only proposes NOE assignments; every conformer starts from a stretched chain with generic rotamers
    def restart_fn(self, k: int, seed: int):
        """another stretched chain for the later attempts of a conformer that diverges (only with ``start = extended``)."""
        if not getattr(self, "free", False):
            return None
        return lambda att: self.M.extended(np.random.default_rng(900001 + 1000 * k + 17 * seed + 7919 * int(self.o.get("seed", 0)) + att), jitter=float(self.o.get("start_jitter", 25.0)))

    def ext_starts(self, n: int) -> List[np.ndarray]:
        if getattr(self, "_ext", None) is None or len(self._ext) < n:
            sd0 = int(self.o.get("seed", 0))
            self._ext = [self.M.extended(np.random.default_rng(100000 * sd0 + 17 * k + 3), jitter=float(self.o.get("start_jitter", 25.0))) for k in range(n)]
        return self._ext[:n]

    def ss_match(self, X: np.ndarray, E: np.ndarray, ss_template: dict):
        """Does the secondary structure of the lowest-energy conformer agree with the template's? (fraction of the template's helix / strand residues of the core in the same class, DSSP of the conformer;
        ``ens``: the class of every residue of the conformer)"""
        from .. import dssp
        import io
        buf = io.StringIO()
        self.M.write(X[int(np.argmin(E))][None], buf)
        r = dssp.assign(buf.getvalue(), None)
        ens = {n: c for n, c in zip(r["nums"], r["ss3"])}
        reg = [n for n in self.core if ss_template.get(n) in ("H", "E")]
        frac = float(np.mean([ens.get(n) == ss_template[n] for n in reg])) if reg else 0.0
        return frac, ens

    def assign(self, template_text: str, chain, work: str, min_p: float):
        if self.given is not None:                                       # given restraints: no assignment, the same list in every round and in Screen
            return dict(result=dict(peaks=copy.deepcopy(self.given.peaks)))
        res = self._assign(template_text, chain, work, min_p)
        if self.cons is not None and not work.rstrip("/").endswith("proj_rev"):    # the re-assignment check of Screen stays as without NOEmatch
            res = self.cons.compare(res, template_text, chain, work, min_p)
        return res

    def _windows(self) -> dict:
        """the heavy-atom window of every NOESY job of the project (the work folder has only tables): autoNOE unfolds a narrower one (folding.py)"""
        if getattr(self, "_win", None) is None:
            from ...autonoe import service as an
            from ...autoassign import service as aas
            self._win = {}
            for u in self.s.get("lists") or []:
                try:
                    self._win[u["job"]] = an._window_of(aas._expdir(self.s.get("project") or "", u["job"]), u["kind"])
                except Exception:
                    self._win[u["job"]] = None
        return self._win

    def _assign(self, template_text: str, chain, work: str, min_p: float, assigned: dict = None):
        from ... import peaktable as pt
        from ...autonoe import service as an
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        for u in self.s["lists"]:
            t = pt.load(u["dir"])
            if not t or not t.get("peaks"):
                raise ValueError("job %s has no peaks" % u["job"])
            d = os.path.join(work, u["job"])
            os.makedirs(d)
            open(os.path.join(d, "acqus"), "w").write("##$PULPROG= <x>\n")
            pt.FRAME = None
            pt.save(d, t)
        res = an.run_with(work, seq=self.s["sequence"], first=int(self.s["first"]), result_like=assigned or self.s["assigned"], offsets_by_job=self.s.get("offsets"),
                          lists=[dict(job=u["job"], kind=u["kind"]) for u in self.s["lists"]], structure=dict(text=template_text, chain=chain, name="t.pdb", source="template"),
                          options=dict(min_p=min_p, stereo_free=self.stereo is not None), source_note="3D structure", prior=self.prior, windows=self._windows())
        ff = float(self.o.get("free_frac") or 0.0)
        if ff > 0:                                                       # research: a common set of test peaks, never restrained (the same peaks in every run of a comparison)
            salt = str(self.o.get("free_salt", "free"))
            for p in res["result"]["peaks"]:
                if int(hashlib.md5(("%s|%s:%s" % (salt, p["job"], p["id"])).encode()).hexdigest(), 16) % 1000 < 1000 * ff:
                    p["free"] = True
                    if p["state"] == "assigned":
                        p["state"] = "filtered"
        return res

    # ---- conformers
    def refine(self, out: str, restraints, unrestrained: set, hb: dict, tors: List[dict], nconf: int, starts: List[np.ndarray], seed: int, label: str):
        M = self.M
        os.makedirs(out, exist_ok=True)
        M.R = list(restraints) + geometry.hbond_restraints(M.names, hb)
        M.tors = geometry.torsion_restraints(M.names, tors)
        n_noe = len(restraints)
        use = np.ones(len(M.R), bool)
        for i, r in enumerate(M.R[:n_noe]):
            if r.id in unrestrained:
                use[i] = False
        done = {}
        for k in range(nconf):
            fn = os.path.join(out, "conf_%02d.npz" % k)
            if os.path.exists(fn):
                z = np.load(fn)
                done[k] = (z["x"], float(z["e"]))
        todo = [k for k in range(nconf) if k not in done]
        self.save_status(progress=dict(done=len(done), total=nconf, label=label))
        sd = lambda k: 1000 + k + 100 * seed + 7919 * int(self.o.get("seed", 0))
        if todo and self.workers <= 1 and self.M.platform_name != "CPU":
            for k in todo:
                self.check_cancel()
                t = time.time()
                x, e = anneal_safe(M, starts[k % len(starts)], use, sd(k), self.prot["scale"], self.o["k_cold"], self.prot["t_hot"], self.prot["min_pre"], self.prot["min_final"], self.log, self.restart_fn(k, seed))
                np.savez(os.path.join(out, "conf_%02d.npz" % k), x=x, e=e)
                done[k] = (x, e)
                self.st["last_conformer_s"] = round(time.time() - t, 1)
                self.save_status(progress=dict(done=len(done), total=nconf, label=label))
        elif todo:
            from concurrent.futures import wait, FIRST_COMPLETED
            pool = self.get_pool()
            pending = {pool.submit(_anneal_task, (k, starts[k % len(starts)], M.R, M.tors, use, sd(k), self.prot["scale"], self.o["k_cold"], self.prot["min_pre"], self.prot["min_final"], self.prot["t_hot"])) for k in todo}
            try:
                while pending:
                    fin_, pending = wait(pending, timeout=2.0, return_when=FIRST_COMPLETED)
                    for f in fin_:
                        k, x, e, dt = f.result()
                        np.savez(os.path.join(out, "conf_%02d.npz" % k), x=x, e=e)
                        done[k] = (x, e)
                        self.st["last_conformer_s"] = round(dt, 1)
                        self.save_status(progress=dict(done=len(done), total=nconf, label=label))
                    if self.cancelled():                                  # the Stop of the page: at once, not after the conformers that are running
                        kill_pool(pool)
                        self.pool = None
                        raise Cancelled()
            except BaseException:
                for f in pending:
                    f.cancel()
                raise
        X = [done[k][0] for k in range(nconf)]
        E = [done[k][1] for k in range(nconf)]
        X, E = np.array(X), np.array(E)
        D = np.array([[N.effective_distance(x[None], r.a, r.b) for r in M.R[:n_noe]] for x in X])
        np.savez(os.path.join(out, "dist.npz"), d=D, ids=np.array([r.id for r in M.R[:n_noe]]), upper=np.array([r.upper for r in M.R[:n_noe]]), lower=np.array([r.lower for r in M.R[:n_noe]]),
                 restrained=use[:n_noe], energy=E)
        return X, E, D, use[:n_noe]

    def aligned(self, X: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """the conformers superposed on ``ref`` (CA of the core residues) for display and files."""
        ca = [self.M.names[(r, "CA")] for r in self.core]
        out = []
        for x in X:
            pc, qc = x[ca].mean(0), ref[ca].mean(0)
            u, s, vt = np.linalg.svd((x[ca] - pc).T @ (ref[ca] - qc))
            out.append((x - pc) @ (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt) + qc)
        return np.array(out)

    def write_downloads(self, key: str, X: np.ndarray, E: np.ndarray):
        """``downloads/<step>-all.pdb`` (every conformer of the step, by energy, superposed on the lowest) and ``downloads/<step>-select_ensemble.pdb`` (the selected ensemble: the 10 lowest-energy conformers of a round,
        the 20 lowest of Screen and Clean, all of Water)."""
        from .stages import pdb_names
        os.makedirs(os.path.join(self.dir, "downloads"), exist_ok=True)
        allf, selname = pdb_names(key)
        self.write_ensemble(X, E, os.path.join(self.dir, "downloads", allf), len(E))
        self.write_ensemble(X, E, os.path.join(self.dir, "downloads", selname), 10 if key.startswith("T") else 20)

    def write_ensemble(self, X: np.ndarray, E: np.ndarray, path: str, n: int):
        o = np.argsort(E)[:n]
        with open(path, "w") as fh:
            fh.write("REMARK  %d lowest-energy conformers of %d, superposed on the lowest; energies (kJ/mol): %s\n" % (len(o), len(E), " ".join("%.0f" % E[i] for i in o)))
            self.M.write(self.aligned(X[o], X[o[0]]), fh)
        return [int(i) for i in o]

    # ---- shape against the template
    def evaluate(self, X: np.ndarray, E: np.ndarray, full: bool = False) -> dict:
        ca = [self.M.names[(r, "CA")] for r in self.core]
        Xc = X[:, ca]
        Y = self.Xref[0][ca]
        tm = np.array([N.tm_score(x, Y) for x in Xc])
        cf = np.array([N.contact_f1(x, Y) for x in Xc])
        rm = np.array([N.rmsd(x, Y) for x in Xc])
        o = np.argsort(E)[:10]
        pw = [N.rmsd(Xc[i], Xc[j]) for a, i in enumerate(o) for j in o[a + 1:]]
        out = dict(tm_top10=float(tm[o].mean()), tm_best=float(tm.max()), tm_lowestE=float(tm[o[0]]), rmsd_top10=float(rm[o].mean()), rmsd_best=float(rm.min()), rmsd_lowestE=float(rm[o[0]]),
                   contactF1_top10=float(cf[o].mean()), pairwise_top10=float(np.mean(pw)) if pw else 0.0, energy_mean=float(E.mean()), energy_min=float(E.min()), n_core=len(self.core), n_conformers=int(len(E)))
        if full:
            o20 = [int(i) for i in np.argsort(E)[:20]]
            d = lambda x: self.atom_dict(x)
            ref = d(self.Xref[0])
            P = [d(X[i]) for i in o20]
            su = lambda a, b: RM.suite(a, b, self.ssr, self.core)
            out["vs_template_lowest20"] = RM.summarize([su(p, ref) for p in P])
            out["ensemble_vs_lowest_energy"] = RM.summarize([su(p, P[0]) for p in P[1:]])
            out["ensemble_all_pairs"] = RM.summarize([su(P[i], P[j]) for i in range(len(P)) for j in range(i + 1, len(P))])
            out["tm_lowest20"] = float(tm[o20].mean())
            out["rmsd_lowest20"] = float(rm[o20].mean())
        return out

    def atom_dict(self, x):
        return {(self.M.number[a.residue.index], a.name): x[a.index] for a in self.M.atoms}

    def rmsd_to_mean(self, X, E):
        o = np.argsort(E)[:20]
        bb = [self.M.names[(r, a)] for r in self.core for a in ("N", "CA", "C") if (r, a) in self.M.names]
        hv = [a.index for a in self.M.atoms if self.M.number[a.residue.index] in set(self.core) and a.element.symbol != "H"]
        P = X[o]
        ref = P[0].copy()
        for _ in range(5):
            al = []
            for x in P:
                pc, qc = x[bb].mean(0), ref[bb].mean(0)
                u, s, vt = np.linalg.svd((x[bb] - pc).T @ (ref[bb] - qc))
                al.append((x - pc) @ (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt) + qc)
            al = np.array(al)
            ref = al.mean(0)
        f = lambda idx: float(np.mean([np.sqrt(((a[idx] - ref[idx]) ** 2).sum(1).mean()) for a in al]))
        return f(bb), f(hv)

    # ---- the per-NOE table of a stage
    def table(self, info: dict, D: np.ndarray, ids: List[str], upper: np.ndarray, use: np.ndarray, bounds: dict = None, Kget=None) -> List[dict]:
        rows = []
        lower = np.full(len(ids), 1.8)
        for j, rid in enumerate(ids):
            d = info.get(rid)
            if not d:
                continue
            p = d["p"]
            c = p["candidates"][0]
            dd = D[:, j]
            viol = np.maximum(np.maximum(dd - upper[j], lower[j] - dd), 0)
            ens = float(np.mean(dd ** -6.0) ** (-1 / 6))
            K = Kget(d) if Kget else None
            ss = lambda r: self.ssl.get(r, "T" if r < self.core[0] or r > self.core[-1] else "L")
            rows.append(dict(id=rid, kind=d["kind"], strip_res=p["strip"][0], strip_site=p["strip"][1], strip_src=p.get("strip_src", "assigned"), strip_type=d["stype"], strip_ss=ss(p["strip"][0]), partner_res=c["res"], partner_site=c["site"], partner_src=c.get("src", "assigned" if c.get("assigned") else "predicted"),
                             partner_type=d["ptype"], partner_ss=ss(c["res"]), pair_ss="".join(sorted(ss(p["strip"][0]) + ss(c["res"]))), sep=abs(p["strip"][0] - c["res"]), p=round(p["p"], 3),
                             n_cand=sum(1 for q in p["candidates"] if q["p"] >= 0.05), tier=p.get("tier", ""), I_rel=d["irel"] if d["irel"] else "", K=K if K else "",
                             r_int=(K / d["irel"]) ** (1 / 6) if K and d["irel"] else "", klass=bounds[rid][2] if bounds and rid in bounds else "", upper=float(upper[j]), r_tmpl=round(d["r_tmpl"], 3),
                             r_ref=round(d["r_ref"], 3), r_ens=round(ens, 3), d_median=round(float(np.median(dd)), 3), frac_viol=round(float(np.mean(viol > 0.5)), 3),
                             ens_viol=round(float(max(ens - upper[j], lower[j] - ens, 0.0)), 3), restrained=int(use[j])))
        return rows

    def stats(self, rows: List[dict]) -> dict:
        out = {}
        for tag, sel in (("all", lambda r: True), ("15N", lambda r: r["kind"] == "15N"), ("13C", lambda r: r["kind"] == "13C")):
            R = [r for r in rows if sel(r)]
            out["n_" + tag] = len(R)
            if R:
                out["viol05_" + tag] = float(np.mean([r["frac_viol"] for r in R]))
                out["flag30_" + tag] = float(np.mean([r["frac_viol"] >= 0.3 for r in R]))
                out["ensviol05_" + tag] = float(np.mean([r["ens_viol"] > 0.5 for r in R]))
                out["acc5_ref_" + tag] = float(np.mean([r["r_ref"] <= 5.0 for r in R]))
                out["acc6p5_ref_" + tag] = float(np.mean([r["r_ref"] <= 6.5 for r in R]))
        return out

    def write_table(self, path: str, rows: List[dict]):
        if not rows:
            return
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)

    def tf_and_rmsd(self, X, E, D, use):
        o = np.argsort(E)[:20]
        up = self.cur_upper
        ex = np.maximum(D[o][:, use] - up[use], 0.0)
        bb, hv = self.rmsd_to_mean(X, E)
        return dict(tf=float((ex ** 2).sum(1).mean()), rmsd_bb=bb, rmsd_hv=hv)

    def finish_stage(self, label: str, d: str, info_rows, X, E, extra: dict, allpeaks, removed=frozenset(), use=None, D=None, hb=None, tors=None, released=None):
        rows = info_rows
        self.write_table(os.path.join(d, "noe_table.csv"), rows)
        cc = report.cycle_counts(label, allpeaks, rows, set(removed))
        cc.update(self.tf_and_rmsd(X, E, D, use))
        cc.update(geometry.restraint_stats(self.M.names, X, E, hb, tors))           # torsion windows and H-bonds of the step, and their violations
        if released:
            cc.update(tor_rel=int(released.get("torsions", 0)), hb_rel=int(released.get("hbonds", 0)))
        self.cyana.append(cc)
        open(os.path.join(self.dir, "cyana_table.txt"), "w", encoding="utf-8").write(report.format_table(self.cyana, "CYANA-style summary (%s)" % self.s.get("title", "")))
        json.dump(self.cyana, open(os.path.join(self.dir, "cyana_table.json"), "w"), indent=1)
        ens = self.write_ensemble(X, E, os.path.join(d, "ensemble_lowest10.pdb"), 10)
        self.write_downloads(label, X, E)
        used_rows = [x for x in rows if x["restrained"]]                   # the statistics are those of the NOEs that were used; the NOEs that Clean left out are reported on their own
        gone = [x for x in rows if not x["restrained"]]
        summ = dict(stage=label, **extra, **self.stats(used_rows), n_removed=len(gone), viol05_removed=(float(np.mean([x["frac_viol"] for x in gone])) if gone else None))
        json.dump(summ, open(os.path.join(d, "summary.json"), "w"), indent=1)
        self.st["stages"].append(dict(label=label, ensemble="%s/ensemble_lowest10.pdb" % os.path.relpath(d, self.dir), tm=summ.get("tm_top10"), rmsd=summ.get("rmsd_top10"), viol=summ.get("viol05_all"),
                                      n_restraints=len(rows), energy_min=summ.get("energy_min"), n_all=int(len(E)), n_select=int(min(len(E), 10 if label.startswith("T") else 20)), n_view=int(len(ens))))
        self.save_status()
        self.steps.append(summ)
        cols = ["stage", "n_all", "n_removed", "viol05_removed", "viol05_15N", "viol05_13C", "flag30_15N", "flag30_13C", "acc6p5_ref_15N", "acc6p5_ref_13C", "tm_top10", "tm_best", "rmsd_top10", "rmsd_best", "contactF1_top10", "pairwise_top10",
                "energy_min", "hbond_dropped", "hbond_added", "torsion_widened", "torsion_removed"]
        with open(os.path.join(self.dir, "steps.tsv"), "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for s in self.steps:
                fh.write("\t".join("" if s.get(c) is None else ("%.4g" % s[c] if isinstance(s[c], float) else str(s[c])) for c in cols) + "\n")
        return ens

    # ---- the run
    def run(self):
        s, o = self.s, self.o
        seq, first = s["sequence"], int(s["first"])
        st = s["structure"]
        self.save_status(state="preparing", stage="template", message="preparing the template (hydrogens, force field)")
        self.M = engine.Model(st["text"], st.get("chain") or None, seq, first, o.get("device"), int(o.get("cpus", 1)) if str(o.get("device") or "").lower() == "cpu" else None,
                              s.get("disulfides"))
        M = self.M
        if s.get("disulfides") is not None:
            self.log("disulfide bonds: %s (given with the setup, not taken from the template)" % (", ".join("%s-%s" % tuple(b) for b in s["disulfides"]) or "none"))
        cpu = M.platform_name == "CPU"
        self.workers = max(1, int(o.get("cpus", 1)) if cpu else int(o.get("gpu_workers", 1)))
        self.st["workers"] = self.workers
        self.prot = protocol(cpu, o)
        self.st["protocol_ps"] = self.prot["ps"]
        self.st["protocol_t_hot"] = self.prot["t_hot"]
        self.log("protocol: %g ps per conformer (%s), first phase at %g K%s" % (self.prot["ps"], "CPU" if cpu else "GPU", self.prot["t_hot"], ", minimisation %d + %d iterations" % (self.prot["min_pre"], self.prot["min_final"]) if cpu else ""))
        if cpu:
            M.threads = 1 if self.workers > 1 else max(1, int(o.get("cpus", 1)))
        self.Xref = M.start_xyz()[None]
        ss = geometry.template_ss(st["text"], st.get("chain") or None, M.pdb_to_seq)
        ss_eval = ss
        ref = s.get("reference")                                    # a test with a damaged template: the results are compared with the structure that it was made from
        if ref and ref.get("text"):
            Mr = engine.Model(ref["text"], ref.get("chain") or None, seq, first, "cpu", 1, s.get("disulfides"))
            if len(Mr.atoms) != len(M.atoms):
                raise ValueError("the reference has %d atoms, the template %d: they must have the same residues" % (len(Mr.atoms), len(M.atoms)))
            self.Xref = Mr.start_xyz()[None]
            ss_eval = geometry.template_ss(ref["text"], ref.get("chain") or None, Mr.pdb_to_seq)
            self.log("the results are compared with the reference structure %s, not with the template" % ref.get("name", ""))
        self.ssl = ss_eval
        res = sorted({k[0] for k in M.names})
        self.core = [r for r in res if res[0] + 3 <= r <= res[-1] - 3 and (r, "CA") in M.names] or res
        self.ssr = [r for r in self.core if ss_eval.get(r) in ("H", "E")] or self.core
        self.free = (o.get("start") == "extended")
        if self.free:                                         # the template proposes NOE assignments only: torsions from the shifts (CNNShift) alone, no H-bonds until the secondary structure of the calculation agrees with the template's
            tors, tnote = geometry.torsion_windows("cnnshift", M.names, M.start_xyz(), ss, (s.get("torsions") or {}).get("cnnshift_rows"), fallback=False)
            hb_template = geometry.template_hbonds(M.names, M.start_xyz(), ss)
            hb = dict(accepted=[])
            self.log("start from a stretched chain with generic rotamers: no coordinate, torsion, H-bond or secondary structure of the template is used (template H-bonds %d wait for the agreement of the secondary structure)" % len(hb_template["accepted"]))
        else:
            tors, tnote = geometry.torsion_windows((s.get("torsions") or {}).get("source", "both"), M.names, M.start_xyz(), ss, (s.get("torsions") or {}).get("cnnshift_rows"))
            hb = geometry.template_hbonds(M.names, M.start_xyz(), ss)
        if s.get("given"):                                                # given restraints: the authors' phi / psi and H-bonds only (no CNNShift windows, no template H-bonds)
            from .given import Given
            self.given = Given(self, s["given"])
            tors, tnote = self.given.tors, "given phi / psi restraints (%d residues)" % len(self.given.tors)
            hb = dict(accepted=[])
            hb_template = dict(accepted=[])
        if not self.free and len(hb["accepted"]) < geometry.HB_FLOOR and self.given is None:
            self.log("only %d H-bonds in the regular structure of the template" % len(hb["accepted"]))
        self.log("template: %d residues, %d in helices / strands; torsion windows: %s; H-bonds %d; device %s" % (len(res), sum(1 for v in ss.values() if v in "HE"), tnote, len(hb["accepted"]), M.platform_name))
        self.st["info"] = dict(device=M.platform_name, template_residues=len(res), template_regular=sum(1 for v in ss.values() if v in "HE"), torsion_windows=len(tors), torsion_note=tnote, hbonds=len(hb["accepted"]),
                               sequence_length=len(seq), first_residue=first)
        S = M.sites()
        self.prior = None
        try:
            from ...autoassign import service as aas, template as T
            kind = "nmr" if len(T.parse(st["text"], st.get("chain") or None)[0]) > 1 else "crystal"
            self.prior, _ = aas.side_chain_prior(s.get("project") or "", dict(predictor=dict(type="structure", text=st["text"], chain=st.get("chain") or None, source=kind, name=st.get("name", ""))), seq, first)
        except Exception as e:
            self.log("shifts of the unassigned protons: typical shifts (%s)" % str(e)[:80])
        if o.get("noematch"):                                             # (TEST): NOEmatch assigns the roots itself; autoNOE runs with both tables and compares per peak
            from .consensus import Consensus
            self.cons = Consensus(self)
            self.cons.setup()
            tbl = self.cons.table_for_run()
            if tbl is not None:                                          # modes replace / merge: autoNOE uses that table, no per-peak comparison
                self.s["assigned"] = tbl
                self.st["noematch"]["table_used"] = self.cons.mode
                self.cons = None
        if o.get("stereo_swap"):
            self.stereo = STEREO.Stereo(M, s["assigned"], seq, first, self.log, apply_in_rounds=bool(o.get("stereo_rounds", True)))
        text, chain, prev, X_tmpl = st["text"], st.get("chain") or None, None, M.start_xyz()[None]
        starts = self.ext_starts(max(int(o["nconf"]), int(o["nfinal"]))) if self.free else [M.start_xyz()]
        hb_on = not self.free
        nconf = int(o["nconf"])
        res_from = (s.get("options") or {}).get("resume_from")            # an earlier run of the same setup whose rounds are done (its checkpoint before Screen)
        if res_from:
            ck = os.path.join(res_from, "checkpoint_final.pkl")
            if not os.path.isfile(ck):
                raise ValueError("no checkpoint before Screen in %s (only runs started with 0.7.5 have one)" % res_from)
            from ... import safeload
            with open(ck, "rb") as fh_:
                C_ = safeload.load_pickle(fh_)             # plain data and numpy arrays only: a checkpoint of somebody else's project cannot run code
            for k in range(1, int(o["rounds"]) + 1):                          # the rounds of the earlier run, as they were
                src_ = os.path.join(res_from, "R%d" % k)
                if os.path.isdir(src_) and not os.path.exists(os.path.join(self.dir, "R%d" % k)):
                    shutil.copytree(src_, os.path.join(self.dir, "R%d" % k), symlinks=True)
            try:
                self.st["stages"] = [x for x in json.load(open(os.path.join(res_from, "status.json"))).get("stages", []) if str(x.get("label", "")).startswith("T")]
            except (OSError, ValueError):
                pass
            self.log("resumed from %s: rounds T1-T%d taken from it, Screen / Clean / Water run again" % (res_from, int(o["rounds"])))
            if self.stereo is not None:
                self.stereo.load(C_.get("stereo"))
            if self.cons is not None:
                self.cons.load(C_.get("noematch"))
            last_d = os.path.join(self.dir, os.path.basename(C_["rd"]))
            self.final(last_d, C_["peaks_state"], C_["minp"], C_["hb"], C_["tors"], C_["X5"], starts, S)
            return
        for r in range(1, int(o["rounds"]) + 1):
            tmax = ROUND_TIERS[min(r, len(ROUND_TIERS)) - 1]
            minp = 0.3 if tmax == 5 else float(o["min_p"])
            d = os.path.join(self.dir, "R%d" % r)
            os.makedirs(d, exist_ok=True)
            t0 = time.time()
            self.save_status(state="running", stage="R%d" % r, stage_label=SL("T%d" % r), message="%s: assigning the NOE peaks from %s" % (SL("T%d" % r), "the template" if (r == 1 or self.free) else "the ensemble of the round before"))
            resu = self.assign(text, chain, d + "/proj", minp)
            allp = resu["result"]["peaks"]
            P = [p for p in allp if p["state"] == "assigned" and p["p"] >= minp and p.get("candidates")]
            for p in P:
                p["tier"] = p.get("tier_fixed") or N.tier(p, seq, first)
            use_p = [p for p in P if p["tier"] <= tmax]
            ids_use = {(p["job"], p["id"]) for p in use_p}
            peaks_state = copy.deepcopy(allp)
            for p in peaks_state:
                if p["state"] == "assigned" and (p["job"], p["id"]) not in ids_use:
                    p["state"] = "filtered"
            info = N.peak_info(S, M.resname, use_p, X_tmpl, self.Xref, allp)
            Rs, rinfo = N.build_restraints(S, [p for p in use_p if "%s:%s" % (p["job"], p["id"]) in info], self.given.bounds if self.given is not None else None)
            self.log("%s: %d peaks assigned, %d used (%d 15N / %d 13C), %d restraints, H-bonds %d, torsion windows %d" % (SL("T%d" % r), len(P), len(use_p),
                     sum(v["kind"] == "15N" for v in info.values()), sum(v["kind"] == "13C" for v in info.values()), len(Rs), len(hb["accepted"]), len(tors)))
            Ruse = Rs
            if self.stereo is not None:                                  # (stereo swap, off by default): the prochiral pairs as the stereo state says (T1, T2: both members)
                self.stereo.set_peaks(allp)
                Ruse = self.stereo.apply(Rs)
            X, E, D, use = self.refine(d + "/refine", Ruse, set(), hb, tors, nconf, starts, r, SL("T%d" % r))
            if self.stereo is not None and "T%d" % r in STEREO.CHECK_ROUNDS:
                self.stereo.decide(Rs, X, "T%d" % r)
                json.dump(self.stereo.dump(), open(os.path.join(d, "stereo_state.json"), "w"), indent=1)
            ids = [x.id for x in Rs]
            self.cur_upper = np.array([x.upper for x in Rs])
            rows = self.table(info, D, ids, self.cur_upper, use)
            ev = self.evaluate(X, E)
            hb_used, tors_used = hb, tors
            hb, tors, upd = geometry.update_restraints(M.names, X, hb, tors) if self.given is None else (hb, tors, {})
            if self.free and not hb_on:                          # no H-bond before the secondary structure agrees with the template's (the added ones are discarded)
                frac, ens = self.ss_match(X, E, ss)
                if frac >= float(o.get("ss_match", 0.75)):
                    hb_on = True
                    hb = dict(accepted=[p for p in hb_template["accepted"] if ens.get(p[0]) in ("H", "E") and ens.get(p[1]) in ("H", "E")])
                    self.log("%s: the secondary structure agrees with the template in %.0f%% of its helix / strand residues: %d template H-bonds are used from now on" % (SL("T%d" % r), 100 * frac, len(hb["accepted"])))
                else:
                    hb = dict(accepted=[])
                    self.log("%s: the secondary structure agrees with the template in %.0f%% of its helix / strand residues (< %.0f%%): no H-bonds yet" % (SL("T%d" % r), 100 * frac, 100 * float(o.get("ss_match", 0.75))))
            self.finish_stage("T%d" % r, d, rows, X, E, dict(ev, tier_max=tmax, peaks_assigned=len(P), used_peaks=len(use_p), seconds=round(time.time() - t0), **upd), peaks_state, use=use, D=D, hb=hb_used, tors=tors_used)
            self.log("%s done: TM to the template %.3f, CA RMSD %.2f A, NOEs violated >0.5 A %.1f%% (15N %.1f, 13C %.1f)" % (SL("T%d" % r), ev["tm_top10"], ev["rmsd_top10"], 100 * self.steps[-1].get("viol05_all", 0),
                     100 * self.steps[-1].get("viol05_15N", 0), 100 * self.steps[-1].get("viol05_13C", 0)))
            with open(os.path.join(d, "ensemble_all.pdb"), "w") as fh:
                M.write(X, fh)
            if not self.free:
                starts = [x for x in X]
                text, chain, X_tmpl = open(os.path.join(d, "ensemble_all.pdb")).read(), "A", X
            else:
                X_last = X                                       # the assignments stay with the template; the calibration of the intensities of Screen uses the ensemble of the last round
            last_d, last_peaks, last_minp = d, peaks_state, minp
        try:                                                             # the state before Screen, so an interrupted run can go on from here (options.resume_from)
            import pickle
            with open(os.path.join(self.dir, "checkpoint_final.pkl"), "wb") as fh:
                pickle.dump(dict(rd=last_d, peaks_state=last_peaks, minp=last_minp, hb=hb, tors=tors, X5=X_last if self.free else X_tmpl,
                                 stereo=self.stereo.dump() if self.stereo is not None else None, noematch=self.cons.dump() if self.cons is not None else None), fh)
        except Exception as e:
            self.log("checkpoint not written: %s" % e)
        self.final(last_d, last_peaks, last_minp, hb, tors, X_last if self.free else X_tmpl, starts, S)

    def final(self, rd, peaks_state, minp, hb, tors, X5, starts, S):
        o, M = self.o, self.M
        seq, first = self.s["sequence"], int(self.s["first"])
        fin = os.path.join(self.dir, "FINAL")
        os.makedirs(fin, exist_ok=True)
        t0 = time.time()
        P = [p for p in peaks_state if p["state"] == "assigned" and p.get("candidates")]
        info = N.peak_info(S, M.resname, P, X5, self.Xref, peaks_state)
        # residues placed by the NOESY rescue of SpinWeave and not yet confirmed (tentative): their NOEs are 1.8-6.0 A and all in hold-out fold 0, so that the structure without them
        # judges them (FINAL/assignment_check.json)
        tent = {int(r["residue"]) for r in (self.s.get("assigned") or {}).get("rows", []) if r.get("tentative") and r.get("N") is not None}
        tent_of = {}
        for rid, d in info.items():
            p_, c_ = d["p"], d["p"]["candidates"][0]
            js = {j for j in ((p_["strip"][0] if p_["kind"] == "NOESY" and p_["strip"][1] == "H" else None), (c_["res"] if c_["site"] == "H" else None)) if j in tent}
            if js:
                d["tentative"] = True
                tent_of[rid] = js
        med, Kget = N.calibrate(info)
        bounds = N.class_bounds(info, Kget)
        if self.given is not None:                                       # the given bounds, not the intensity classes
            bounds = {rid: self.given.bounds.get(rid, b) for rid, b in bounds.items()}
        cnt = {}
        for rid, d in info.items():
            cnt[(d["kind"], bounds[rid][2])] = cnt.get((d["kind"], bounds[rid][2]), 0) + 1
        json.dump({"|".join(k): v for k, v in med.items()}, open(fin + "/K.json", "w"), indent=1)
        self.log("%s: intensity classes: " % SL("A") + "; ".join("%s: " % k + ", ".join("%s %d" % (c, cnt.get((k, c), 0)) for c, _ in N.CLASSES + (("overlap", 6.0), ("tentative", 6.0))) for k in ("15N", "13C"))
                 + " (overlap: the strip overlaps another assigned strip, 1.8-6.0 A)")
        Rs, _ = N.build_restraints(S, [p for p in P if "%s:%s" % (p["job"], p["id"]) in info], bounds)
        ids = [x.id for x in Rs]
        self.cur_upper = np.array([x.upper for x in Rs])
        nfin = int(o["nfinal"])
        # run A: every NOE with its class
        self.save_status(state="running", stage="A", stage_label=SL("A", "all NOEs"), message="%s: %d conformers with all NOEs (intensity classes)" % (SL("A"), nfin))
        RsA = Rs
        if self.stereo is not None:
            self.stereo.set_peaks(P)
            RsA = self.stereo.apply(Rs)
        XA, EA, DA, useA = self.refine(fin + "/A", RsA, set(), hb, tors, nfin, starts, 10, SL("A", "all NOEs"))
        if self.stereo is not None:                                      # the decision of Screen is fixed: Rs changed in place (hold-outs, Clean, restraint files, Water)
            srows = self.stereo.fix(Rs, XA, fin, M.start_xyz()[None])
            c_ = {k: sum(1 for x in srows if x["decision"] == k) for k in ("named", "swapped", "union")}
            self.st["stereo"] = dict(pairs=len(srows), file="FINAL/stereo_decisions.json", applied=False, **c_)
        rowsA = self.table(info, DA, ids, self.cur_upper, useA, bounds, Kget)
        evA = self.evaluate(XA, EA, full=True)
        loA = self.write_ensemble(XA, EA, fin + "/A_lowest20.pdb", 20)
        os.makedirs(fin + "/A_stage", exist_ok=True)
        self.finish_stage("A", fin + "/A_stage", rowsA, XA, EA, dict(evA, seconds=round(time.time() - t0)), peaks_state, use=useA, D=DA, hb=hb, tors=tors)
        # evidence 1 (forward): violation in A
        f1 = {r["id"]: r["frac_viol"] >= o["flag_frac"] for r in rowsA}
        # evidence 2 (forward): hold-out folds, the NOE is not restrained
        nfold = int(o["nfold"])
        fold = {rid: (0 if rid in tent_of else int(hashlib.md5(rid.encode()).hexdigest(), 16) % nfold) for rid in ids}
        hold = {}
        startsA = [XA[i] for i in loA]
        geo = bool(o.get("check_geometry", True))                          # the torsion windows and H-bonds get the same kind of checks as the NOEs (on by default since the ubiquitin test)
        tkey = lambda t: "tor:%d" % t["res"]
        hkey = lambda p_: "hb:%d_%d" % (p_[0], p_[1])
        gfold = lambda k: int(hashlib.md5(k.encode()).hexdigest(), 16) % nfold
        thold, hhold = {}, {}
        for f in range(nfold):
            tors_f = [t for t in tors if not (geo and gfold(tkey(t)) == f)]
            hb_f = dict(accepted=[p_ for p_ in hb["accepted"] if not (geo and gfold(hkey(p_)) == f)])
            self.save_status(stage="hold-out %d/%d" % (f + 1, nfold), stage_label=SL("A", "hold-out %d of %d" % (f + 1, nfold)), message="%s: hold-out fold %d of %d, %d NOEs%s are not restrained" % (SL("A"), f + 1, nfold, sum(1 for v in fold.values() if v == f),
                             (", %d torsion windows and %d H-bonds" % (len(tors) - len(tors_f), len(hb["accepted"]) - len(hb_f["accepted"]))) if geo else ""))
            Xh, Eh, Dh, uh = self.refine(fin + "/H%d" % f, Rs, {rid for rid in ids if fold[rid] == f}, hb_f, tors_f, int(o["nfold_conf"]), starts, 20 + f, SL("A", "hold-out %d of %d" % (f + 1, nfold)))
            for j, rid in enumerate(ids):
                if fold[rid] == f:
                    hold[rid] = float(np.mean(Dh[:, j] - self.cur_upper[j] > 0.5))
            if geo:
                for t in tors:
                    if gfold(tkey(t)) == f:
                        thold[tkey(t)] = float(np.mean(geometry.torsion_dev(M.names, Xh, t)[:, 0] > 20))
                for p_ in hb["accepted"]:
                    h_ = geometry.hbond_dist(M.names, Xh, p_)
                    if gfold(hkey(p_)) == f and h_ is not None:
                        hhold[hkey(p_)] = float(np.mean(h_ > 2.9))
        f2 = {rid: hold.get(rid, 0.0) >= 0.5 for rid in ids}
        # evidence 3 (reverse): assign again from the ensemble of run A
        self.save_status(stage="reverse", stage_label=SL("A", "re-assignment"), message="%s: re-assigning every peak from the ensemble of the lowest 20 conformers" % SL("A"))
        resR = self.assign(open(fin + "/A_lowest20.pdb").read(), "A", fin + "/proj_rev", 0.3)
        newp = {"%s:%s" % (p["job"], p["id"]): p for p in resR["result"]["peaks"]}
        rev = {}
        for rid, d in info.items():
            c0 = d["p"]["candidates"][0]
            q = newp.get(rid)
            same, top, ptop = 0.0, None, 0.0
            if q and q["state"] == "assigned" and q.get("candidates"):
                top, ptop = (q["candidates"][0]["res"], q["candidates"][0]["site"]), q["candidates"][0]["p"]
                same = next((x["p"] for x in q["candidates"] if (x["res"], x["site"]) == (c0["res"], c0["site"])), 0.0)
            rev[rid] = dict(rev_same_top=int(top == (c0["res"], c0["site"])), rev_p_same=float(same), rev_p_top=float(ptop), rev_top=("%s%s" % top) if top else "")
        f3 = {rid: (rev[rid]["rev_same_top"] == 0 or rev[rid]["rev_p_same"] < 0.3) for rid in rev}
        remove = {rid for rid in ids if int(f1.get(rid, False)) + int(f2.get(rid, False)) + int(f3.get(rid, False)) >= int(o["remove_min"])}
        if self.cons is not None:
            remove = self.cons.protect_fixed(remove, ids, fin)
        if self.given is not None:                                       # given restraints: flagged, reported, none left out ("nothing added or deleted")
            self.log("%s: given restraints: %d flagged by at least %d of 3 checks are reported and kept (nothing is left out)" % (SL("A"), len(remove), int(o["remove_min"])))
            remove = set()
        for r in rowsA:
            rid = r["id"]
            r.update(fold=fold[rid], hold_frac=round(hold.get(rid, float("nan")), 3), flag_violation=int(f1[rid]), flag_holdout=int(f2[rid]), flag_reverse=int(f3.get(rid, False)), **rev.get(rid, {}),
                     n_flags=int(f1[rid]) + int(f2[rid]) + int(f3.get(rid, False)), removed=int(rid in remove))
        self.log("%s: three checks per NOE: violation %d, hold-out %d, re-assignment %d flagged; %d of %d NOEs are not used in B (at least %d of 3 flags)" % (SL("A"), sum(f1.values()), sum(f2.values()), sum(f3.values()), len(remove), len(ids), int(o["remove_min"])))
        hbB, torsB, geo_rows = hb, tors, []
        if geo:
            # three checks per torsion window / H-bond: (1) violated in A (window: > 5 deg outside in >= flag_frac of the conformers; a residue held at the edge of its window is not a flag:
            # on ubiquitin that released good strand windows); H-bond: H...O > 2.9 A in >= flag_frac), (2) hold-out (left out in its fold: window > 20 deg outside / H-bond longer
            # in half of the fold's conformers), (3) the residue's assignment is not trusted
            # (probability < 0.1 or no amide shifts in the assignment); left out of B (evaluated, not restrained) with at least remove_min flags
            pres = {int(r_["residue"]): (r_.get("p") if r_.get("N") is not None else (1.0 if r_.get("aa") == "P" else 0.0)) for r_ in (self.s.get("assigned") or {}).get("rows", [])}     # proline: no amide, not a doubt
            lowc = lambda res: pres.get(int(res), 1.0) is not None and (pres.get(int(res), 1.0) or 0.0) < 0.1
            keepT, keepH = [], []
            for t in tors:
                dv = geometry.torsion_dev(M.names, XA, t)
                e1 = bool(np.mean(dv[:, 0] > 5) >= o["flag_frac"])
                e2 = thold.get(tkey(t), 0.0) >= 0.5
                e3 = lowc(t["res"])
                rel = int(e1) + int(e2) + int(e3) >= int(o["remove_min"])
                geo_rows.append(dict(kind="torsion", item="%s %d" % (M.resname.get(t["res"], ""), t["res"]), res=t["res"], window="phi %s psi %s +-%g" % (round(t["phi"]) if "phi" in t else "-", round(t["psi"]) if "psi" in t else "-", t["W"]),
                                     A_frac_outside5=round(float(np.mean(dv[:, 0] > 5)), 3), A_frac_at_edge=round(float(np.mean((dv[:, 0] > 0) | (dv[:, 1] < 5))), 3), hold_frac=round(thold.get(tkey(t), float("nan")), 3),
                                     low_confidence=int(e3), flag_violation=int(e1), flag_holdout=int(e2), released=int(rel)))
                if not rel:
                    keepT.append(t)
            for p_ in hb["accepted"]:
                h_ = geometry.hbond_dist(M.names, XA, p_)
                if h_ is None:
                    keepH.append(p_)
                    continue
                e1 = bool(np.mean(h_ > 2.9) >= o["flag_frac"])
                e2 = hhold.get(hkey(p_), 0.0) >= 0.5
                e3 = lowc(p_[1])
                rel = int(e1) + int(e2) + int(e3) >= int(o["remove_min"])
                geo_rows.append(dict(kind="hbond", item="O %d - HN %d" % (p_[0], p_[1]), res=p_[1], window="H...O 1.7-2.4 A, N...O 2.6-3.4 A", A_frac_outside5=round(float(np.mean(h_ > 2.9)), 3), A_frac_at_edge="",
                                     hold_frac=round(hhold.get(hkey(p_), float("nan")), 3), low_confidence=int(e3), flag_violation=int(e1), flag_holdout=int(e2), released=int(rel)))
                if not rel:
                    keepH.append(p_)
            hbB, torsB = dict(hb, accepted=keepH), keepT
            if self.given is not None:                                   # the given phi / psi windows are all kept
                hbB, torsB = hb, tors
                for g in geo_rows:
                    g["released"] = 0
                self.log("%s: given restraints: the flagged torsion windows and H-bonds are reported and kept" % SL("A"))
            self.log(("%s: three checks per torsion window and H-bond: %d of %d windows and %d of %d H-bonds flagged" + ("" if self.given is not None else " and not used in B") + " (at least %d of 3 flags; FINAL/torsion_hbond_table.csv)") % (
                SL("A"), len(tors) - len(keepT), len(tors), len(hb["accepted"]) - len(keepH), len(hb["accepted"]), int(o["remove_min"])))
        released = dict(torsions=len(tors) - len(torsB), hbonds=len(hb["accepted"]) - len(hbB["accepted"]))
        if self.cons is not None:
            self.cons.resolve_ambiguous(Rs, XA, S, P, fin)
        # run B: the removed NOEs are evaluated but not restrained; starts = the 20 lowest conformers of A
        self.save_status(stage="B", stage_label=SL("B"), message="%s: %d conformers without the %d flagged NOEs" % (SL("B"), nfin, len(remove)))
        XB, EB, DB, useB = self.refine(fin + "/B", Rs, remove, hbB, torsB, nfin, startsA, 12, SL("B"))
        if geo and geo_rows:                                                  # the windows / H-bonds against B (also the ones left out: evaluated, not restrained)
            byk = {(t["res"]): t for t in tors}
            for g in geo_rows:
                if g["kind"] == "torsion":
                    g["B_frac_outside5"] = round(float(np.mean(geometry.torsion_dev(M.names, XB, byk[g["res"]])[:, 0] > 5)), 3)
                else:
                    a_, b_ = [int(v) for v in g["item"].replace("O ", "").replace("HN ", "").split(" - ")]
                    h_ = geometry.hbond_dist(M.names, XB, (a_, b_)); g["B_frac_outside5"] = round(float(np.mean(h_ > 2.9)), 3) if h_ is not None else ""
            cols_ = list(geo_rows[0].keys())
            with open(fin + "/torsion_hbond_table.csv", "w", newline="") as fh:
                import csv as _csv
                w_ = _csv.DictWriter(fh, cols_); w_.writeheader(); w_.writerows(geo_rows)
        rowsB = self.table(info, DB, ids, self.cur_upper, useB, bounds, Kget)
        evB = self.evaluate(XB, EB, full=True)
        byB = {r["id"]: r for r in rowsB}
        for r in rowsA:
            b = byB.get(r["id"])
            r.update(B_frac_viol=b["frac_viol"] if b else "", B_r_ens=b["r_ens"] if b else "", B_restrained=b["restrained"] if b else "")
        self.write_table(fin + "/noe_table.csv", rowsA)
        os.makedirs(fin + "/B_stage", exist_ok=True)
        self.finish_stage("B", fin + "/B_stage", rowsB, XB, EB, dict(evB, seconds=round(time.time() - t0), removed=len(remove)), peaks_state, removed=remove, use=useB, D=DB, hb=hbB, tors=torsB, released=released)
        kept = [r for r in rowsB if r["restrained"]]
        rem = [r for r in rowsB if not r["restrained"]]
        json.dump(dict(n_noe=len(ids), classes={"%s:%s" % k: v for k, v in cnt.items()}, flagged=dict(violation=sum(f1.values()), holdout=sum(f2.values()), reverse=sum(f3.values())), removed=len(remove),
                       A=dict(evaluation=evA, **self.stats(rowsA)), B=dict(evaluation=evB, kept=self.stats(kept), removed=self.stats(rem) if rem else {}), remove_min=int(o["remove_min"])), open(fin + "/summary.json", "w"), indent=1)
        # the NOE restraint tables: every NOE with its intensity class (screen) and the NOEs that were used (clean), in NEF, CYANA and XPLOR-NIH format
        from . import export
        atom_of = lambda i: (M.number[M.atoms[i].residue.index], M.atoms[i].residue.name, M.atoms[i].name)
        title = self.s.get("title", "")
        export.write_all(os.path.join(self.dir, "restraints"), "noe_screen", Rs, atom_of, seq, first, "%s, all NOEs with their intensity class" % title)
        export.write_all(os.path.join(self.dir, "restraints"), "noe_clean", [x for x in Rs if x.id not in remove], atom_of, seq, first, "%s, the NOEs used in Clean" % title)
        export.write_final(os.path.join(self.dir, "restraints"), [x for x in Rs if x.id not in remove], atom_of, seq, first, M.resname, hbB, torsB, "%s, final restraints" % title)
        self.log("%s: the restraint tables (NOEs, H-bonds, phi / psi windows; NEF, CYANA, XPLOR-NIH) are in restraints/" % SL("B"))
        # ---- W: direct refinement in explicit water (no annealing) of the selected conformers of Clean
        evW = None
        if o.get("water", True) and M.platform_name != "CPU":
            evW = self.water(Rs, remove, hbB, torsB, XB, EB, info, ids, bounds, Kget, peaks_state, fin, t0, released=released)
        elif o.get("water", True):
            self.log("%s: skipped, the refinement in water needs a GPU" % SL("W"))
        if evW is not None:
            summ = json.load(open(fin + "/summary.json"))
            summ["W"] = evW
            json.dump(summ, open(fin + "/summary.json", "w"), indent=1)
        if self.cons is not None:
            self.cons.revisit(fin)
        if tent:
            self.check_assignments(tent, tent_of, hold, ids, fin, "water-select_ensemble.pdb" if evW is not None else "clean-select_ensemble.pdb")
        self.log("%s: finished, the selected conformers are in downloads/%s" % (SL("W" if evW is not None else "B"), "water-select_ensemble.pdb" if evW is not None else "clean-select_ensemble.pdb"))
        self.save_status(state="done", stage="done")

    def check_assignments(self, tent, tent_of, hold, ids, fin, ens_name):
        """The structure check of the residues SpinWeave placed with the NOESY rescue (``autoassign.rescue.confirm``): FINAL/assignment_check.json, read by the next SpinWeave run."""
        from ...autoassign import rescue as RS, service as aas
        from ... import peaktable as pt
        try:
            kept = {}
            for rid, js in tent_of.items():
                if rid in hold:
                    for j in js:
                        kept.setdefault(j, []).append(hold[rid] < 0.5)
            holdout = {j: float(np.mean(v)) for j, v in kept.items() if v}
            arr = {}
            for u in self.s["lists"]:
                t = pt.load(u["dir"])
                if t and t.get("peaks"):
                    pl = aas.table_to_peaklist(t, u["kind"])
                    fr = ("HNOE", "N", "H") if u["kind"] == "NOESY" else ("HNOE", "CALI", "H")
                    arr[u["kind"]] = pl.xyz[:, [pl.axis(f) for f in fr]]
            if "NOESY" not in arr:
                self.log("assignment check: no 15N-NOESY table, not done")
                return
            a = self.s.get("assigned") or {}
            rows = [dict(residue=int(r["residue"]), N=r["N"], H=r["H"]) for r in a.get("rows", []) if r.get("N") is not None and ((r.get("p") or 0) >= 0.9 or r.get("tentative"))]
            text = open(os.path.join(self.dir, "downloads", ens_name)).read()
            res = RS.confirm(self.s["sequence"], int(self.s["first"]), rows, (a.get("sidechain") or {}).get("rows", []), text, arr["NOESY"], arr.get("NOESY13C"), sorted(tent), holdout)
            json.dump(dict(format="pheasant-assignment-check", version=1, run=os.path.basename(self.dir), ensemble=ens_name, created=time.strftime("%Y-%m-%dT%H:%M:%S"), residues=res),
                      open(os.path.join(fin, "assignment_check.json"), "w"), indent=1)
            seq, first = self.s["sequence"], int(self.s["first"])
            lab = lambda v: ", ".join("%s%d" % (x["aa"], x["residue"]) for x in res if x["verdict"] == v) or "none"
            self.log("assignment check of the %d residue(s) placed by the NOESY rescue (ensemble %s): confirmed %s; rejected %s; undecided %s (FINAL/assignment_check.json; the next SpinWeave run uses it)" % (
                len(res), ens_name, lab("confirmed"), lab("rejected"), lab("undecided")))
        except Exception as e:                                  # the check must not fail the run
            self.log("assignment check failed: %s" % e)

    def water(self, Rs, remove, hb, tors, XB, EB, info, ids, bounds, Kget, peaks_state, fin, t0, released=None):
        """Step W: the 20 lowest-energy conformers of Clean, each refined in a box of water without annealing (see ``engine.Model.refine_water``) with the NOEs that Clean used."""
        M, o = self.M, self.o
        n = min(20, len(EB))
        sel = [int(i) for i in np.argsort(EB)[:n]]
        M.R = list(Rs) + geometry.hbond_restraints(M.names, hb)
        M.tors = geometry.torsion_restraints(M.names, tors)
        use = np.ones(len(M.R), bool)
        for i, r_ in enumerate(M.R[:len(Rs)]):
            if r_.id in remove:
                use[i] = False
        os.makedirs(fin + "/W", exist_ok=True)
        self.save_status(state="running", stage="W", stage_label=SL("W"), message="%s: %d conformers, each in a box of water (%s, %g ps, no annealing)" % (SL("W"), n, o.get("water_model", "opc").upper(), float(o.get("water_ps", 20.0))), progress=dict(done=0, total=n, label=SL("W")))
        XW, EW = [], []
        for k, i in enumerate(sel):
            self.check_cancel()
            fn = os.path.join(fin, "W", "conf_%02d.npz" % k)
            if os.path.exists(fn):
                z = np.load(fn)
                x, e = z["x"], float(z["e"])
            else:
                t = time.time()
                x, e = M.refine_water(XB[i], use, 300 + k, ps=float(o.get("water_ps", 20.0)), k=float(o["k_cold"]), water=o.get("water_model", "opc"))
                np.savez(fn, x=x, e=e)
                self.st["last_conformer_s"] = round(time.time() - t, 1)
            XW.append(x)
            EW.append(e)
            self.save_status(progress=dict(done=k + 1, total=n, label=SL("W")))
        XW, EW = np.array(XW), np.array(EW)
        n_noe = len(Rs)
        DW = np.array([[N.effective_distance(x[None], r_.a, r_.b) for r_ in M.R[:n_noe]] for x in XW])
        np.savez(os.path.join(fin, "W", "dist.npz"), d=DW, ids=np.array([r_.id for r_ in M.R[:n_noe]]), upper=np.array([r_.upper for r_ in M.R[:n_noe]]), restrained=use[:n_noe], energy=EW)
        self.cur_upper = np.array([r_.upper for r_ in Rs])
        rowsW = self.table(info, DW, ids, self.cur_upper, use[:n_noe], bounds, Kget)
        evW = self.evaluate(XW, EW, full=True)
        os.makedirs(fin + "/W_stage", exist_ok=True)
        self.finish_stage("W", fin + "/W_stage", rowsW, XW, EW, dict(evW, seconds=round(time.time() - t0), removed=len(remove)), peaks_state, removed=remove, use=use[:n_noe], D=DW, hb=hb, tors=tors, released=released)
        kept = [r_ for r_ in rowsW if r_["restrained"]]
        return dict(evaluation=evW, kept=self.stats(kept), water_model=o.get("water_model", "opc"), ps=float(o.get("water_ps", 20.0)))


def reserve_gpu(r):
    """Wait in the GPU queue (``gpu_queue.py``) when this run uses a GPU, take a card and let this process (and the workers it starts) see only that card.
    Returns the slot (release it at the end) or None: a run on the CPU, a computer without an NVIDIA GPU (OpenCL etc. as before), or ``device`` not asking for a GPU.
    The page keeps showing the run as running; the message says that it waits, for which card, and behind how many jobs. ``gpu_index`` of the options: ``auto`` or a card."""
    from ... import gpu_queue
    if str(r.o.get("device", "auto")).lower() in ("cpu",) or not gpu_queue.list_gpus():
        return None

    def waiting(info):
        h = ", ".join("%s %s on GPU %s" % (x["kind"], x["label"], x["gpu"]) for x in info["holders"]) or "another job"
        r.save_status(state="running", stage="queue", message="waiting for a GPU (%s: %d job%s ahead; busy with %s)" % ("card " + str(info["gpu"][0]) if len(info["gpu"]) == 1 else "any card",
                                                                                                                         info["ahead"], "" if info["ahead"] == 1 else "s", h))
    try:
        slot = gpu_queue.acquire("structure", os.path.basename(r.dir), device=r.o.get("gpu_index", "auto"), on_wait=waiting, poll=2.0, cancel=r.cancelled)
    except InterruptedError:                                                    # the user stopped the run while it waited
        raise Cancelled()
    os.environ.update(slot.env())
    r.log("GPU %s reserved for this run" % slot.index)
    return slot


def main(argv=None):
    run_dir = (argv or sys.argv[1:])[0]
    r = Run(run_dir)
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(Cancelled()))
    slot = None
    try:
        try:
            slot = reserve_gpu(r)
            r.run()
        finally:
            r.close_pool()
            if slot is not None:
                slot.release()
    except Cancelled:
        r.save_status(state="cancelled", message="stopped by the user")
    except BaseException as e:                                       # the page shows the message; the traceback is in log.txt
        with open(os.path.join(run_dir, "log.txt"), "a", encoding="utf-8") as fh:
            fh.write(traceback.format_exc())
        r.save_status(state="error", message="%s: %s" % (type(e).__name__, e))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
