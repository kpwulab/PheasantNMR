"""autoPilot (design in docs/AUTOPILOT.md): runs the existing steps one after another without a person, with a gate (a success check) after every step.

The results go to their usual places in the project: the job's UCSF and autoProcess record, the job's peak table, the project's SpinWeave result, autoNOE result and a
new 5a run. What would be replaced is kept first, once per run: ``peaks.before-autopilot-<run>.json`` in the job, ``autoassign.before-autopilot-<run>.json`` /
``autonoe.before-autopilot-<run>.json`` in the project (a UCSF is replaced as the autoProcess button does). The run's own record lives in
``<project>/PheasantNMR/autopilot/run-<date>-<time>/``: ``setup.json``, ``state.json`` (checking / needs_choice / running / hold / done / stopped / error, the findings,
the steps with their verdicts, the backups made) and ``log.txt``.

Gates give pass / warn / hold. A hold stops the run (state kept; the page shows a message on every page of the project); the user resumes (``retry`` the step, or
``continue`` anyway, recorded) or stops it. A spectrum that fails while no later step of the chosen level needs it is dropped with a warning; one that is needed holds
the run, unless a backup (a nearly identical duplicate) replaces it. Thresholds marked (T) are trial values.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import traceback
from typing import Dict, List, Optional

FOLDER = "autopilot"
LEVELS = ("a", "b", "c", "d", "e", "f")
LEVEL_NAMES = dict(a="processing", b="+ automatic peak picking", c="+ backbone assignment", d="+ side-chain assignment", e="+ CNNShift and NOE assignment", f="+ structure (5a)")
STEPS = (("process", "a", "Processing"), ("pick", "b", "Peak picking and calibration"), ("backbone", "c", "Backbone (SpinWeave)"),
         ("sidechain", "d", "Side chains (SpinWeave + S2CS)"), ("cnnshift", "e", "CNNShift (torsions from the shifts)"), ("noe", "e", "NOE assignment (autoNOE)"),
         ("structure", "f", "Structure (5a)"))                         # CNNShift before autoNOE
GATES = dict(                                                  # (T): trial values
    te_diff=2.0,                                               # K from the reference 15N-HSQC: not used without the user's confirmation (T)
    te_same=1.0,                                               # K: "same conditions" for duplicates (T)
    ident=0.90,                                                # share of the smaller list's peaks found in the larger: nearly identical duplicates (T)
    hsqc_hold=(0.7, None), hsqc_warn=(0.85, 1.5),              # amides found / expected: hold below 0.7, warn outside 0.85-1.5 (T)
    cal_min=10, cal_h=0.05, cal_x=0.5,                         # calibration: matched peaks needed; offsets that warn (ppm) (T)
    backbone_complete=90.0,                                    # below the backbone % but the SpinWeave backbone completeness above this: kept
    backbone=85.0, backbone_p=0.9,                             # % of the counted residues with p >= backbone_p (85 % is the low bound - 90 % was too strict: 3 missing in the middle + 2 at the ends of 70-80 residues; below 85 % something is wrong with the data or its handling)
    side=60.0,                                                 # % of the aliphatic side-chain atoms confident (author: 65 % first; 60 % on with one retry) (T)
    noe_hold=5.0, noe_warn=10.0, lr_hold=1.0,                  # NOEs per residue, long-range NOEs per residue (T)
    cnn_min=0.5,                                               # share of the counted residues with a CNNShift torsion: fewer warns (T)
    precision=3.0)                                             # A, the ensemble's backbone precision of the ordered core (author: 3 A first) (T)
STRUCTURE_PS = 200                                             # author 5a, 200 ps
STRUCTURE_SIZE = "standard"                                    # 20 per round T1-T5, 50 in Screen and Clean (autoPilot standard; full is for manual runs)
METHODS = dict(refine="OpenMM refinement", abinitio="OpenMM ab initio")      # the structure methods (5a, 5b on the pages; author: say the names; no Xplor-NIH)
BACKBONE_KINDS = ("HNCA", "HNcoCA", "CBCANH", "CBCAcoNH", "HNCO", "HNcaCO", "HNCANNH", "HNCACBi")
CA_KINDS = ("HNCA", "HNcoCA", "CBCANH", "CBCAcoNH")
SIDE_KINDS = ("HCCHTOCSY", "CCHTOCSY", "CcoNH", "HcoNH", "HBHAcoNH", "HBHANH", "TOCSY", "HCCHCOSY")
NOE_KINDS = ("NOESY", "NOESY13C", "NOESY4D_CN", "NOESY4D_CC", "NOESY4D_NN")
ARO_KINDS = ("AROHD", "AROHE", "HSQCARO", "NOESY13CARO")
THREE_15N = BACKBONE_KINDS + ("CcoNH", "HcoNH", "HBHAcoNH", "HBHANH", "TOCSY", "NOESY")      # the 3D whose roots are the 15N-HSQC peaks
THREE_13C = ("HCCHTOCSY", "CCHTOCSY", "HCCHCOSY", "NOESY13C", "SMNOESY")                     # ... the 13C-HSQC peaks # the aromatic ring 2D (autoassign/aromatic.py), used with the side chains
TWICE_OK = ("HNCANNH",)                                        # SpinWeave takes two HNN tables (different delays)

_LOCK = threading.Lock()
_LIVE: Dict[str, dict] = {}                                    # run folder -> dict(thread, cancel)


# ------------------------------------------------------------------------------------------------------------------------------ files
# the side-chain retry ladder after the standard picking, stopped at the first step that passes the gate: (name, picking level, 13C-HSQC rule)
SIDE_LADDER = (("the weak 13C-HSQC rule", "standard", "weak"), ("weak signals (13C-HSQC rule + FDR: HN relay 5 %, TOCSY / NOESY 20 %)", "weak", "weak"))


def root(project: str) -> str:
    from .. import paths
    return os.path.join(paths.out_dir(project), FOLDER)


def _run_dir(project: str, run: Optional[str] = None) -> Optional[str]:
    r = root(project)
    if run:
        d = os.path.join(r, os.path.basename(run))
        return d if os.path.isdir(d) else None
    runs = sorted(x for x in (os.listdir(r) if os.path.isdir(r) else []) if x.startswith("run-"))
    return os.path.join(r, runs[-1]) if runs else None


def _read(d: str, name: str, default=None):
    try:
        with open(os.path.join(d, name)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write(d: str, name: str, doc) -> None:
    tmp = os.path.join(d, name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1, default=str)
    os.replace(tmp, os.path.join(d, name))


def _log(d: str, text: str) -> None:
    with open(os.path.join(d, "log.txt"), "a") as fh:
        fh.write(time.strftime("%H:%M:%S ") + text + "\n")


# ------------------------------------------------------------------------------------------------------------------------------ what the project offers
def _acq(expdir: str) -> dict:
    from ..bruker import read_jcamp
    out = dict(te=None, sfo1=None, pulprog="", date=None, nuclei=[])
    try:
        a = read_jcamp(os.path.join(expdir, "acqus"))
        out.update(te=float(a["TE"]) if a.get("TE") else None, sfo1=float(a.get("SFO1") or 0) or None, pulprog=str(a.get("PULPROG", "")).strip("<>"),
                   date=int(a.get("DATE") or 0) or None, nuclei=[str(a.get("NUC1", "")).strip("<>")])
        for fn in ("acqu2s", "acqu3s", "acqu4s"):
            f = os.path.join(expdir, fn)
            if os.path.isfile(f):
                out["nuclei"].append(str(read_jcamp(f).get("NUC1", "")).strip("<>"))
        from .. import smnoesy                                           # a part of an SM-NOESY: the raw acqus say 1H / 13C / 1H for both parts; the 15N part's
        if smnoesy.part_of(expdir) == "15N":                             # indirect heavy axis is 15N (ICV68-combined B-32N)
            out["nuclei"] = ["1H", "15N", "1H"]
    except Exception:
        pass
    return out


def _ucsf_of(expdir: str) -> Optional[str]:
    import glob
    fs = sorted(glob.glob(os.path.join(expdir, "PheasantNMR", "*.ucsf")))
    pref = [f for f in fs if re.search(r"-(3D|4D)-PheasantNMR\.ucsf$", f)] or [f for f in fs if re.search(r"-PheasantNMR\.ucsf$", f) and not re.search(r"-p\d\d-", f)]
    return (pref or fs or [None])[0]


def _n_peaks(expdir: str) -> int:
    from .. import peaktable
    try:
        return len((peaktable.load(expdir) or {}).get("peaks") or [])
    except (OSError, ValueError):
        return 0


def guess_4d_kind(expdir: str) -> Optional[str]:
    """the kind of a 4D NOESY job: from its saved peak table (the axes), else from the pulse program (hsqcnoesyhsqc nn / cn / cc gp4d; ICV68 B-12 / B-13:
    a 4D without a table was not typed, so autoPilot never ticked it). An NC 4D (source 15N, detected 13C) has no kind of its own."""
    from .. import peaktable
    from ..autonoe import service as ano
    try:
        k = ano.guess_4d(expdir, peaktable.load(expdir) or {})
        if k:
            return k
    except Exception:
        pass
    pp = (_acq(expdir).get("pulprog") or "").lower()
    for pat, k in (("nngp4d", "NOESY4D_NN"), ("cngp4d", "NOESY4D_CN"), ("ccgp4d", "NOESY4D_CC")):
        if pat in pp:
            return k
    return None


def setup_info(project: str) -> dict:
    """the start page: the project's sequence and template (project settings), every job with its type, nuclei, temperature, whether a processed spectrum and a peak table
    exist; the levels; the earlier runs"""
    from .. import exptype, projects
    from ..phaser import list_jobs
    from ..autoassign import service as aas
    from ..autonoe import service as ano
    st = projects.get_settings(project) if project else dict(sequence="", first=1, template=None)
    jobs = []
    for j in list_jobs(project):
        d = os.path.join(project, j["name"])
        try:
            c = exptype.classify(d)
        except Exception:
            c = {}
        label = c.get("label") or j.get("title") or ""
        a = _acq(d)
        ndim = len([n for n in a["nuclei"] if n])
        kp, kn = aas.kind_of_job(d, known=True)
        kind = aas.saved_kind(d) or (kp if kn else aas.guess_kind(label, ndim))
        if c.get("kind") in ("empty",):                                  # no data: not typed, not ticked
            kind = None
        if not kind and ndim == 4:
            kind = guess_4d_kind(d)
        try:                                                             # the whole SM-NOESY is one row (kind SMNOESY);
            from .. import smnoesy                                       # its 13C / 15N parts are made from it after processing (smnoesy.refresh) and not listed
            if smnoesy.part_of(d) and smnoesy.is_sm(os.path.join(project, j["name"][:-1])):
                continue
            if smnoesy.is_sm(d):
                kind, label = "SMNOESY", "3D SM-NOESY"
        except Exception:
            pass
        u = _ucsf_of(d)
        jobs.append(dict(job=j["name"], label=label, kind=kind, ndim=ndim, nuclei=a["nuclei"], te=a["te"], sfo1=a["sfo1"], pulprog=a["pulprog"],
                         has_ucsf=bool(u), ucsf=os.path.basename(u) if u else None, n_peaks=_n_peaks(d), title=j.get("title", "")))
    from ..autoassign.model import EXPERIMENTS
    kinds = [dict(kind=k, label=l) for k, l in aas.KINDS] + [dict(kind=k["kind"], label=k["label"]) for k in ano.KIND_LABELS if k["kind"].startswith("NOESY4D")] + \
        [dict(kind="SMNOESY", label="SM-NOESY (13C + 15N)")]
    return dict(sequence=st.get("sequence") or "", first=st.get("first") or 1, template=st.get("template"), jobs=jobs, kinds=kinds,
                levels=[dict(level=k, name=LEVEL_NAMES[k]) for k in LEVELS], gates=GATES,
 runs=list_runs(project), structure_ps=STRUCTURE_PS,
                parallel=suggested_parallel(), cores=__import__("pheasant_nmr.parallel", fromlist=["max_workers"]).max_workers(),
                structure_device=structure_device(len(st.get("sequence") or "") or 76),
                experiments=sorted(EXPERIMENTS))


def list_runs(project: str) -> List[dict]:
    r = root(project) if project else ""
    out = []
    for x in sorted((os.listdir(r) if os.path.isdir(r) else []), reverse=True):
        s = _read(os.path.join(r, x), "state.json")
        if s:
            out.append(dict(run=x, state=s.get("state"), level=s.get("level"), message=s.get("message", ""), updated=s.get("updated")))
    return out


# ------------------------------------------------------------------------------------------------------------------------------ pre-analysis
def _expected_amides(seq: str, first: int, tag: str) -> int:
    """backbone amides that can show (not Pro, not the first residue, not the tag) + 2 per Asn / Gln (NH2)"""
    tagset = _tag_set(tag, first, len(seq))
    n = 0
    for i, aa in enumerate(seq):
        if i == 0 or aa == "P" or (first + i) in tagset:
            continue
        n += 1
    return n + 2 * sum(1 for i, aa in enumerate(seq) if aa in "NQ" and (first + i) not in tagset)


def _tag_set(tag: str, first: int, n: int) -> set:
    """``tag``: residue numbers / ranges ("-4..0", "1-5", "1,2,3") of the tag; empty = none"""
    out = set()
    for part in re.split(r"[,\s]+", (tag or "").strip()):
        if not part:
            continue
        m = re.fullmatch(r"(-?\d+)(?:\s*(?:-|\.\.|to)\s*(-?\d+))?", part)
        if m:
            a = int(m.group(1))
            b = int(m.group(2)) if m.group(2) else a
            out.update(range(min(a, b), max(a, b) + 1))
    return out


GROUPS = (("HSQC", ("HSQC",), 2), ("CA / CB connections", CA_KINDS, 2), ("13C-HSQC", ("HSQC13C",), 3), ("side-chain spectra", SIDE_KINDS, 3), ("NOESY", NOE_KINDS, 4))


def _needed_group(level: str, kind: str):
    """the group of spectra a step of the chosen level needs that ``kind`` belongs to (None: no later step needs it)"""
    L = LEVELS.index(level)
    for name, kinds, lv in GROUPS:
        if kind in kinds and L >= lv:
            return name, kinds
    return None


def _family(pulprog: str) -> str:
    p = pulprog.lower()
    return "hmqc" if ("hmqc" in p or "sofast" in p or p.startswith("sf")) else "ct" if "ct" in p and "hsqc" in p else "hsqc" if "hsqc" in p else re.sub(r"[^a-z]", "", p)[:8]


def _sw_overlap(da: str, db: str) -> float:
    """the share of the narrower spectrum's heavy-atom window that the other covers (1 = same window)"""
    from ..bruker import read_jcamp
    try:
        def win(d):
            a2 = read_jcamp(os.path.join(d, "acqu2s"))
            car = float(a2.get("O1", 0)) / float(a2["SFO1"]) if a2.get("SFO1") else 0.0
            sw = float(a2.get("SW", 0))
            return car - sw / 2, car + sw / 2
        (a0, a1), (b0, b1) = win(da), win(db)
        inter = max(0.0, min(a1, b1) - max(a0, b0))
        return inter / max(1e-9, min(a1 - a0, b1 - b0))
    except Exception:
        return 1.0


def _snr(expdir: str) -> Optional[float]:
    import numpy as np
    from ..ucsf import read_ucsf
    u = _ucsf_of(expdir)
    if not u:
        return None
    try:
        D = np.abs(np.asarray(read_ucsf(u).data, np.float32))
        noise = float(np.median(D)) / 0.6745 or 1.0
        return float(np.percentile(D, 99.99)) / noise
    except Exception:
        return None


def _match(da: str, db: str) -> Optional[float]:
    """share of the smaller peak table's peaks that the larger one has within 0.04 ppm 1H / 0.4 ppm heavy after the median offset (2D only)"""
    import numpy as np
    from .. import peaktable
    try:
        ta, tb = peaktable.load(da), peaktable.load(db)
        if not ta or not tb or len(ta["dims"]) != 2 or len(tb["dims"]) != 2:
            return None
        def xy(t):
            dims = [x["axis"] for x in t["dims"]]
            ih = dims.index("1H")
            return np.array([[q["pos"][ih]["ppm"], q["pos"][1 - ih]["ppm"]] for q in t["peaks"]])
        A, B = xy(ta), xy(tb)
        if len(A) > len(B):
            A, B = B, A
        if not len(A):
            return None
        near = [B[np.argmin(np.abs(B[:, 0] - a[0]) / 0.04 + np.abs(B[:, 1] - a[1]) / 0.4)] - a for a in A]
        off = np.median(near, axis=0)
        hit = sum(1 for a in A if np.any((np.abs(B[:, 0] - a[0] - off[0]) <= 0.04) & (np.abs(B[:, 1] - a[1] - off[1]) <= 0.4)))
        return hit / len(A)
    except Exception:
        return None


def preanalysis(project: str, setup: dict) -> dict:
    """the findings before the run: types against the nuclei, conditions, duplicates, the level's spectra, the reuse choices, the environment. Each finding: dict(level =
    pass | warn | choice | hold, text, job?, group?); ``choices``: the decisions the user confirms (primary of a duplicate group, a spectrum at another temperature)."""
    from ..autoassign import service as aas
    F, groups, temp = [], [], []
    level = setup["level"]
    L = LEVELS.index(level)
    sp = setup["spectra"]
    seq = aas.clean_sequence(setup.get("sequence", ""))
    info = {}
    for s in sp:
        d = os.path.join(project, s["job"])
        a = _acq(d)
        info[s["job"]] = a
        nuc = [n for n in a["nuclei"] if n]
        k = s.get("kind") or ""
        if not k:
            F.append(dict(level="choice", job=s["job"], text="job %s: no experiment type: choose one or untick it" % s["job"]))
            continue
        want = {"HSQC": ("15N", 2), "HSQC13C": ("13C", 2), "AROHD": ("13C", 2), "AROHE": ("13C", 2), "HSQCARO": ("13C", 2)}.get(k)
        if want and (want[0] not in nuc or len(nuc) != want[1]):
            F.append(dict(level="choice", job=s["job"], text="job %s is set to %s but its nuclei are %s: correct the type or untick it" % (s["job"], k, " / ".join(nuc))))
        if k in BACKBONE_KINDS + ("TOCSY", "NOESY", "HcoNH", "HBHAcoNH", "HBHANH", "CcoNH") and "15N" not in nuc:
            F.append(dict(level="choice", job=s["job"], text="job %s is set to %s but has no 15N dimension (%s)" % (s["job"], k, " / ".join(nuc))))
        if s.get("process") == "existing" and not _ucsf_of(d):
            s["process"] = "auto"
            F.append(dict(level="warn", job=s["job"], text="job %s has no processed spectrum: it is processed by autoProcess" % s["job"]))
        if s.get("peaks") == "existing" and not _n_peaks(d):
            s["peaks"] = "auto"
            F.append(dict(level="warn", job=s["job"], text="job %s has no peak table: its peaks are picked automatically" % s["job"]))
        if s.get("process") == "auto" and len(nuc) == 4:             # left out, the run does not wait (ICV68-combined B-12, not reconstructed)
            s["skip"] = True
            F.append(dict(level="warn", job=s["job"], text="job %s is a 4D without a processed spectrum (autoProcess does not do 4D): left out of the run; process it on the 4D page to use it" % s["job"]))
            continue
        if a["te"] is None:
            F.append(dict(level="warn", job=s["job"], text="job %s: no temperature (TE) in acqus" % s["job"]))
    sp[:] = [s for s in sp if not s.pop("skip", False)]
    # the reference 15N-HSQC and the conditions
    hs = [s for s in sp if s.get("kind") == "HSQC"]
    ref = None
    if hs:
        ref = hs[0]["job"]
        te0 = info[ref]["te"]
        for s in sp:
            te = info[s["job"]]["te"]
            if te0 is not None and te is not None and abs(te - te0) > GATES["te_diff"] and s["job"] != ref:
                temp.append(s["job"])
                F.append(dict(level="choice", job=s["job"], text="job %s was measured at %.1f K, the 15N-HSQC (%s) at %.1f K (more than %g K apart): use it anyway, or untick it" % (
                    s["job"], te, ref, te0, GATES["te_diff"])))
    # duplicates
    by = {}
    for s in sp:
        if s.get("kind"):
            by.setdefault(s["kind"], []).append(s)
    for k, lst in by.items():
        if len(lst) < 2 or (k in TWICE_OK and len(lst) == 2):
            continue
        jobs = [s["job"] for s in lst]
        dd = {j: os.path.join(project, j) for j in jobs}
        fam = {j: _family(info[j]["pulprog"]) for j in jobs}
        te = {j: info[j]["te"] for j in jobs}
        cls, why = "identical", ""
        if len(set(fam.values())) > 1:
            cls, why = "complementary", "different pulse program families (%s)" % ", ".join("%s %s" % (j, fam[j]) for j in jobs)
        elif min(_sw_overlap(dd[jobs[0]], dd[j]) for j in jobs[1:]) < 0.6:
            cls, why = "complementary", "different spectral windows"
        elif all(v is not None for v in te.values()) and max(te.values()) - min(te.values()) > GATES["te_same"]:
            cls, why = "conditions", "temperatures %s" % ", ".join("%s %.1f K" % (j, te[j]) for j in jobs)
        else:
            m = _match(dd[jobs[0]], dd[jobs[1]]) if len(jobs) == 2 else None
            if m is not None and m < GATES["ident"]:
                cls, why = "conditions", "only %.0f %% of the peaks agree" % (100 * m)
            else:
                why = "same type and conditions" + (" (%.0f %% of the peaks agree)" % (100 * m) if m is not None else "")
        t1 = {j: _t1max(dd[j]) for j in jobs}                              # the longest indirect acquisition first
        tk = lambda j: round(t1[j] / 0.005)
        one_sign = {j: 0 for j in jobs}
        win_ok = {j: 0 for j in jobs}
        if k in ("HSQC", "HSQC13C"):                                         # the HSQC whose heavy-atom window the 3D share (folded alike) first
            from .. import folding as FD
            nuc = "15N" if k == "HSQC" else "13C"
            w3 = [FD.acq_window(os.path.join(project, x["job"]), nuc) for x in sp if x.get("kind") in (THREE_15N if k == "HSQC" else THREE_13C)]
            for j in jobs:
                wj = FD.acq_window(dd[j], nuc)
                win_ok[j] = sum(1 for w in w3 if FD.same_window(wj, w))
            if len(set(win_ok.values())) > 1:
                why = (why + "; " if why else "") + "%s window shared by %s" % (nuc, ", ".join("%s %d 3D" % (j, win_ok[j]) for j in jobs))
        if k == "HSQC13C":
            mix = {j: _sign_mixed(dd[j]) for j in jobs}                      # a 13C-HSQC whose peaks have one sign first (a constant-time one with CH2 / Gly negative gave the
            one_sign = {j: (0 if mix[j] is None else int(mix[j] < 0.15)) for j in jobs}      # side chains 63 % on R4-pH3, the other one 72 %)
            if len(set(one_sign.values())) > 1:
                why = (why + "; " if why else "") + "the peaks of %s have one sign" % ", ".join(j for j in jobs if one_sign[j])
        if cls == "complementary":                                       # the widest window is the primary; the others check it
            score = {j: _sw_overlap(dd[j], dd[j]) for j in jobs}
            primary = max(jobs, key=lambda j: (win_ok[j], one_sign[j], fam[j] == "hsqc", tk(j), score[j]))
        elif cls == "conditions":
            t0 = info[ref]["te"] if ref else None
            primary = min(jobs, key=lambda j: abs((te[j] or 0) - (t0 or te[j] or 0)))
        else:
            sn = {j: _snr(dd[j]) for j in jobs}
            primary = max(jobs, key=lambda j: (win_ok[j], one_sign[j], tk(j), sn[j] or 0.0))
        groups.append(dict(kind=k, jobs=jobs, cls=cls, why=why, primary=primary))
        # duplicates: the primary is chosen automatically and the run does not wait
        F.append(dict(level="warn", group=k, text="%d spectra of type %s (%s): %s; primary %s (chosen automatically); the others %s" % (
            len(jobs), k, ", ".join(jobs), why, primary,
            "check it (report)" if cls == "complementary" else "are not used (other conditions)" if cls == "conditions" else "are backups (confirm its peaks, replace it if it fails)")))
    # the level
    kinds = set(by)
    if L > 2 and not (setup.get("template") or {}).get("text"):
        F.append(dict(level="warn", text="no template structure: the run stops after the backbone (level c), author"))
        setup["level"] = level = "c"
        L = 2
    if L >= 2:
        if not seq:
            F.append(dict(level="hold", text="the sequence is needed from level c on"))
        if "HSQC" not in kinds:
            F.append(dict(level="hold", text="a 15N-HSQC is needed from level c on (the roots of the assignment)"))
        if not kinds & set(CA_KINDS):
            F.append(dict(level="hold", text="the backbone needs at least the CA / CB connections (HNCA, HN(CO)CA, HNCACB or CBCA(CO)NH)"))
        elif not kinds & {"HNcoCA", "CBCAcoNH"}:
            F.append(dict(level="warn", text="no i-1 experiment (HN(CO)CA or CBCA(CO)NH): SpinWeave runs on what is there and the gate judges the result"))
    if L >= 3:
        if "HSQC13C" not in kinds:
            F.append(dict(level="hold", text="the side chains need a 13C-HSQC"))
        if not kinds & set(SIDE_KINDS):
            F.append(dict(level="hold", text="the side chains need one of HCCH-TOCSY, (H)CCH-TOCSY, C(CO)NH, H(CCO)NH, HBHA(CO)NH or 15N-TOCSY"))
        miss = [n for k, n in (("CCHTOCSY", "(H)CCH-TOCSY"), ("HCCHTOCSY", "HCCH-TOCSY")) if k not in kinds]
        if "HSQC13C" in kinds and miss:                                  # a warning only; the side-chain gate and its retry ladder decide
            F.append(dict(level="warn", text="no %s: the 13C-HSQC peaks have fewer TOCSY evidences, so fewer side chains may be found; if they stay below the gate, the "
                          "picking is loosened step by step (the weak 13C-HSQC rule, then weak signals)" % " or ".join(miss)))
    if L >= 4:
        if not kinds & (set(NOE_KINDS) | {"SMNOESY"}):
            F.append(dict(level="hold", text="the NOE step needs a NOESY (15N- / 13C-NOESY-HSQC or a 4D)"))
    if L >= 5:
        try:
            from ..structure.calc3d import service as c3d
            env = c3d.environment()
            if not env.get("ok"):
                F.append(dict(level="hold", text="the structure needs OpenMM: " + str(env.get("install", ""))))
            else:
                dv = structure_device(len(seq) or 76)
                if not dv["gpu"]:
                    F.append(dict(level="hold" if setup.get("structure_method") == "abinitio" else "warn",
                                  text=("OpenMM ab initio needs a GPU: choose OpenMM refinement. " if setup.get("structure_method") == "abinitio" else "") + dv["note"]))
        except Exception as e:
            F.append(dict(level="warn", text="the structure environment could not be checked: %s" % e))
    if not F:
        F.append(dict(level="pass", text="every check passed"))
    try:                                                                # say whether the aromatic ring range is in the data (aromatic_coverage.py)
        from .. import aromatic_coverage as AC
        cov = AC.check(project, [dict(job=s["job"], kind=s["kind"]) for s in sp if s.get("kind")], seq) if L >= 3 else None
        if cov:
            F.append(dict(level="pass" if cov["covered"] else "warn", text=cov["lines"][0] + ("" if cov["covered"] else " - " + cov["lines"][-1].strip()),
                          detail=cov["lines"][1:]))
    except Exception as e:
        F.append(dict(level="warn", text="aromatic ring range not checked (%s: %s)" % (type(e).__name__, e)))
    return dict(findings=F, groups=groups, temperature=temp, reference=ref, expected_amides=_expected_amides(seq, int(setup.get("first") or 1), setup.get("tag", "")) if seq else None)


# ------------------------------------------------------------------------------------------------------------------------------ the run's project copy
def backup(src: str, run: str) -> Optional[str]:
    """keep ``src`` (a peak table or a project result) as ``<name>.before-autopilot-<run>.json`` before a step replaces it; once per run"""
    if not os.path.isfile(src):
        return None
    base, ext = os.path.splitext(src)
    dst = "%s.before-autopilot-%s%s" % (base, run.replace("run-", ""), ext)
    if not os.path.isfile(dst):
        shutil.copy2(src, dst)
    return dst


GB_PER_CUBE_JOB = 4.0                                          # memory one 3D autoProcess may hold (two to three full cubes and the IST work)


def _region(v):
    """[hi, lo] ppm from the start page ("6.5-12", [12, 6.5]) or None (automatic)"""
    if not v:
        return None
    try:
        x = [float(t) for t in (v.replace(",", " ").replace("-", " ").split() if isinstance(v, str) else v)]
    except (TypeError, ValueError):
        raise ValueError("HN 1H region: two numbers in ppm, e.g. 6.5-12")
    if len(x) != 2 or abs(x[0] - x[1]) < 0.5:
        raise ValueError("HN 1H region: two numbers in ppm at least 0.5 apart, e.g. 6.5-12")
    return [max(x), min(x)]


def _sign_mixed(expdir: str):
    """the share of the strongest peaks of the minority sign of a 2D: from its processed spectrum when there is one, else from a quick autoProcess (nothing written;
    about a second for a uniformly sampled 2D; not tried for a NUS 2D); None when neither works"""
    try:
        from ..autoprocess import core as K
        u = _ucsf_of(expdir)
        if u:
            from ..ucsf import read_ucsf
            import numpy as np
            return float(K.minority_share(K.major_values(np.asarray(read_ucsf(u).data, float))))
    except Exception:
        pass
    if os.path.isfile(os.path.join(expdir, "nuslist")) and not os.path.isfile(os.path.join(expdir, "acqu3s")):
        return None                                  # a NUS 2D without a processed spectrum: the quick autoProcess reconstructs it at every phase step (27 IST runs,
                                                     # minutes for a 13C-HSQC); decided by the other criteria, as when the check gives nothing
    try:
        from ..autoprocess import twod as A2, headless as H
        from ..pipeline import merged
        r = A2.auto2d(expdir, merged(H._saved_2d(expdir)))
        return float(r["minority_share"]) if r.get("ok") and r.get("minority_share") is not None else None
    except Exception:
        return None


def _t1max(expdir: str) -> float:
    """the longest indirect acquisition time of a job (s): (TD / 2) / SW in Hz of each indirect dimension, the largest; 0 when unknown"""
    from ..bruker import read_jcamp
    best = 0.0
    for fn in ("acqu2s", "acqu3s", "acqu4s"):
        f = os.path.join(expdir, fn)
        if not os.path.isfile(f):
            continue
        try:
            a = read_jcamp(f)
            sw_hz = float(a.get("SW") or 0) * float(a.get("SFO1") or a.get("BF1") or 0)
            if sw_hz > 0:
                best = max(best, float(a.get("TD") or 0) / 2.0 / sw_hz)
        except Exception:
            pass
    return best


def _cost(expdir: str) -> float:
    """the size of the work of a spectrum: the points of every dimension multiplied (complex points, NUS: the sampled ones), 3D and 4D weighted by their reconstruction"""
    from ..bruker import read_jcamp
    try:
        a = read_jcamp(os.path.join(expdir, "acqus"))
        n = float(a.get("TD") or 1) / 2
        nus = os.path.isfile(os.path.join(expdir, "nuslist"))
        dims = 1
        for fn in ("acqu2s", "acqu3s", "acqu4s"):
            f = os.path.join(expdir, fn)
            if os.path.isfile(f):
                b = read_jcamp(f)
                td = float(b.get("TD") or 1)
                n *= max(1.0, td / 2)
                dims += 1
        return n * (4.0 if nus and dims >= 3 else 1.0) * (1.0 if dims >= 3 else 0.05)
    except Exception:
        return 1.0


CPU_S_PER_CONF_76 = 1800.0                                     # s: one conformer on one CPU thread (20 ps, ubiquitin 76 residues; 5.6 MD steps per s, calc3d.runner)
QUICK_CPU_CONFS = 5 * 10 + 20 + 5 * 4 + 20                     # quick: T1-T5 10 each, Screen 20, hold-out 5 x 4, Clean 20 (no water on the CPU)


def structure_device(nres: int = 76) -> dict:
    """where OpenMM runs: a GPU (CUDA, or OpenCL: also the Apple GPU of a Mac) -> gpu, the standard size, 200 ps; none (a Mac, a PC without a supported card) -> the CPU
    with the quick size (20 ps per conformer, no water), all physical cores, and a warning with the time it may take"""
    from ..parallel import max_workers
    try:
        from ..structure.calc3d import service as c3d
        env = c3d.environment()
    except Exception:
        env = {}
    if c3d.gpu_ok(env):                                                  # a GPU platform that works (tried, not only listed; a Mac's OpenCL may not)
        return dict(device="gpu", size=STRUCTURE_SIZE, gpu=True, note="")
    cores = max_workers()
    hours = QUICK_CPU_CONFS * CPU_S_PER_CONF_76 * max(1, nres) / 76.0 / max(1, cores) / 3600.0
    return dict(device="cpu", size="quick", gpu=False, cpus=cores, hours=round(hours, 1),
                note="no GPU for OpenMM on this computer: the structure runs on the CPU (%d cores) with the quick size (10 conformers per round, 20 in Screen and "
                     "Clean, 20 ps each, no water refinement); it may take about %.0f h for %d residues and is less converged than on a GPU" % (cores, hours, nres))


def suggested_parallel() -> int:
    """the spectra autoProcessed at a time that the start page suggests: the physical cores / 4; the user sets the number"""
    from ..parallel import max_workers
    return max(1, max_workers() // 4)


def _parallel_plan(n: int, want: Optional[int] = None, cores: Optional[int] = None):
    """(spectra at a time, worker processes each, note): the user's number (else the suggestion), never more than the spectra, lowered when the free memory holds fewer
    3D jobs (GB_PER_CUBE_JOB each); the physical cores shared out"""
    from ..parallel import max_workers
    want = max(1, int(want or suggested_parallel()))
    from .. import memguard                                                  # /proc/meminfo (Linux) -> memguard (Linux, macOS, Windows; PHEASANT_MEM_GB)
    avail = memguard.available()
    avail = avail / memguard.GB if avail else None
    npar = max(1, min(want, n))
    note = ""
    ncore = max(1, min(int(cores or max_workers()), max_workers()))
    half = max(1, ncore // 2)                                              # half of the cores for the spectra (one each), the other half for the IST of the NUS spectra
    if npar > half:                                                        # (; a laptop: 4-8 cores, "set limit bar is okay")
        note = "lowered from %d to %d: half of the %d cores (the other half reconstructs the NUS spectra)" % (npar, half, ncore)
        npar = half
    if avail and npar > max(1, int(avail // GB_PER_CUBE_JOB)):
        lo = max(1, int(avail // GB_PER_CUBE_JOB))
        note = (note + "; " if note else "") + "lowered from %d to %d: %.0f GB of memory free (about %g GB per 3D job)" % (npar, lo, avail, GB_PER_CUBE_JOB)
        npar = lo
    return npar, max(1, ncore - npar), note                                # (spectra at a time, cores for IST, note)


# ------------------------------------------------------------------------------------------------------------------------------ the run
class Hold(Exception):
    def __init__(self, step: str, reason: str, numbers: Optional[dict] = None):
        super().__init__(reason)
        self.step, self.reason, self.numbers = step, reason, numbers or {}


class _Run:
    def __init__(self, project: str, d: str, cancel: threading.Event):
        self.project, self.d, self.cancel = project, d, cancel
        self.setup = _read(d, "setup.json", {})
        self.st = _read(d, "state.json", {})
        self.lock = threading.Lock()                                         # the progress of the parallel autoProcess
        self.wlock = threading.RLock()                                       # state.json is written from several threads
        self.copy = project                                                  # the results go to their usual places
        self.tag = os.path.basename(d)

    def save(self, **kw):
        with self.wlock:
            self.st.update(kw, updated=time.strftime("%Y-%m-%dT%H:%M:%S"))
            _write(self.d, "state.json", self.st)

    def log(self, text: str):
        with self.wlock:
            self._log_line(text)

    def _log_line(self, text: str):
        _log(self.d, text)
        self.st.setdefault("log", []).append(time.strftime("%H:%M:%S ") + text)
        self.st["log"] = self.st["log"][-200:]
        self.save()

    def step_state(self, name: str, **kw):
        for s in self.st["steps"]:
            if s["name"] == name:
                s.update(kw)
        self.save()

    def used(self) -> List[dict]:
        """the spectra the steps use: the primaries (backups and checking duplicates left out), the dropped ones left out"""
        from ..autoassign import service as aas
        roles = self.st.get("roles") or {}
        dropped = set(self.st.get("dropped") or [])
        many = set(aas.MANY_OK)                                      # SpinWeave uses every list of these kinds (a regular and a BEST HNCACB ...): their duplicates too
        return [s for s in self.setup["spectra"] if s["job"] not in dropped and (roles.get(s["job"], "primary") == "primary"
                                                                                  or (s.get("kind") in many and roles.get(s["job"]) in ("backup", "check")))]

    def stopped(self) -> bool:
        return self.cancel.is_set()

    # ---------------------------------------------------------------- steps
    def s_process(self):
        """the spectra set to autoProcess, PARALLEL_PROCESS at a time (author
        ); the cores are shared out (each cube runs its own worker processes) and the number is lowered when the free memory is short"""
        from concurrent.futures import ThreadPoolExecutor
        done = self.st.setdefault("processed", [])
        todo = []
        roles = self.st.get("roles") or {}
        dropped = set(self.st.get("dropped") or [])
        hsqc_dup = [x for x in self.setup["spectra"] if x.get("kind") in ("HSQC", "HSQC13C") and x["job"] not in dropped and roles.get(x["job"]) in ("backup", "check")
                    and not any(u["job"] == x["job"] for u in self.used())]      # every 15N / 13C-HSQC is processed and aligned with the primary
        for s in self.used() + hsqc_dup:
            if s["job"] in done:
                continue
            d = os.path.join(self.copy, s["job"])
            if s.get("process") == "existing":
                if not _ucsf_of(d):
                    self._fail(s, "process", "its processed spectrum is missing")
                else:
                    done.append(s["job"])
                continue
            todo.append(s)
        if not todo:
            self.axis_check()                                                 # spectra processed before (this run reuses them) are checked too
            self._sm_parts()
            return
        npar, ist, note = _parallel_plan(len(todo), self.setup.get("parallel"), self.setup.get("cores"))
        cost = {s["job"]: _cost(os.path.join(self.copy, s["job"])) for s in todo}
        todo.sort(key=lambda s: -cost[s["job"]])                          # the largest first
        nus = [s["job"] for s in todo if os.path.isfile(os.path.join(self.copy, s["job"], "nuslist")) and len([n for n in _acq(os.path.join(self.copy, s["job"]))["nuclei"] if n]) >= 3]
        share = max(1, ist // max(1, min(npar, len(nus))))                # the IST cores shared by the NUS 3D that can run at the same time
        wk = {s["job"]: (share if s["job"] in nus else 1) for s in todo}   # a uniform spectrum: its own core only
        prog = {}
        self.log("autoProcess of %d spectra, %d at a time (one core each), %d cores for the IST of %d NUS spectra (%d each)%s" % (
            len(todo), npar, ist, len(nus), share, ("; " + note) if note else ""))
        if note:
            self._finding("process", "warn", "spectra at a time " + note)

        def show():
            self.save(message="autoProcess, %d at a time: " % npar + ", ".join("%s %s" % (j, v) for j, v in sorted(prog.items())))

        def one(s):
            if self.stopped():
                return s, dict(ok=False, reason="stopped"), 0.0
            d = os.path.join(self.copy, s["job"])
            nd = len([n for n in _acq(d)["nuclei"] if n])
            t0 = time.time()
            with self.lock:
                prog[s["job"]] = "starting"
                show()

            def p(m, fr=None, j=s["job"]):
                with self.lock:
                    prog[j] = ("%.0f %%" % (100 * fr)) if fr is not None else str(m)[:30]
                    show()
            try:
                r = self._process_child(s["job"], d, 2 if nd == 2 else 3, wk.get(s["job"], 1) if npar > 1 else ist + 1, p)
            except Exception as e:
                r = dict(ok=False, reason="%s: %s" % (type(e).__name__, e))
            sec = time.time() - t0
            with self.lock:
                prog.pop(s["job"], None)
                res = r.get("result") or {}
                self.log("autoProcess %s (%s) %s in %.0f s: %s%s" % (s["job"], s["kind"], "done" if r.get("ok") and not r.get("choose") else "FAILED", sec,
                                                                       json.dumps(res.get("phases")) if r.get("ok") else r.get("reason"),
                                                                       ("  warnings: " + "; ".join(res.get("warnings") or [])) if res.get("warnings") else ""))      # each spectrum as it finishes
                show()
            return s, r, sec

        first = [s for s in todo if s.get("kind") in ("HSQC", "HSQC13C")]      # the two base root sets first, the 3D are checked against them
        rest = [s for s in todo if s not in first]
        with ThreadPoolExecutor(max_workers=npar) as ex:
            results = list(ex.map(one, first))
            if rest and not self.stopped():
                results += list(ex.map(one, rest))
        if self.stopped():
            return
        hold = None
        choose = []
        for s, r, sec in results:
            self.st.setdefault("timing", []).append(dict(step="process", job=s["job"], kind=s["kind"], seconds=round(sec, 1), parallel=npar))
            if r.get("choose"):                                          # the A / B choice in the autoPilot panel, the step retried after it
                res_ = r.get("result") or {}
                choose.append(dict(job=s["job"], kind=s["kind"], pulprog=_acq(os.path.join(self.copy, s["job"]))["pulprog"], minority=res_.get("minority_share"),
                                   preview=res_.get("preview")))
                continue
            if not r.get("ok"):
                try:
                    self._fail(s, "process", "autoProcess gave up: %s" % r.get("reason"))
                except Hold as h:
                    hold = hold or h
                continue
            done.append(s["job"])
            res = r.get("result") or {}
            for w in res.get("warnings") or []:
                self._finding("process", "warn", "job %s: %s" % (s["job"], w))
        self.save()
        self.axis_check()
        self._sm_parts()
        try:
            self._hsqc_alignment()
        except Exception as e:
            self.log("HSQC alignment: %s: %s" % (type(e).__name__, e))
        if choose:
            raise Hold("process", "%s: positive and negative peaks and no rule for %s: choose the overall sign below (A: the major peaks positive, B: flipped); "
                       "the choice is remembered for the pulse program and the spectrum is processed again" % (
                           ", ".join("job %s (%s)" % (c["job"], c["kind"]) for c in choose), "this experiment" if len(choose) == 1 else "these experiments"), dict(choose=choose))
        if hold:
            raise hold

    def _sm_parts(self):
        """each processed SM-NOESY (kind SMNOESY) is replaced in the run by its two parts (smnoesy.py, made by
        autoProcess or again here): <job>C as a 13C-NOESY, <job>N as a 15N-NOESY, picked like the others. With a separate NOESY of the same kind in the run, that one
        stays the primary and the part is a backup (the side-chain step uses one list per kind; autoNOE and the structure use every NOESY)."""
        from .. import smnoesy
        sp = self.setup["spectra"]
        dropped = set(self.st.get("dropped") or [])
        roles = self.st.setdefault("roles", {})
        added = []
        for s in [x for x in sp if x.get("kind") == "SMNOESY" and x["job"] not in dropped]:
            d = os.path.join(self.copy, s["job"])
            if not _ucsf_of(d):
                continue
            warn = None
            if not all(_ucsf_of(smnoesy.part_dir(d, k)) for k in ("13C", "15N")):
                warn = smnoesy.refresh(d)
            for part, kind in (("13C", "NOESY13C"), ("15N", "NOESY")):
                pd = smnoesy.part_dir(d, part)
                job = os.path.basename(pd)
                if not _ucsf_of(pd):
                    self._finding("process", "warn", "SM-NOESY %s: its %s part could not be made%s" % (s["job"], part, (": " + warn) if warn else ""))
                    continue
                if any(x["job"] == job for x in sp):
                    continue
                other = [x["job"] for x in sp if x.get("kind") == kind and x["job"] not in dropped and roles.get(x["job"], "primary") == "primary"]
                sp.append(dict(job=job, kind=kind, process="existing", peaks=s.get("peaks") or "auto", sm_of=s["job"]))
                roles[job] = "backup" if other else "primary"
                added.append("%s (%s, %s)" % (job, kind, roles[job] + (" of " + ", ".join(other) if other else "")))
            roles[s["job"]] = "unused"                                     # the whole cube is not a list itself
        if added:
            _write(self.d, "setup.json", self.setup)
            self.save()
            self.log("SM-NOESY split into its parts: " + "; ".join(added))

    def axis_check(self):
        """every processed 3D against the 15N- and 13C-HSQC (axischeck.py): a mirrored axis or one moved by a quarter / half of its spectral width is
        corrected in a cube made by autoProcess (and written to PheasantNMR/axis_fix.json of the job, so it stays after later processing); a cube processed by
        hand is only reported"""
        from .. import axischeck
        from ..ucsf import read_ucsf
        used = self.used()
        refs = {}
        for kind, key in (("HSQC", "n15"), ("HSQC13C", "c13")):
            s = next((x for x in used if x.get("kind") == kind), None)
            u = _ucsf_of(os.path.join(self.copy, s["job"])) if s else None
            try:
                refs[key] = axischeck.hsqc_peaks(read_ucsf(u)) if u else None
            except Exception:
                refs[key] = None
        if refs.get("n15") is None and refs.get("c13") is None:
            self.log("axis check of the 3D: no processed 15N- or 13C-HSQC, not done")
            return
        res = self.st.setdefault("axis_check", {})
        for s in used:
            d = os.path.join(self.copy, s["job"])
            u = _ucsf_of(d)
            if not u or len([n for n in _acq(d)["nuclei"] if n]) != 3 or s["job"] in res:
                continue
            try:
                r = axischeck.check(read_ucsf(u), refs.get("n15"), refs.get("c13"), d)
            except Exception as e:
                self.log("axis check %s: failed (%s)" % (s["job"], e))
                continue
            res[s["job"]] = dict(text=r["text"], fixes=r["fixes"])
            if not r["fixes"]:
                self.log("axis check %s (%s): %s" % (s["job"], s.get("kind"), r["text"]))
                continue
            rec = os.path.join(d, "PheasantNMR", "PheasantNMR-3D.autoprocess.json")
            auto = os.path.isfile(rec) and os.path.getmtime(u) <= os.path.getmtime(rec) + 120      # the cube is the one autoProcess wrote
            if auto and axischeck.apply(u, d, r):
                self.log("axis check %s (%s): %s - corrected in the cube" % (s["job"], s.get("kind"), r["text"]))
                self._finding("process", "warn", "job %s (%s): %s; the cube was corrected (PheasantNMR/axis_fix.json)" % (s["job"], s.get("kind"), r["text"]))
            else:
                self.log("axis check %s (%s): %s - NOT corrected (processed by hand)" % (s["job"], s.get("kind"), r["text"]))
                self._finding("process", "warn", "job %s (%s): %s; it was processed by hand, so it is not changed: correct it on its page" % (s["job"], s.get("kind"), r["text"]))
        self.save()

    def _process_child(self, job: str, d: str, dims: int, workers: int, p) -> dict:
        """autoProcess of one job in its own process (autoprocess/worker.py): threads of this process shared the Python GIL, so N spectra at a time ran on about
        2 cores (ICV68, 8 at a time: 7 threads at 30-40 % each). The progress is read from the child's progress file; Stop sends SIGTERM (a 3D stops at its next cube),
        then kills it after 20 s."""
        import subprocess
        from .. import procutil
        import sys
        out = os.path.join(self.d, "process-%s.json" % job)
        for f in (out, out + ".progress"):
            if os.path.exists(f):
                os.remove(f)
        env = dict(os.environ)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[v] = str(max(1, int(workers)))                               # numpy / BLAS threads of the child within its share of the cores
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        cmd = [sys.executable, "-m", "pheasant_nmr.autoprocess.worker", d, out, "--dims", str(dims), "--workers", str(max(1, int(workers)))]
        if dims == 2:
            cmd.append("--keep-aromatic")                                    # autoPilot keeps the aromatic region of a 13C-HSQC with signals there
        reg = self.setup.get("hn_region")
        if reg and len(reg) == 2:                                            # the 1H region of the HN-detected spectra (start page; author)
            cmd += ["--hn-region", "%g,%g" % (max(reg), min(reg))]
        log = open(out + ".log", "w")
        pr = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **procutil.detached())
        pos, term_at = 0, None
        while True:
            try:
                rc = pr.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                rc = None
            try:
                with open(out + ".progress") as fh:
                    fh.seek(pos)
                    lines = fh.readlines()
                    pos = fh.tell()
                for ln in lines:
                    fr, _, m = ln.rstrip("\n").partition("\t")
                    p(m, float(fr) if fr else None)
            except OSError:
                pass
            if rc is not None:
                break
            if self.stopped():
                if term_at is None:
                    pr.terminate()
                    term_at = time.time()
                elif time.time() - term_at > 20:
                    pr.kill()
        log.close()
        try:
            return json.load(open(out))
        except (OSError, ValueError):
            tail = ""
            try:
                tail = open(out + ".log").read()[-400:]
            except OSError:
                pass
            return dict(ok=False, reason="stopped" if self.stopped() else "the autoProcess process ended without a result (exit %s): %s" % (pr.returncode, tail.strip()))

    def s_pick(self):
        from . import picking
        sp = self.used()
        have = {s_["job"] for s_ in sp}                                  # the NOESY that autoNOE and the structure get (backups and SM-NOESY parts included)
        sp = sp + [s_ for s_ in self.setup["spectra"] if s_.get("kind") in NOE_KINDS and s_["job"] not in have and any(x["job"] == s_["job"] for x in self._noe_lists())]
        from .. import paths
        for s_ in sp:
            if s_.get("peaks") != "existing":
                self._backup(os.path.join(paths.out_dir(os.path.join(self.copy, s_["job"])), "peaks.json"))
        r = picking.pick_all(self.copy, sp, self.log, self.cancel, method=self.setup.get("picking") or "decoy", workers=max(1, int(self.setup.get("cores") or 4) // 2))
        self.st["picking"] = dict(tables=r["tables"], calibration=r["calibration"], failed=r["failed"], amides=r.get("amides"), roots=r.get("roots"), noesy_fdr=r.get("noesy_fdr"), level="standard")
        self.save()
        for job, why in r["failed"].items():
            s = next((x for x in sp if x["job"] == job), dict(job=job, kind=job))
            self._fail(s, "pick", why)
        try:
            self._fold_15n()
        except Exception as e:
            self.log("15N folding check: %s: %s" % (type(e).__name__, e))
        L = LEVELS.index(self.setup["level"])
        exp = self.st.get("expected_amides")
        if exp and r.get("amides") is not None and L >= 2:
            ratio = r["amides"] / exp
            nums = dict(amides=r["amides"], expected=exp, ratio=round(ratio, 2))
            if ratio < GATES["hsqc_hold"][0]:                              # too few amides holds; too many only warns (SpinWeave keeps the extra roots unassigned: ICV68 134 for 81, 79 / 81 assigned)
                raise Hold("pick", "the 15N-HSQC has %d amide peaks for %d expected (ratio %.2f, below %g)" % (r["amides"], exp, ratio, GATES["hsqc_hold"][0]), nums)
            if not GATES["hsqc_warn"][0] <= ratio <= GATES["hsqc_warn"][1]:
                self._finding("pick", "warn", "the 15N-HSQC has %d amide peaks for %d expected (ratio %.2f)" % (r["amides"], exp, ratio))
        for job, c in r["calibration"].items():
            if c.get("n") is not None and c["n"] < GATES["cal_min"] and c.get("kind") in BACKBONE_KINDS and L >= 2:
                raise Hold("pick", "%s (%s): the offset to the 15N-HSQC cannot be found (%d matched peaks, at least %d needed)" % (job, c["kind"], c["n"], GATES["cal_min"]), c)
            if abs(c.get("d_h") or 0) > GATES["cal_h"] or abs(c.get("d_heavy") or 0) > GATES["cal_x"]:
                self._finding("pick", "warn", "%s (%s): large offset against %s: 1H %+.3f, heavy atom %+.2f ppm (corrected)" % (job, c.get("kind"), c.get("against"), c.get("d_h") or 0, c.get("d_heavy") or 0))
        for job, f in (r.get("noesy_fdr") or {}).items():
            if f.get("flag"):
                msg = "%s: NOESY picking decoy FDR %.0f %% at P %.2f (more than 10 %%)" % (job, 100 * f["fdr"], f["p"])
                if L >= 4:
                    raise Hold("pick", msg, f)
                self._finding("pick", "warn", msg)

    def _spinweave(self, with_side: bool):
        from ..autoassign import service as aas
        sp = self.used()
        allowed = set(("HSQC",) + BACKBONE_KINDS) | (set(("HSQC13C",) + SIDE_KINDS + ("NOESY", "NOESY13C") + ARO_KINDS) - {"NOESY13CARO"} if with_side else set())      # the aromatic 13C-NOESY: not used yet
        lists = [dict(job=s["job"], kind=s["kind"]) for s in sp if s["kind"] in allowed]
        tpl = self.setup.get("template") or {}
        pr = dict(type="structure", text=tpl["text"], name=tpl.get("name", ""), source="crystal") if tpl.get("text") else dict(type="random-coil")
        noe = with_side and any(l["kind"] in ("NOESY", "NOESY13C") for l in lists)
        body = dict(sequence=self.setup["sequence"], first=int(self.setup.get("first") or 1), predictor=pr, lists=lists,
                    options=dict(noe=noe, noesy_rescue=False, unfold_hnn=True, signed=True, prior_assignment="ignore", sidechain_noe=noe, sidechain_4d=False, sidechain_hn_check="apply"))
        if self.setup.get("noematch_prior") and with_side:                    # the same prior as the SpinWeave tab (noematch/prior.py); the tables are the ones autoPilot picked
            body["options"]["noematch_prior"] = True
            body["options"]["noematch_inputs"] = {k: [l["job"] for l in lists if l["kind"] == k] for k in ("HSQC13C", "NOESY", "NOESY13C") if any(l["kind"] == k for l in lists)}
        self.save(message="SpinWeave on %d tables" % len(lists))
        self._backup(aas.result_path(self.copy))
        out = aas.run(self.copy, body)
        nmp = (out.get("result") or {}).get("noematch_prior")
        if nmp:                                                                # what the NOEmatch prior did, in the state of the run
            self.st["noematch_prior"] = {k: nmp.get(k) for k in ("labels_used", "agreed", "conflicting", "not_placed", "bonus", "model", "noematch_seconds")}
            self.log("NOEmatch prior: %d labels (soft, bonus %g): kept %d, overruled by the spectra %d, not placed %d" % (nmp["labels_used"], nmp["bonus"], nmp["agreed"], nmp["conflicting"], nmp["not_placed"]))
        if (self.st.get("folds_15n") or {}).get("items"):
            self._apply_15n_folds()
            out = aas.load_result(self.copy) or out
        return out["result"]

    def _hsqc_alignment(self):
        """: every other 15N- / 13C-HSQC against the primary of its kind, peak by peak: matched as they are (after one common
        offset), matched once folded (folding.align, the narrower window against the wider), not matched; written to the log and the state (hsqc_alignment)"""
        import numpy as np
        from .. import folding as FD, picking as PK
        from ..ucsf import read_ucsf
        from ..autoassign import tocsy_pick as TP
        roles = self.st.get("roles") or {}
        dropped = set(self.st.get("dropped") or [])

        def peaks(job, nuc):
            S = read_ucsf(TP.find_ucsf(os.path.join(self.copy, job)))
            ax = S.axes
            ih = [a.label for a in ax].index(nuc)
            D = np.asarray(S.data, float)
            axs, D = (ax, D) if ih == 0 else (ax[::-1], D.T)
            pk = PK.pick(D, [axs[0], axs[1]], mult=6.0, contrast=10.0, sign=1)["peaks"]
            return np.array([[q["pos"][0], q["pos"][1]] for q in pk]) if pk else np.zeros((0, 2))
        out = {}
        for kind, nuc, tx in (("HSQC", "15N", 0.3), ("HSQC13C", "13C", 0.4)):
            grp = [x for x in self.setup["spectra"] if x.get("kind") == kind and x["job"] not in dropped and _ucsf_of(os.path.join(self.copy, x["job"]))]
            prim = next((x for x in grp if roles.get(x["job"], "primary") == "primary"), None)
            if prim is None or len(grp) < 2:
                continue
            A = peaks(prim["job"], nuc)
            wa = FD.proc_window(os.path.join(self.copy, prim["job"]), nuc)
            for x in grp:
                if x is prim:
                    continue
                B = peaks(x["job"], nuc)
                wb = FD.proc_window(os.path.join(self.copy, x["job"]), nuc)
                if not len(A) or not len(B) or not wa or not wb:
                    continue
                small, big, wsm = (A, B, wa) if wa[1] <= wb[1] else (B, A, wb)       # the narrower spectrum's peaks against the wider one
                al = FD.align(small, big, wsm, tol_h=0.02, tol_x=tx)
                direct = sum(1 for a in al if a["k"] == 0)
                folded = sum(1 for a in al if a["k"] != 0)
                n = len(small)
                rec = dict(primary=prim["job"], other=x["job"], window_primary=[round(wa[0] - wa[1], 1), round(wa[0], 1)], window_other=[round(wb[0] - wb[1], 1), round(wb[0], 1)],
                           peaks=n, direct=direct, folded=folded, unmatched=n - direct - folded)
                out.setdefault(kind, []).append(rec)
                verdict = "identical" if folded == 0 and direct >= 0.9 * n else "the same peaks, %d folded (different %s window)" % (folded, nuc) if direct + folded >= 0.8 * n else "do not agree"
                self.log("%s %s against the primary %s: of %d peaks of the narrower one %d match as they are, %d once folded, %d not matched (%s; windows %s / %s ppm)" % (
                    kind, x["job"], prim["job"], n, direct, folded, n - direct - folded, verdict, "%.1f-%.1f" % tuple(rec["window_primary"]), "%.1f-%.1f" % tuple(rec["window_other"])))
                if verdict == "do not agree":
                    self._finding("process", "warn", "%s %s and %s do not agree (%d of %d peaks matched, also folded): another sample or condition?" % (kind, x["job"], prim["job"], direct + folded, n))
        self.st["hsqc_alignment"] = out
        self.save()

    def _fold_15n(self):
        """the peaks of the primary 15N-HSQC (the roots, in the
        window the HN 3D share) against a 15N-HSQC with a wider window: the amides folded in the narrow one and their true 15N (folding.align), applied to each SpinWeave run"""
        import numpy as np
        from .. import folding as FD, peaktable
        from . import picking
        roles = self.st.get("roles") or {}
        hs = [s for s in self.setup["spectra"] if s.get("kind") == "HSQC" and s["job"] not in set(self.st.get("dropped") or [])]
        prim = next((s for s in hs if roles.get(s["job"], "primary") == "primary"), None)
        if prim is None or len(hs) < 2:
            return
        dp = os.path.join(self.copy, prim["job"])
        wp = FD.proc_window(dp, "15N")
        wide = [(FD.proc_window(os.path.join(self.copy, s["job"]), "15N"), s) for s in hs if s is not prim]
        wide = [(w, s) for w, s in wide if w and wp and w[1] > wp[1] + 1.0]
        if not wide:
            return
        ww, sw_ = max(wide, key=lambda x: x[0][1])
        t = peaktable.load(dp) or {}
        dims = [d["axis"] for d in t.get("dims") or []]
        if "15N" not in dims:
            return
        nar = np.array([[q["pos"][dims.index("15N")]["ppm"], q["pos"][dims.index("1H")]["ppm"]] for q in t.get("peaks") or []])
        _, pk = picking._hsqc15(os.path.join(self.copy, sw_["job"]), sw_["job"])
        wid = np.array([[q["pos"][0], q["pos"][1]] for q in pk]) if pk else np.zeros((0, 2))
        al = FD.align(nar, wid, wp)
        items = [dict(obs=round(a["obs"], 3), h=round(a["h"], 4), true=round(a["true"], 3), k=a["k"], sw=round(wp[1], 3)) for a in al if a["k"] != 0]
        self.st["folds_15n"] = dict(source=sw_["job"], window=[round(wp[0] - wp[1], 2), round(wp[0], 2)], matched=len(al), items=items)
        self.save()
        self.log("15N folding: %d of %d peaks of the 15N-HSQC %s (%.1f - %.1f ppm) matched in %s (%.1f - %.1f ppm); %d folded%s" % (
            len(al), len(nar), prim["job"], wp[0] - wp[1], wp[0], sw_["job"], ww[0] - ww[1], ww[0], len(items),
            (": " + ", ".join("%.2f -> %.2f / %.2f" % (x["obs"], x["true"], x["h"]) for x in items)) if items else ""))

    def _apply_15n_folds(self):
        """the true 15N of the folded amides (``_fold_15n``) on the rows of the saved SpinWeave result, recorded as accepted folded-peak decisions (folded.py)"""
        from ..autoassign import service as aas, folded as FO
        F = self.st.get("folds_15n") or {}
        out = aas.load_result(self.copy)
        if not out:
            return
        R = out["result"]
        FF = R.setdefault("folded", dict(candidates=[], decisions={}))
        if not isinstance(FF, dict) or "error" in FF:
            FF = R["folded"] = dict(candidates=[], decisions={})
        n = 0
        for it in F.get("items") or []:
            r = next((x for x in R["rows"] if x.get("N") is not None and x.get("N_obs") is None and abs(x["N"] - it["obs"]) <= 0.15 and abs((x.get("H") or 0) - it["h"]) <= 0.02), None)
            if r is None:
                continue
            c = dict(residue=int(r["residue"]), aa=r.get("aa"), atom="N", obs=it["obs"], unfolded=it["true"], k=it["k"], sw=it["sw"], N_obs=it["obs"], N_unfolded=it["true"],
                     source="15N-HSQC %s" % F.get("source"), state="yes")
            FF.setdefault("candidates", [])
            FF["candidates"] = [x for x in FF["candidates"] if not (x.get("residue") == c["residue"] and FO._atom(x) == "N")] + [c]
            FF.setdefault("decisions", {})[FO.key(c["residue"], "N")] = dict(accept=True, atom="N", obs=it["obs"], unfolded=it["true"], N_obs=it["obs"], N_unfolded=it["true"],
                                                                               source="15N-HSQC %s (wider window)" % F.get("source"))
            FO._set(r, c)
            n += 1
        if n:
            p = aas.result_path(self.copy)
            with open(p + ".tmp", "w") as fh:
                json.dump(out, fh)
            os.replace(p + ".tmp", p)
            self.log("15N folding: the true 15N of %d folded amides (from %s) written to the SpinWeave result" % (n, F.get("source")))

    def _backbone_numbers(self, res: dict) -> dict:
        tag = _tag_set(self.setup.get("tag", ""), int(self.setup.get("first") or 1), len(self.setup["sequence"]))
        rows = [r for r in res["rows"] if "proline" not in str(r.get("cls", "")) and r.get("residue") not in tag]
        while rows and (rows[0].get("p") or 0) < 0.5:                      # the ends with no peaks are not counted
            rows = rows[1:]
        while rows and (rows[-1].get("p") or 0) < 0.5:
            rows = rows[:-1]
        conf = sum(1 for r in rows if (r.get("p") or 0) >= GATES["backbone_p"])
        pct = 100.0 * conf / max(1, len(rows))
        comp = (res.get("numbers") or {}).get("backbone_completeness_pct")
        return dict(counted=len(rows), confident=conf, pct=round(pct, 1), p_min=GATES["backbone_p"], completeness=round(comp, 1) if comp is not None else None,
                    spinweave=res.get("numbers"))

    @staticmethod
    def _backbone_ok(nums: dict) -> bool:
        """the backbone gate: GATES["backbone"] % of the counted residues confident, or else a SpinWeave backbone completeness above GATES["backbone_complete"] %"""
        return nums["pct"] >= GATES["backbone"] or (nums.get("completeness") or 0) > GATES["backbone_complete"]

    def _backbone_gate(self, res: dict, nums: Optional[dict] = None):
        nums = nums or self._backbone_numbers(res)
        if self.st.get("backbone_retry"):
            nums["retry"] = self.st["backbone_retry"]
        self.step_state("backbone", numbers=nums)
        conf, pct = nums["confident"], nums["pct"]
        if not nums["counted"]:
            raise Hold("backbone", "SpinWeave assigned nothing: the data are not enough", nums)
        if not self._backbone_ok(nums):
            raise Hold("backbone", "%d of %d counted residues confident (p >= %.2f): %.0f %% (< %g %%), backbone completeness %s %% (not above %g %%). Below this something is usually wrong with the data or its handling "
                       "(processing, picking, calibration, a spectrum of another sample or temperature): check the spectra and the peak tables before going on%s" % (
                           conf, nums["counted"], GATES["backbone_p"], pct, GATES["backbone"], nums.get("completeness"), GATES["backbone_complete"], self._retry_text()), nums)
        if pct < GATES["backbone"]:
            self._finding("backbone", "warn", "%d of %d counted residues confident (p >= %.2f): %.0f %% (< %g %%), kept: backbone completeness %.1f %% (> %g %%)" % (
                conf, nums["counted"], GATES["backbone_p"], pct, GATES["backbone"], nums["completeness"], GATES["backbone_complete"]))
        return nums

    def _retry_text(self) -> str:
        t = self.st.get("backbone_retry") or []
        if len(t) < 3:
            return ""
        return " (both picking methods tried: %s; kept: %s)" % (", ".join("%s %d / %d" % (r["method"], r["confident"], r["counted"]) for r in t[:2]), t[2]["chosen"])

    def _backbone_retry(self, res: dict, nums: dict, with_side: bool):
        """the backbone below the gate: the HN backbone 3D tables of the other picking method (decoy <-> strip), SpinWeave again, the one with more confident
        residues kept. Which picking gives more confident residues depends on the spectra (a crowded protein or a sparse 15N dimension can favour the strip picking)."""
        from .. import peaktable
        from ..autoassign import service as aas
        from . import picking
        first = self.setup.get("picking") or "decoy"
        other = "strip" if first == "decoy" else "decoy"
        bb = [s_ for s_ in self.used() if s_["kind"] in BACKBONE_KINDS and s_.get("peaks") != "existing"]
        if not bb or self.stopped():
            return res, nums
        root = os.path.join(self.d, "backbone_retry")
        os.makedirs(os.path.join(root, first), exist_ok=True)
        files = lambda j: peaktable.peaks_path(os.path.join(self.copy, j))
        for s_ in bb:
            if os.path.isfile(files(s_["job"])):
                shutil.copy2(files(s_["job"]), os.path.join(root, first, s_["job"] + ".peaks.json"))
        shutil.copy2(aas.result_path(self.copy), os.path.join(root, first, "autoassign.json"))
        self.log("backbone %.0f %% (< %g %%), completeness %s %% with the %s picking: the HN 3D picked by %s picking, SpinWeave again" % (nums["pct"], GATES["backbone"], nums.get("completeness"), first, other))
        self.save(message="backbone below the gate: trying the %s picking" % other)
        got = 0
        if other == "strip":
            sdir = os.path.join(self.copy, picking.STRIP_DIR)
            for s_ in bb:
                f = os.path.join(sdir, s_["job"] + ".peaks.json")
                if os.path.isfile(f):
                    shutil.copy2(f, files(s_["job"]))
                    got += 1
        else:
            from .. import autopick as AK
            got = len(picking.repick(self.copy, bb, {s_["job"]: AK.fdr_for(s_["kind"], "standard") for s_ in bb}, self.log))
        if not got:
            self.log("backbone retry: no %s tables for the HN 3D; the %s tables kept" % (other, first))
            return res, nums
        res2 = self._spinweave(with_side)
        nums2 = self._backbone_numbers(res2)
        tried = [dict(method=first, confident=nums["confident"], counted=nums["counted"], pct=nums["pct"]),
                 dict(method=other, confident=nums2["confident"], counted=nums2["counted"], pct=nums2["pct"])]
        keep2 = nums2["confident"] > nums["confident"]
        if not keep2:
            for s_ in bb:
                f = os.path.join(root, first, s_["job"] + ".peaks.json")
                if os.path.isfile(f):
                    shutil.copy2(f, files(s_["job"]))
            shutil.copy2(os.path.join(root, first, "autoassign.json"), aas.result_path(self.copy))      # saved with the 15N folds already applied
        chosen = other if keep2 else first
        self.st["backbone_retry"] = tried + [dict(chosen=chosen)]
        self.st.setdefault("picking", {})["backbone_method"] = chosen
        self.save()
        text = "backbone picking: %s %d / %d confident (%.0f %%), %s %d / %d (%.0f %%); kept: %s picking for the HN 3D" % (
            first, nums["confident"], nums["counted"], nums["pct"], other, nums2["confident"], nums2["counted"], nums2["pct"], chosen)
        self.log(text)
        self._finding("backbone", "warn", text)
        if keep2:
            return res2, nums2
        return (aas.load_result(self.copy) or {}).get("result") or res, nums

    def s_backbone(self):
        with_side = LEVELS.index(self.setup["level"]) >= 3
        res = self._spinweave(with_side)
        nums = self._backbone_numbers(res)
        if nums["counted"] and not self._backbone_ok(nums) and not self.st.get("backbone_retry"):
            res, nums = self._backbone_retry(res, nums, with_side)
        self.st["spinweave"] = dict(numbers=res.get("numbers"), side=(res.get("sidechain") or {}).get("summary"), with_side=with_side)
        self.save()
        n = self._backbone_gate(res, nums)
        self.log("backbone: %d of %d counted residues confident (%.0f %%), backbone completeness %s %%" % (n["confident"], n["counted"], n["pct"], n.get("completeness")))

    def s_sidechain(self):
        num = (self.st.get("spinweave") or {}).get("numbers") or {}
        atoms, conf = num.get("side_atoms") or 0, num.get("side_confident") or 0
        pct = 100.0 * conf / max(1, atoms)
        nums = dict(atoms=atoms, confident=conf, pct=round(pct, 1), found=num.get("side_found"))
        self.step_state("sidechain", numbers=nums)
        if not atoms:
            raise Hold("sidechain", "no side-chain atoms assigned", nums)
        if pct < GATES["side"]:
            conf, atoms, pct = self._side_retry(nums)
        self.log("side chains: %d of %d atoms confident (%.0f %%; the rest from S2CS)" % (conf, atoms, pct))

    def _side_retry(self, nums: dict):
        """side chains below the gate ("13C rule -> no good
        -> FDR + weak"): every table is picked again step by step (SIDE_LADDER): first the weak 13C-HSQC rule (CLIP contrast 6, a root needs 2 evidences of the TOCSY
        spectra that exist, tocsy_pick.roots_13c), then also the weak FDR targets (autopick.PICK_LEVELS["weak"]); each step with a new SpinWeave run. The ladder stops at the
        first step that passes the gate (more peaks also bring more wrong ones: only as far as needed); when none passes, the run holds with the best (most confident atoms)
        in place."""
        import shutil
        from .. import peaktable
        from ..autoassign import service as aas
        from . import picking
        sp = self.used()
        jobs = [s_["job"] for s_ in sp if s_.get("peaks") != "existing"]
        root = os.path.join(self.d, "side_retry")

        def keep(name):
            d = os.path.join(root, name)
            os.makedirs(d, exist_ok=True)
            for j in jobs:
                f = peaktable.peaks_path(os.path.join(self.copy, j))
                if os.path.isfile(f):
                    shutil.copy2(f, os.path.join(d, j + ".peaks.json"))
            shutil.copy2(aas.result_path(self.copy), os.path.join(d, "autoassign.json"))

        def restore(name):
            d = os.path.join(root, name)
            for j in jobs:
                f = os.path.join(d, j + ".peaks.json")
                if os.path.isfile(f):
                    shutil.copy2(f, peaktable.peaks_path(os.path.join(self.copy, j)))
            shutil.copy2(os.path.join(d, "autoassign.json"), aas.result_path(self.copy))

        self.log("side chains %.0f %% (< %g %%): picking again step by step until the gate is passed" % (nums["pct"], GATES["side"]))
        keep("v0")
        results = [dict(name="standard picking", dir="v0", confident=nums["confident"], atoms=nums["atoms"], found=nums.get("found"), pct=nums["pct"])]
        for k, (name, level, c13) in enumerate(SIDE_LADDER, 1):
            if self.stopped():
                break
            self.save(message="side chains below the gate: %s" % name)
            r = picking.pick_all(self.copy, sp, self.log, self.cancel, method=self.setup.get("picking") or "decoy", workers=max(1, int(self.setup.get("cores") or 4) // 2),
                                 level=level, c13_level=c13, strip_kinds=BACKBONE_KINDS if (self.st.get("picking") or {}).get("backbone_method") == "strip" else ())
            if r["failed"]:
                self.log("picking with %s: failed for %s" % (name, ", ".join(sorted(r["failed"]))))
            res = self._spinweave(True)
            num = res.get("numbers") or {}
            a, c = num.get("side_atoms") or 0, num.get("side_confident") or 0
            results.append(dict(name=name, dir="v%d" % k, level=level, c13=c13, confident=c, atoms=a, found=num.get("side_found"), pct=round(100.0 * c / max(1, a), 1),
                                spinweave=num))
            keep("v%d" % k)
            self.log("side-chain retry, %s: %d of %d atoms confident (%.1f %%), %s found" % (name, c, a, results[-1]["pct"], num.get("side_found")))
            if results[-1]["pct"] >= GATES["side"]:
                break
        passed = [r for r in results if r["pct"] >= GATES["side"]]
        best = passed[0] if passed else max(results, key=lambda r: (r["confident"], r.get("found") or 0))
        restore(best["dir"])
        if best["dir"] != "v0":
            res = json.load(open(aas.result_path(self.copy)))["result"]
            self.st["spinweave"] = dict(numbers=res.get("numbers"), side=(res.get("sidechain") or {}).get("summary"), with_side=True)
            self.st.setdefault("picking", {}).update(level=best.get("level"), c13_rule=best.get("c13"))
        self.st["side_retry"] = [{k: v for k, v in r.items() if k != "spinweave"} for r in results] + [dict(chosen=best["name"])]
        self.step_state("sidechain", numbers=dict(atoms=best["atoms"], confident=best["confident"], pct=best["pct"], found=best.get("found"), retry=self.st["side_retry"]))
        table = "; ".join("%s %d / %d (%.1f %%)" % (r["name"], r["confident"], r["atoms"], r["pct"]) for r in results)
        self._finding("sidechain", "warn", "side chains below %g %% with the standard picking; tried: %s; kept: %s" % (GATES["side"], table, best["name"]))
        if not passed:
            raise Hold("sidechain", "side chains below %g %% after the retry (%s); the best (%s) is in place: continue with it, or check the side-chain spectra "
                       "(processing, mixing times) and their peak tables" % (GATES["side"], table, best["name"]), dict(atoms=best["atoms"], confident=best["confident"],
                                                                                                                      pct=best["pct"], found=best.get("found"), retry=self.st["side_retry"]))
        return best["confident"], best["atoms"], best["pct"]

    def _noe_lists(self):
        """every NOESY for autoNOE and the structure: the 3D, the parts of an SM-NOESY and the 4D, duplicates of one kind included (one restraint per proton
        pair is made from all of them); the side-chain step keeps one list per kind. Left out: the dropped ones and those of other conditions"""
        roles = self.st.get("roles") or {}
        dropped = set(self.st.get("dropped") or [])
        return [dict(job=s["job"], kind=s["kind"]) for s in self.setup["spectra"] if s.get("kind") in NOE_KINDS and s["job"] not in dropped
                and roles.get(s["job"], "primary") in ("primary", "backup", "check")]

    def s_noe(self):
        from ..autonoe import service as ano
        tpl = self.setup["template"]
        self.save(message="autoNOE")
        self._backup(ano.result_path(self.copy))
        out = ano.run(self.copy, dict(source="spinweave", lists=self._noe_lists(), structure=dict(text=tpl["text"], name=tpl.get("name", ""), source="crystal")))
        sm = out["result"]["summary"]
        nres = max(1, len(self.setup["sequence"]))
        per, lr = sm["assigned"] / nres, (sm.get("ranges") or {}).get("long", 0) / nres
        nums = dict(assigned=sm["assigned"], per_residue=round(per, 1), long=(sm.get("ranges") or {}).get("long"), long_per_residue=round(lr, 2), ranges=sm.get("ranges"))
        self.step_state("noe", numbers=nums)
        if per < GATES["noe_hold"] or lr < GATES["lr_hold"]:
            raise Hold("noe", "%.1f NOEs per residue (hold below %g), %.2f long-range per residue (hold below %g)" % (per, GATES["noe_hold"], lr, GATES["lr_hold"]), nums)
        if per < GATES["noe_warn"]:
            self._finding("noe", "warn", "%.1f NOEs per residue (fewer than %g)" % (per, GATES["noe_warn"]))
        self.log("autoNOE: %d NOEs assigned (%.1f per residue, %d long-range)" % (sm["assigned"], per, nums["long"] or 0))

    def s_cnnshift(self):
        """CNNShift on the SpinWeave shifts: the result goes to the CNNShift page (structure/cnnshift.json), where
        5a reads its torsion windows"""
        from ..structure import service as csn
        pl = csn.project_list(self.copy, "spinweave")
        tpl = self.setup.get("template") or {}
        body = dict(sequence=pl["sequence"], first_residue=pl["first"], lists=[dict(name=pl["name"], text=pl["text"], format=pl["format"])],
                    structure=dict(text=tpl["text"], name=tpl.get("name", "")) if tpl.get("text") else None)
        self._backup(csn.result_path(self.copy))

        def run_cnn(body):
            self.save(message="CNNShift on %d SpinWeave shifts" % (pl.get("n_atoms") or 0))
            csn.start(self.copy, body)
            while True:
                pr = csn.progress()
                if pr["state"] in ("done", "error") or self.stopped():
                    break
                self.save(message="CNNShift: %s (%.0f %%)" % (pr.get("label", ""), 100 * float(pr.get("fraction") or 0)))
                time.sleep(2)
            if not self.stopped() and pr["state"] != "done":
                raise Hold("cnnshift", "CNNShift failed: %s" % pr.get("error"))
            return pr
        pr = run_cnn(body)
        if self.stopped():
            return
        # the residues CNNShift finds atypical: each alternative of the assignment against its -6 .. +6 neighbours (autoassign/recheck.py; author CNNShift
        # points at the residue, it does not guide the assignment); a resolved residue changes the SpinWeave shifts, and CNNShift runs once more on them
        from ..autoassign import service as aas
        recs = aas.recheck_cnnshift(self.copy)
        for r in recs:
            self.log("recheck %s%d (CNNShift: %s): %s%s" % (r["aa"], r["residue"], r["label"], r["status"], (" - CA %.2f -> %.2f" % (r["old"]["CA"] or 0, r["new"]["CA"]) if r.get("new") else "") + (", " + r["note"] if r.get("note") else "")))
            if r["status"] == "unresolved":
                self._finding("cnnshift", "warn", "%s%d: CNNShift %s, and no single candidate fits its neighbours: check it by hand" % (r["aa"], r["residue"], r["label"]))
        if any(r["status"] == "changed" for r in recs):
            pl = csn.project_list(self.copy, "spinweave")
            body = dict(body, lists=[dict(name=pl["name"], text=pl["text"], format=pl["format"])])
            pr = run_cnn(body)
            if self.stopped():
                return
        res = (csn.load_result(self.copy) or {}).get("result") or {}
        rows = res.get("residues") or []
        n_t = sum(1 for r in rows if r.get("phi_cs") is not None and r.get("psi_cs") is not None)
        n = max(1, len(self.setup["sequence"]))
        nums = dict(residues=len(rows), with_torsions=n_t, share=round(n_t / n, 2))
        self.step_state("cnnshift", numbers=nums)
        if n_t / n < GATES["cnn_min"]:
            self._finding("cnnshift", "warn", "CNNShift gave torsions for %d of %d residues (fewer than %.0f %%)" % (n_t, n, 100 * GATES["cnn_min"]))
        self.log("CNNShift: torsions for %d of %d residues (%.0f s)" % (n_t, n, pr.get("seconds") or 0))

    def _run5(self, mode: str):
        """an OpenMM run (5a refinement or 5b ab initio, 200 ps) to its end; returns (run, FINAL summary)"""
        from ..structure.calc3d import service as c3d
        tpl = self.setup["template"]
        dv = structure_device(len(self.setup["sequence"]))
        if not dv["gpu"]:
            self._finding("structure", "warn", dv["note"])
        if not dv["gpu"] and mode == "abinitio":
            raise Hold("structure", "OpenMM ab initio needs a GPU (a stretched chain is folded in 50 to 200 ps per conformer, far too slow on a CPU): choose OpenMM refinement")
        st = c3d.start(self.copy, dict(structure=dict(text=tpl["text"], name=tpl.get("name", "")), lists=self._noe_lists(), source="spinweave", size=dv["size"],
                                       device=dv["device"], cpus=dv.get("cpus", 1), ps=STRUCTURE_PS, mode=mode, title="autoPilot " + os.path.basename(self.d),
                                       noematch=bool(self.setup.get("noematch"))))
        run = st["run"]
        self.st["structure_run"] = run
        self.save(message="%s %s started" % ("OpenMM ab initio" if mode == "abinitio" else "OpenMM refinement", run))
        while True:
            if self.stopped():
                try:
                    c3d.stop(self.copy)
                except Exception:
                    pass
                return run, None
            s = c3d.status(self.copy, run) or {}
            if s.get("state") in ("done", "error", "cancelled"):
                break
            pr = s.get("progress") or {}
            here = ("%s: %s / %s conformers" % (s.get("stage_label") or s.get("stage", ""), pr.get("done", "?"), pr.get("total", "?"))) if pr.get("total") else (s.get("stage_label") or s.get("stage", ""))
            self.save(message="%s · %s (all stages: %s / %s) · %s" % ("OpenMM ab initio" if mode == "abinitio" else "OpenMM refinement", here, s.get("done_conformers", "?"),
                                                                     s.get("planned_conformers", "?"), (s.get("message") or "")[:120]))
            time.sleep(10)
        if s.get("state") != "done":
            raise Hold("structure", "the OpenMM run ended: %s" % s.get("message", s.get("state")))
        return run, (_read(os.path.join(c3d.root(self.copy), run, "FINAL"), "summary.json", {}) or {})

    def s_structure(self):
        method = self.setup.get("structure_method") or "refine"
        run, fin = self._run5("abinitio" if method == "abinitio" else "template")
        if fin is None:
            return
        ev = ((fin.get("A") or {}).get("evaluation") or {})
        prec = ((ev.get("ensemble_vs_lowest_energy") or {}).get("bb_core") or [None])[0]
        vt = ((ev.get("vs_template_lowest20") or {}).get("bb_core") or [None])[0]
        nums = dict(method=METHODS[method], precision=round(prec, 2) if prec is not None else None, n_noe=fin.get("n_noe"), tm_top10=round(ev["tm_top10"], 2) if ev.get("tm_top10") is not None else None,
                    rmsd_to_template=round(vt, 2) if vt is not None else None, run=run, note="TM / RMSD to the template are reported, not a gate")
        self.step_state("structure", numbers=nums)
        if prec is None:
            raise Hold("structure", "the structure run finished without the precision of the ensemble", nums)
        if prec > GATES["precision"]:
            raise Hold("structure", "the backbone precision of the ordered core is %.2f A (hold above %g A)" % (prec, GATES["precision"]), nums)
        self.log("%s: precision %.2f A, %s NOEs; TM to the template %.3f (report only)" % (METHODS[method], prec, fin.get("n_noe"), ev.get("tm_top10") or 0))

    # ---------------------------------------------------------------- failures and findings
    def _backup(self, path: str):
        """keep a result before a step replaces it (backup(): once per run), recorded in the state"""
        b = backup(path, self.tag)
        if b:
            self.st.setdefault("backups", [])
            if b not in self.st["backups"]:
                self.st["backups"].append(b)
                self.log("kept %s as %s" % (os.path.relpath(path, self.project), os.path.basename(b)))

    def _finding(self, step: str, level: str, text: str):
        self.st.setdefault("warnings", []).append(dict(step=step, level=level, text=text))
        self.save()

    def _fail(self, s: dict, step: str, why: str, needed=None):
        """a spectrum failed: at processing a backup (a nearly identical duplicate) replaces it; else, needed by a later step of the level (no other spectrum of its group
        left) -> hold, not needed -> dropped with a warning"""
        roles = self.st.setdefault("roles", {})
        self.st.setdefault("dropped", []).append(s["job"])
        backups = [b for b in self.setup["spectra"] if b["kind"] == s["kind"] and roles.get(b["job"]) == "backup" and b["job"] not in self.st["dropped"]]
        if step == "process" and backups:
            b = backups[0]
            roles[b["job"]] = "primary"
            roles[s["job"]] = "failed"
            self._finding(step, "warn", "job %s (%s) failed (%s): replaced by its backup %s" % (s["job"], s["kind"], why, b["job"]))
            self.backup_pending = True
            return
        g = _needed_group(self.setup["level"], s.get("kind") or "")
        if g and not any(x["kind"] in g[1] for x in self.used()):
            raise Hold(step, "job %s (%s) failed: %s; a later step needs it (no other %s left)" % (s["job"], s.get("kind"), why, g[0]))
        self._finding(step, "warn", "job %s (%s) failed: %s; %s: dropped" % (s["job"], s.get("kind"), why, "another spectrum of its group remains" if g else "not required at this level, the run continues without it"))

    # ---------------------------------------------------------------- driver
    def go(self, start_at: Optional[str] = None):
        try:
            level = self.setup["level"]
            names = [n for n, lv, _ in STEPS if LEVELS.index(lv) <= LEVELS.index(level)]
            if start_at:
                names = names[names.index(start_at):]
            self.save(state="running", hold=None)
            for name in names:
                if self.stopped():
                    break
                self.step_state(name, status="running", started=time.strftime("%H:%M:%S"))
                self.save(step=name, message=dict((n, t) for n, _, t in STEPS)[name])
                t0 = time.time()
                getattr(self, "s_" + name)()
                if getattr(self, "backup_pending", False) and name == "process":
                    self.backup_pending = False
                    self.s_process()                                    # the backup that replaced a failed spectrum (the others are done already)
                if self.stopped():
                    break
                warned = any(w["step"] == name for w in self.st.get("warnings") or [])
                self.step_state(name, status="warn" if warned else "pass", seconds=round(time.time() - t0, 1))
            if self.stopped():
                for st_ in self.st.get("steps") or []:
                    if st_.get("status") == "running":
                        st_["status"] = "stopped"
                self.save(state="stopped", message="stopped by the user")
            else:
                self.save(state="done", message="finished (level %s: %s)" % (level, LEVEL_NAMES[level]))
        except Hold as h:
            self.step_state(h.step, status="hold", reason=h.reason)
            self.save(state="hold", hold=dict(step=h.step, reason=h.reason, numbers=h.numbers), message="on hold: " + h.reason)
            self.log("HOLD at %s: %s" % (h.step, h.reason))
        except Exception as e:
            if self.stopped():
                self.save(state="stopped", message="stopped by the user")
            else:
                self.save(state="error", message="%s: %s" % (type(e).__name__, e), trace=traceback.format_exc()[-3000:])
                self.log("ERROR: %s: %s" % (type(e).__name__, e))
        finally:
            with _LOCK:
                _LIVE.pop(self.d, None)


def _thread(project: str, d: str, target):
    cancel = threading.Event()
    with _LOCK:
        _LIVE[d] = dict(cancel=cancel)
    R = _Run(project, d, cancel)
    t = threading.Thread(target=target, args=(R,), daemon=True)
    with _LOCK:
        _LIVE[d]["thread"] = t
    t.start()
    return R


def _busy(project: str) -> Optional[str]:
    with _LOCK:
        for d in _LIVE:
            if os.path.dirname(d) == root(project):
                return os.path.basename(d)
    return None


def start(project: str, body: dict) -> dict:
    """``body``: sequence, first, tag, template {name, text} (else the project's), level, spectra [{job, kind, process: existing | auto, peaks: existing | auto}]"""
    from .. import projects
    from ..autoassign import service as aas
    if not project:
        raise ValueError("autoPilot works in a project")
    b = _busy(project)
    if b:
        raise ValueError("an autoPilot run is already active in this project (%s): stop it first" % b)
    level = body.get("level") or "c"
    if level not in LEVELS:
        raise ValueError("level: a-f")
    spectra = [dict(job=str(s["job"]), kind=s.get("kind") or "", process=s.get("process") or "auto", peaks=s.get("peaks") or "auto") for s in body.get("spectra") or [] if s.get("job")]
    if not spectra:
        raise ValueError("tick at least one spectrum")
    for s in spectra:
        aas._expdir(project, s["job"])
    tpl = body.get("template") or projects.template_text(project) or {}
    if body.get("noematch_prior"):                                          # a message now, not after the picking: the prior needs the NOESY tables and a structure
        miss = []
        if LEVELS.index(level) < 3:
            miss.append("a level with the side-chain step (d or higher): the NOESY tables are picked there")
        kinds = {s_.get("kind") for s_ in spectra}
        if all(kinds):                                                    # kinds not given yet are found by autoPilot later; SpinWeave's run then checks them
            miss += ["a %s spectrum" % lab for k, lab in (("HSQC13C", "13C-HSQC"), ("NOESY", "15N-NOESY-HSQC"), ("NOESY13C", "13C-NOESY-HSQC")) if k not in kinds]
        if not tpl.get("text"):
            miss.append("a template structure")
        if miss:
            raise ValueError("NOEmatch prior needs: " + "; ".join(miss) + " (untick it to run without)")
    setup = dict(sequence=aas.clean_sequence(body.get("sequence", "")), first=int(body.get("first") or 1), tag=body.get("tag") or "", template=tpl if tpl.get("text") else None,
                 level=level, parallel=max(1, int(body.get("parallel") or suggested_parallel())),
                 structure_method=body.get("structure_method") if body.get("structure_method") in METHODS else "refine",
                 noematch=bool(body.get("noematch")),                     # (TEST, off by default): the autoNOE + NOEmatch consensus in the structure step
                 noematch_prior=bool(body.get("noematch_prior")),         # off by default: NOEmatch's amide placements as a soft prior of SpinWeave (noematch/prior.py)
                 hn_region=_region(body.get("hn_region")),
                 cores=max(1, min(int(body.get("cores") or __import__("pheasant_nmr.parallel", fromlist=["max_workers"]).max_workers()), os.cpu_count() or 1)), spectra=spectra, created=time.strftime("%Y-%m-%dT%H:%M:%S"), version=__import__("pheasant_nmr").__version__, gates=GATES)
    name = "run-" + time.strftime("%Y%m%d-%H%M%S")
    d = os.path.join(root(project), name)
    os.makedirs(d)
    _write(d, "setup.json", setup)
    _write(d, "state.json", dict(state="checking", message="checking the spectra, please wait", level=level, steps=[], created=setup["created"]))

    def work(R: _Run):
        try:
            pa = preanalysis(project, R.setup)
            _write(R.d, "setup.json", R.setup)                              # the reuse choices may have been switched to auto, the level capped
            lvl = R.setup["level"]
            mname = METHODS.get(R.setup.get("structure_method") or "refine", "OpenMM refinement")
            steps = [dict(name=n, title=("Structure (%s)" % mname) if n == "structure" else t, status="pending") for n, lv, t in STEPS if LEVELS.index(lv) <= LEVELS.index(lvl)]
            roles = {}
            for g in pa["groups"]:
                for j in g["jobs"]:
                    roles[j] = "primary" if j == g["primary"] else ("check" if g["cls"] == "complementary" else "unused" if g["cls"] == "conditions" else "backup")
            for j in pa["temperature"]:
                roles[j] = "temperature"
            R.save(findings=pa["findings"], groups=pa["groups"], temperature=pa["temperature"], reference=pa["reference"], expected_amides=pa["expected_amides"], roles=roles, steps=steps, level=lvl)
            if R.stopped():
                R.save(state="stopped", message="stopped by the user")
                return
            if any(f["level"] == "hold" for f in pa["findings"]):
                R.save(state="needs_choice", message="the pre-analysis found problems that must be fixed (see the findings)", blocked=True)
                return
            if any(f["level"] == "choice" for f in pa["findings"]):
                R.save(state="needs_choice", message="confirm the choices of the pre-analysis, then the run starts")
                return
            R.go()
        except Exception as e:
            R.save(state="error", message="%s: %s" % (type(e).__name__, e), trace=traceback.format_exc()[-3000:])
        finally:
            with _LOCK:
                _LIVE.pop(R.d, None)
    _thread(project, d, work)
    return status(project, name)


def confirm(project: str, run: str, body: dict) -> dict:
    """the user's answers to the pre-analysis: ``primary`` {kind: job}, ``use_temperature`` [jobs] (the others at another temperature are left out), ``drop`` [jobs]"""
    d = _run_dir(project, run)
    if not d:
        raise ValueError("no such run")
    st = _read(d, "state.json", {})
    if st.get("state") != "needs_choice":
        raise ValueError("this run is not waiting for choices (%s)" % st.get("state"))
    if st.get("blocked"):
        raise ValueError("the pre-analysis found problems that a choice cannot fix (see the findings): change the setup and start a new run")
    setup = _read(d, "setup.json", {})
    roles = dict(st.get("roles") or {})
    for g in st.get("groups") or []:
        p = (body.get("primary") or {}).get(g["kind"]) or g["primary"]
        if p not in g["jobs"]:
            raise ValueError("primary of %s: one of %s" % (g["kind"], ", ".join(g["jobs"])))
        for j in g["jobs"]:
            roles[j] = "primary" if j == p else ("check" if g["cls"] == "complementary" else "unused" if g["cls"] == "conditions" else "backup")
    use_t = set(body.get("use_temperature") or [])
    for j in st.get("temperature") or []:
        roles[j] = "primary" if j in use_t else "unused"
    drop = set(body.get("drop") or [])
    setup["spectra"] = [s for s in setup["spectra"] if s["job"] not in drop and (s.get("kind") or "")]
    _write(d, "setup.json", setup)
    st.update(roles=roles, state="running", message="starting", choices=body)
    _write(d, "state.json", st)

    def work(R: _Run):
        R.go()
    _thread(project, d, work)
    return status(project, os.path.basename(d))


def choose_sign(project: str, run: str, job: str, choice: str) -> dict:
    """the A / B answer for a spectrum the process step held on: remembered for its pulse program (settings.sign_choice, as the page's checkbox does), then the
    process step is retried (the spectrum is processed again with the choice)"""
    from .. import settings
    d = _run_dir(project, run)
    if not d:
        raise ValueError("no such run")
    st = _read(d, "state.json", {})
    items = (((st.get("hold") or {}).get("numbers") or {}).get("choose") or [])
    it = next((c for c in items if str(c.get("job")) == str(job)), None)
    if it is None:
        raise ValueError("job %s is not waiting for a sign choice" % job)
    settings.save_sign_choice(it.get("pulprog") or "", choice)
    _log(d, "sign of job %s (%s, %s) chosen: %s (remembered for the pulse program)" % (job, it.get("kind"), it.get("pulprog"), choice))
    rest = [c for c in items if str(c.get("job")) != str(job)]
    if rest:                                                             # more spectra to choose for: the run waits
        st["hold"]["numbers"]["choose"] = rest
        _write(d, "state.json", st)
        return status(project, os.path.basename(d))
    return resume(project, run, "retry")


def resume(project: str, run: str, mode: str) -> dict:
    """a run on hold: ``retry`` the step that held, or ``continue`` anyway (recorded) from the next one"""
    d = _run_dir(project, run)
    if not d:
        raise ValueError("no such run")
    if _busy(project):
        raise ValueError("an autoPilot run is active in this project")
    st = _read(d, "state.json", {})
    if st.get("state") not in ("hold", "stopped", "error"):
        raise ValueError("this run is not on hold (%s)" % st.get("state"))
    setup = _read(d, "setup.json", {})
    names = [n for n, lv, _ in STEPS if LEVELS.index(lv) <= LEVELS.index(setup["level"])]
    cur = (st.get("hold") or {}).get("step") or next((s["name"] for s in st.get("steps") or [] if s.get("status") in ("running", "pending", "hold")), names[0])
    if mode == "continue":
        st.setdefault("overrides", []).append(dict(step=cur, reason=(st.get("hold") or {}).get("reason"), when=time.strftime("%Y-%m-%dT%H:%M:%S")))
        for s in st.get("steps") or []:
            if s["name"] == cur:
                s["status"] = "overridden"
        i = names.index(cur) + 1
        if i >= len(names):
            st.update(state="done", message="finished (the last hold continued anyway)", hold=None)
            _write(d, "state.json", st)
            return status(project, os.path.basename(d))
        nxt = names[i]
    elif mode == "retry":
        nxt = cur
    else:
        raise ValueError("mode: retry | continue")
    st.update(state="running", hold=None, message="resuming at " + nxt)
    _write(d, "state.json", st)
    _thread(project, d, lambda R: R.go(start_at=nxt))
    return status(project, os.path.basename(d))


def stop(project: str, run: Optional[str] = None) -> dict:
    d = _run_dir(project, run)
    if not d:
        raise ValueError("no such run")
    with _LOCK:
        live = _LIVE.get(d)
    if live:
        live["cancel"].set()
        st = _read(d, "state.json", {})
        st.update(message="stopping …")
        _write(d, "state.json", st)
    else:
        st = _read(d, "state.json", {})
        if st.get("state") in ("needs_choice", "hold", "checking", "running"):
            st.update(state="stopped", message="stopped by the user")
            _write(d, "state.json", st)
    return status(project, os.path.basename(d))


def writeback(project: str, run: str, action: str) -> dict:
    """after a finished run: ``save`` writes the assignment into
    the peak tables of the run's spectra, as the Write back buttons do - SpinWeave (backbone and side chains, p >= 0.5) and, from level e, autoNOE (the NOE partners);
    each table is copied first (before-spinweave/, before-autonoe/); ``skip`` records the choice. Either is written into the run."""
    d = _run_dir(project, run)
    if not d:
        raise ValueError("no such run")
    st = _read(d, "state.json", {})
    if st.get("state") != "done":
        raise ValueError("the run is not finished (%s)" % st.get("state"))
    setup = _read(d, "setup.json", {})
    when = time.strftime("%Y-%m-%dT%H:%M:%S")
    if action == "skip":
        st["writeback"] = dict(action="skipped", when=when)
    elif action == "save":
        from ..autoassign import service as aas
        L = LEVELS.index(setup.get("level") or "c")
        if L < 2:
            raise ValueError("this run did not assign anything (level %s)" % setup.get("level"))
        w1 = aas.writeback(project, dict(mode="preserve", min_p=0.5))
        wb = dict(action="saved", when=when, spinweave=dict(labelled=w1.get("labelled"), preserved=w1.get("preserved"), replaced=w1.get("replaced")))
        if L >= 4:
            try:
                from ..autonoe import service as ano
                w2 = ano.writeback(project, dict(mode="preserve", min_p=0.5))
                wb["autonoe"] = dict(labelled=w2.get("labelled"), preserved=w2.get("preserved"), replaced=w2.get("replaced"))
            except Exception as e:
                wb["autonoe"] = dict(error="%s: %s" % (type(e).__name__, e))
        st["writeback"] = wb
    else:
        raise ValueError("action: save | skip")
    _write(d, "state.json", st)
    return status(project, os.path.basename(d))


def status(project: str, run: Optional[str] = None) -> Optional[dict]:
    d = _run_dir(project, run)
    if not d:
        return None
    st = _read(d, "state.json", {}) or {}
    with _LOCK:
        live = d in _LIVE
    if st.get("state") in ("checking", "running") and not live:              # the server stopped while it ran
        st.update(state="stopped", message="the server stopped while the run was active: resume it")
        _write(d, "state.json", st)
    st["run"] = os.path.basename(d)
    st["live"] = live
    setup = _read(d, "setup.json", {}) or {}
    st["setup"] = dict(level=setup.get("level"), spectra=setup.get("spectra"), sequence_length=len(setup.get("sequence") or ""), template=(setup.get("template") or {}).get("name"))
    return st
