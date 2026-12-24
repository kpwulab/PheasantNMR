"""NOEmatch amide placements as a soft prior of SpinWeave (option ``noematch_prior`` of the SpinWeave run and of autoPilot; off by default).

What it does, in this order:
  1. ``check``: the inputs are there (15N-HSQC of the run, 13C-HSQC, 15N-NOESY and 13C-NOESY tables of the project, a structure as the source of the expected shifts, the
     NOEmatch model, a Python with torch, OpenMM for the hydrogens of the template). Missing parts are named; nothing is started with part of the data.
  2. ``labels``: NOEmatch (``run_case``: root filter ``ridge+ridge15``, graph matching with a dust-bin, one-to-one decoding by the Hungarian method) puts the 15N-HSQC roots
     on amide protons of the template. Every amide placement becomes a label (15N, 1H of the root, position in the sequence). The label of the FIRST residue of the sequence is
     never used (SpinWeave leaves residue 1 out of the search and adds it afterwards; a label must not change that). The probability of NOEmatch is kept for the report only:
     it is neither a threshold nor a weight.
  3. ``service.run`` hands the labels to SpinWeave as ``soft_xy`` (the same mechanism as ``prior_assignment = consider``): the energy of that residue at that root is lowered by
     ``soft_bonus`` (5, the default of ``run_backbone``; not an option) and the experimental evidence can overrule it. Labels never touch the peak tables of the project; a
     label that falls on a root or a residue the person assigned by hand (and asked to be used) is dropped.
  4. ``report``: after the run, what happened to each label (agreed, conflicting, not placed) with NOEmatch's own probability and SpinWeave's probabilities kept apart.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
import time
from typing import Callable, List, Optional

import numpy as np

ROOT_FILTER = "ridge+ridge15"
SEED = 0                                              # the hydrogens of the template are added with random numbers: fixed, so that a run can be repeated
NEEDED = (("HSQC", "15N-HSQC (the list ticked as 15N-HSQC)"), ("HSQC13C", "13C-HSQC"), ("NOESY", "15N-NOESY-HSQC"), ("NOESY13C", "13C-NOESY-HSQC"))
MATCH_N, MATCH_H, MATCH_D2 = 0.3, 0.03, 4.0           # the radius SpinWeave uses to find the root of a given assignment (backbone.py)


def _protein_only(text: str) -> str:
    """the ATOM records of a PDB file (waters, ligands and header records out): PDBFixer stops at some headers ("missing entity_type"), and only the protein is a template"""
    keep = ("ATOM", "TER", "MODEL", "ENDMDL", "END")
    return "\n".join(l for l in text.splitlines() if l.startswith(keep)) + "\n"


def work_dir(project: str) -> str:
    return os.path.join(project, "PheasantNMR", "noematch_prior")


def bonus() -> float:
    """the soft bonus SpinWeave uses for a considered assignment (the default of ``run_backbone``)"""
    import inspect
    from ..autoassign.backbone import run_backbone
    return float(inspect.signature(run_backbone).parameters["soft_bonus"].default)


def find_inputs(project: str, body: dict) -> dict:
    """``dict(jobs={kind: [job, ...]}, missing=[text], notes=[text])``: for every kind the lists the person ticked for this run win; otherwise the one table of that kind in the
    project; more than one table of a kind without a choice is a problem that is named"""
    from ..autoassign import service as aas
    chosen = body.get("lists") or []
    tabs = aas.list_tables(project).get("jobs") or []
    jobs, missing, notes = {}, [], []
    given = (body.get("options") or {}).get("noematch_inputs") or {}             # explicit: {"HSQC13C": job, "NOESY": job, "NOESY13C": job} (autoPilot, scripts)
    for kind, label in NEEDED:
        pick = [given[kind]] if isinstance(given.get(kind), str) else list(given.get(kind) or [])
        pick = pick or [c["job"] for c in chosen if c.get("kind") == kind]
        if pick:
            jobs[kind] = pick
            continue
        cand = [t["job"] for t in tabs if t.get("kind") == kind]
        if len(cand) > 1:                                    # the lists ticked the last time in the SpinWeave tab decide between several tables of one kind
            use = (aas.load_setup(project) or {}).get("use") or {}              # {job: ticked}
            narrowed = [c for c in cand if use.get(c)]
            if len(narrowed) == 1:
                notes.append("%s: job %s (the one ticked in the saved setup of the SpinWeave tab)" % (label, narrowed[0]))
                jobs[kind] = narrowed
                continue
        if len(cand) == 1:
            jobs[kind] = cand
            notes.append("%s: job %s (found in the project)" % (label, cand[0]))
        elif not cand:
            missing.append("%s: no saved peak table of this kind in the project" % label)
        else:
            missing.append("%s: %d tables (%s): tick the one to use in the list of spectra" % (label, len(cand), ", ".join(cand)))
    return dict(jobs=jobs, missing=missing, notes=notes)


def check(project: str, body: dict) -> dict:
    """``dict(ok, missing=[...], notes=[...], inputs={kind: [job]}, model)``: can the prior be made for this run? (a message now, not after minutes)"""
    from . import service as NM
    r = find_inputs(project, body)
    missing = list(r["missing"])
    pr = body.get("predictor") or {}
    if pr.get("type") != "structure" or not (pr.get("text") or "").strip():
        missing.append("structure: the expected shifts must come from a structure (PDB / mmCIF); it is also the template of NOEmatch")
    ms = NM.models()
    if not ms:
        missing.append("model: no NOEmatch model file (NOEmatch*.pt) in " + ", ".join(NM.search_dirs()))
    tp = NM.torch_python()
    if not tp["ok"]:
        missing.append("torch: " + tp["install"])
    env = _openmm_env()
    if not env["ok"]:
        missing.append("OpenMM: " + env["install"])
    return dict(ok=not missing, missing=missing, notes=r["notes"], inputs=r["jobs"], model=[os.path.basename(m) for m in ms])


def _openmm_env() -> dict:
    """the Python that has OpenMM and pdbfixer (it adds the hydrogens to the template): the one of the structure calculation (PHEASANT_OPENMM_PYTHON, this Python, a known one)"""
    from ..structure.calc3d import service as C3
    return C3.environment()


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def labels(project: str, body: dict, seq: str, first: int, hsqc_job: str, log: Callable = print) -> dict:
    """run NOEmatch and return ``dict(labels=[(15N, 1H, position)], info=dict(...), placements=[...])``; raises ValueError (clear text) when the inputs are not complete or
    NOEmatch fails. ``position`` counts from 0 along the sequence (the construct as given, not the residue numbers). With the option ``noematch_reuse`` (the folder of an
    earlier NOEmatch run, e.g. a copy of ``work_dir`` kept with a result) nothing is run: the labels of that run are used (to repeat an analysis exactly)."""
    from . import service as NM
    from ..autoassign import service as aas
    t0 = time.time()
    reuse = (body.get("options") or {}).get("noematch_reuse")
    if reuse:
        labs, placements, n_first = _read_run(reuse, first)
        summ = {}
        try:
            summ = json.load(open(os.path.join(reuse, "assignment_summary.json")))
        except (OSError, ValueError):
            pass
        info = dict(enabled=True, source="reused: " + reuse, model=summ.get("models"), root_filter=ROOT_FILTER, seed=None, bonus=bonus(), hsqc_job=hsqc_job,
                    placements=len(placements), excluded_first_residue=n_first, noematch_seconds=round(time.time() - t0, 1), summary={k: summ[k] for k in ("amide", "NH2/indole", "CH") if k in summ})
        return dict(labels=labs, info=info, placements=placements)
    chk = check(project, body)
    if not chk["ok"]:
        raise ValueError("NOEmatch prior cannot be used:\n  - " + "\n  - ".join(chk["missing"]))
    jobs = find_inputs(project, body)["jobs"]
    out = work_dir(project)
    shutil.rmtree(out, ignore_errors=True)                  # one folder, made again at every run: labels cannot pile up
    os.makedirs(out)
    pr = body["predictor"]
    ext = os.path.splitext(pr.get("name") or "")[1].lower()
    tpl = os.path.join(out, "template" + (ext if ext in (".pdb", ".cif", ".mmcif", ".ent") else ".pdb"))
    with open(tpl, "w") as fh:
        fh.write(_protein_only(pr["text"]) if tpl.endswith((".pdb", ".ent")) else pr["text"])
    C = dict(name="noematch_prior", out=out, seq=seq, first=first, template=tpl, root_filter=ROOT_FILTER, seed=SEED,
             hsqc15=aas._expdir(project, hsqc_job), hsqc13=aas._expdir(project, jobs["HSQC13C"][0]),
             noesy15=[aas._expdir(project, j) for j in jobs["NOESY"]], noesy13=[aas._expdir(project, j) for j in jobs["NOESY13C"]])
    try:
        res = NM.run_case(C, log=log, prep_python=_openmm_env()["python"])
    except Exception as e:
        raise ValueError("NOEmatch failed, the prior is NOT used and no assignment was made: %s" % str(e)[:400]) from e
    model = (res.get("summary") or {}).get("models") or []
    mp = next((m for m in NM.models() if os.path.basename(m) in model), None)
    labs, placements, n_first = _read_run(out, first)
    info = dict(enabled=True, source="NOEmatch run", model=model, model_md5=_md5(mp) if mp else None, root_filter=ROOT_FILTER, seed=SEED, bonus=bonus(),
                inputs={k: v for k, v in jobs.items()}, hsqc_job=hsqc_job, template=os.path.basename(pr.get("name") or tpl),
                placements=len(placements), excluded_first_residue=n_first, noematch_seconds=round(time.time() - t0, 1),
                summary={k: res["summary"][k] for k in ("amide", "NH2/indole", "CH") if k in res["summary"]}, work_dir=os.path.relpath(out, project))
    return dict(labels=labs, info=info, placements=placements)


def _read_run(out: str, first: int) -> tuple:
    """(labels, placements, n_first) from the case.npz and assignment.csv of a NOEmatch run: every amide proton placement; the one of the first residue is listed, not used"""
    D = np.load(os.path.join(out, "case.npz"), allow_pickle=False)
    roots = D["roots"]
    placements, labs, n_first = [], [], 0
    with open(os.path.join(out, "assignment.csv")) as fh:
        for a in csv.DictReader(fh):
            if a["kind"] != "amide" or not a["node"].endswith(":H"):
                continue
            pos = int(a["node"].split(":")[0]) - 1          # position in the sequence, from 0 (node keys count from 1)
            i = int(a["root"])
            rec = dict(root=i, N=round(float(roots[i, 1]), 3), H=round(float(roots[i, 2]), 4), position=pos, residue=pos + first, p_noematch=float(a["p"]), used=True, why="")
            if pos == 0:
                rec.update(used=False, why="first residue of the sequence (never used as a label)")
                n_first += 1
            else:
                labs.append((rec["N"], rec["H"], pos))
            placements.append(rec)
    return labs, placements, n_first


def without_conflicts(labs: List[tuple], manual: List[tuple]) -> tuple:
    """the labels that do not collide with an assignment the person made (and asked to be used): the same residue, or the same root (SpinWeave's matching radius). Returns
    (kept, dropped)"""
    kept, dropped = [], []
    for n, h, pos in labs:
        hit = any(m_pos == pos or ((n - m_n) / MATCH_N) ** 2 + ((h - m_h) / MATCH_H) ** 2 <= MATCH_D2 for m_n, m_h, m_pos in manual)
        (dropped if hit else kept).append((n, h, pos))
    return kept, dropped


def report(pack: dict, kept: List[tuple], dropped: List[tuple], prior_check: Optional[list], first: int) -> dict:
    """the diagnostics of the run: counts, and for every label NOEmatch's probability next to what SpinWeave did with it (agree = SpinWeave places that residue on that root;
    conflict = the experimental evidence put the root on another residue; not placed = the root was left without a residue). SpinWeave's own confidence is not changed."""
    info = dict(pack["info"])
    pc = {int(x["given"]): x for x in (prior_check or []) if x.get("how") == "considered"}
    by_pos = {p["position"]: p for p in pack["placements"]}
    rows = []
    n = dict(agree=0, conflict=0, not_placed=0)
    keys = {(x[2]) for x in kept}
    for pos in sorted(keys):
        x, p = pc.get(pos), by_pos[pos]
        st = (x or {}).get("status", "not placed")
        n[st.replace(" ", "_")] = n.get(st.replace(" ", "_"), 0) + 1
        rows.append(dict(residue=pos + first, position=pos, N=p["N"], H=p["H"], p_noematch=p["p_noematch"], status=st,
                         placed_residue=(x["found"] + first) if x and x.get("found") is not None else None,
                         p_spinweave_given=x.get("p_given") if x else None, p_spinweave_placed=x.get("p") if x else None))
    info.update(labels_used=len(kept), dropped_for_manual_assignments=len(dropped), agreed=n["agree"], conflicting=n["conflict"], not_placed=n["not_placed"], rows=rows)
    return info
