"""The Structural quality tab: the quality of a model or of an NMR ensemble (the final ensemble of Clean or Water of *auto NOE & Structure*, or a file of the user).

The analysis is ifacekit's (this package): per model Ramachandran, rotamers, bond and angle RMSZ, clashes of the heavy atoms and, when asked, clashes with hydrogens added, hydrogen bonds, salt bridges and other contacts; the numbers
of the models are averaged. The residue contacts that occur in the models make the interaction network (how many of the models have a hydrogen bond, a salt bridge or a hydrophobic contact between two residues).
Results are kept in ``<project>/PheasantNMR/quality/<id>/`` (``result.json``, ``report.html``, ``models.csv``, ``input.pdb``)."""
from __future__ import annotations

import glob
import json
import os
import re
import threading
import time
from typing import Dict, List, Optional

from .. import paths

FOLDER = "quality"
_JOBS: Dict[str, dict] = {}
_LOCK = threading.Lock()
AMBER = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS", "HSE": "HIS", "HSP": "HIS", "CYX": "CYS", "CYM": "CYS", "ASH": "ASP", "GLH": "GLU", "LYN": "LYS"}
STEP_ORDER = ["water", "clean", "screen", "ambiguous", "side_chains", "methyl", "backbone", "anchor"]
# guide values (high-resolution X-ray structures are the reference of ifacekit's grids; NMR ensembles are judged by the same numbers)
LIMITS = {"rama_favored_pct": (97.0, 90.0, True), "rama_outlier_pct": (0.5, 2.0, False), "rotamer_outlier_pct": (2.0, 5.0, False), "rmsz_bonds": (1.0, 1.5, False), "rmsz_angles": (1.0, 1.5, False),
          "all_atom_clashscore": (5.0, 15.0, False), "heavy_unfavorable": (0.0, 2.0, False)}


def root(project: str) -> str:
    return os.path.join(paths.out_dir(project), FOLDER)


def molstar_dir() -> Optional[str]:
    """The folder with a local copy of Mol* (``molstar.js``, ``molstar.css``): ``$PHEASANT_MOLSTAR``, ``~/.pheasant/molstar`` or ``pheasant_nmr/assets/molstar``; None: the page loads Mol* from the CDN (needs the internet)."""
    from .. import userdirs
    cands = [userdirs.env("PHEASANT_MOLSTAR"), os.path.expanduser("~/.pheasant/molstar"), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "molstar")]
    for d in cands:
        if d and os.path.isfile(os.path.join(os.path.expanduser(d), "molstar.js")):
            return os.path.expanduser(d)
    return None


def environment() -> dict:
    try:
        import gemmi
        return dict(ok=True, gemmi=gemmi.__version__, molstar_local=molstar_dir() is not None, molstar_cdn="https://cdn.jsdelivr.net/npm/molstar@5.0.0/build/viewer/")
    except Exception as e:
        return dict(ok=False, error=str(e), install="pip install gemmi (in the Python that runs Pheasant NMR), then reload the page")


def _runs_dir(project: str) -> str:
    return os.path.join(paths.out_dir(project), "structure3d")


def sources(project: str) -> List[dict]:
    """The ensembles of the runs of *auto NOE & Structure*: ``[dict(run, state, files=[dict(name, label, models)])]``, the final ensemble (Water, else Clean) first."""
    out = []
    for d in sorted(glob.glob(os.path.join(_runs_dir(project), "run-*")), reverse=True)[:20]:
        fs = []
        for f in glob.glob(os.path.join(d, "downloads", "*-select_ensemble.pdb")):
            stem = os.path.basename(f)[: -len("-select_ensemble.pdb")]
            n = 0
            try:
                with open(f, errors="replace") as fh:
                    n = sum(1 for ln in fh if ln.startswith("MODEL"))
            except OSError:
                pass
            fs.append(dict(name=os.path.relpath(f, d), label=stem.replace("_", " ").title(), models=n, order=STEP_ORDER.index(stem) if stem in STEP_ORDER else 99))
        if not fs:
            continue
        fs.sort(key=lambda x: x["order"])
        try:
            st = json.load(open(os.path.join(d, "status.json")))
        except (OSError, ValueError):
            st = {}
        out.append(dict(run=os.path.basename(d), state=st.get("state", "?"), started=st.get("started", ""), files=fs))
    return out


def clean_text(text: str) -> str:
    """The text of a model file as ifacekit reads it: ``MODEL`` numbers in the columns of the PDB format, standard residue names for the force-field names (HID, CYX ...), no REMARK lines."""
    out = []
    n = 0
    for ln in text.splitlines():
        if ln.startswith("REMARK"):
            continue
        if ln.startswith("MODEL"):
            n += 1
            ln = "MODEL %8d" % n
        elif ln.startswith(("ATOM", "HETATM")) and len(ln) > 20 and ln[17:20] in AMBER:
            ln = ln[:17] + AMBER[ln[17:20]] + ln[20:]
        out.append(ln)
    return "\n".join(out) + "\n"


def _residue(atom: str):
    c, n, name, _ = atom.split(":", 3)
    return c, int(n), name


def _atom(a: str) -> str:
    """``A:28:ILE:HD13`` -> ``ILE28 HD13``."""
    try:
        c, n, name, at = a.split(":", 3)
        return "%s%s %s" % (name, n, at)
    except ValueError:
        return a


def spread(path: str, chain: str) -> Optional[dict]:
    """Per residue, over the models: the deviation of the backbone atoms (N, CA, C, O) from their mean positions after superposing the models on their mean (CA of all residues, iterated): mean, standard deviation, minimum and maximum
    of the deviation of a model, and the RMSD of the residue over the models. ``{res: [number], name, mean, sd, min, max, rmsd}``."""
    import numpy as np
    from . import restraints as RS
    names, resnum, resname, elem, X = RS.read_models(open(path).read())
    if len(X) < 2:
        return None
    idx = {}
    for i, n in enumerate(names):
        if n in ("N", "CA", "C", "O"):
            idx.setdefault(int(resnum[i]), {})[n] = i
    res = sorted(r for r, d in idx.items() if len(d) == 4)
    ca = [idx[r]["CA"] for r in res]
    Y = X.copy()
    ref = Y[0][ca]
    for _ in range(6):
        for m in range(len(Y)):
            a, b = Y[m][ca] - Y[m][ca].mean(0), ref - ref.mean(0)
            u, sv, vt = np.linalg.svd(a.T @ b)
            d = np.sign(np.linalg.det(u @ vt))
            Y[m] = (Y[m] - Y[m][ca].mean(0)) @ (u @ np.diag([1, 1, d]) @ vt) + ref.mean(0)
        ref = Y.mean(0)[ca]
    mean = Y.mean(0)
    out = dict(res=res, name=[resname[idx[r]["CA"]] for r in res], mean=[], sd=[], min=[], max=[], rmsd=[])
    for r in res:
        at = [idx[r][k] for k in ("N", "CA", "C", "O")]
        dev = np.sqrt(((Y[:, at] - mean[at]) ** 2).sum(-1).mean(-1))               # per model
        out["mean"].append(round(float(dev.mean()), 3)); out["sd"].append(round(float(dev.std(ddof=1)), 3)); out["min"].append(round(float(dev.min()), 3)); out["max"].append(round(float(dev.max()), 3))
        out["rmsd"].append(round(float(np.sqrt((dev ** 2).mean())), 3))
    return out


def rama_points(path: str, chain: str, numbers: List[int]) -> List[list]:
    """phi / psi of every residue in every model with its Ramachandran class and verdict: ``[model, residue number, class, phi, psi, 'f' | 'a' | 'o']`` (ifacekit's reference grids)."""
    import gemmi
    from . import rama
    st = gemmi.read_structure(path)
    out = []
    for mi, num in zip(range(len(st)), numbers):
        for r in rama.analyze_structure(st, mi, chains=[chain]):
            out.append([num, int(r["residue"].split(":")[1].rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), r["class"], r["phi"], r["psi"], r["category"][0]])
    return out


def clash_table(results: List[dict], numbers: List[int]) -> List[dict]:
    """Every clash of every model: the heavy-atom contacts that are unfavorable (overlap, impossible polar contact) or borderline, and the clashes with hydrogens added; ``m`` is the model number of the file."""
    out = []
    for m, r in zip(numbers, results):
        for c in r.get("contacts", []):
            if c.get("verdict") in ("unfavorable", "borderline"):
                out.append(dict(m=m, k="heavy atoms", v=c["verdict"], t=(c.get("reason") or c.get("type") or "").replace("_", " "), a=_atom(c["atom1"]), b=_atom(c["atom2"]), d=c["distance"], o=c["overlap"]))
        for c in (r.get("hydrogens") or {}).get("clashes", []):
            out.append(dict(m=m, k="hydrogens added", v="clash", t="overlap with a hydrogen", a=_atom(c["atom1"]), b=_atom(c["atom2"]), d=c["distance"], o=c["overlap"]))
    out.sort(key=lambda x: (x["m"], x["k"], -x["o"]))
    return out[:20000]


def network(results: List[dict]) -> List[dict]:
    """The residue pairs with a hydrogen bond (geometry test), a salt bridge or a hydrophobic contact inside the chain, and the share of the models that have it."""
    n = max(len(results), 1)
    pairs: Dict[tuple, dict] = {}
    for r in results:
        seen = set()
        for c in r.get("contacts", []):
            if c.get("inter_unit"):
                continue
            t = c.get("type")
            kind = "salt" if t == "salt_bridge" else "hbond" if (t == "hbond" and c.get("hbond_geometry")) else "hydrophobic" if t == "hydrophobic" else None
            if not kind:
                continue
            try:
                a, b = _residue(c["atom1"]), _residue(c["atom2"])
            except ValueError:
                continue
            if a[:2] == b[:2]:
                continue
            key = (min(a[:2], b[:2]), max(a[:2], b[:2]))
            if (key, kind) in seen:
                continue
            seen.add((key, kind))
            e = pairs.setdefault(key, dict(i=key[0][1], j=key[1][1], chain=key[0][0], resi=(a if a[:2] == key[0] else b)[2], resj=(b if b[:2] == key[1] else a)[2], hbond=0, salt=0, hydrophobic=0))
            e[kind] += 1
    out = []
    for e in pairs.values():
        for k in ("hbond", "salt", "hydrophobic"):
            e[k] = round(e[k] / n, 3)
        e["sep"] = abs(e["j"] - e["i"])
        out.append(e)
    out.sort(key=lambda e: (-max(e["hbond"], e["salt"]), e["i"], e["j"]))
    return out


def _run(project: str, jid: str, d: str, body: dict) -> None:
    job = _JOBS[jid]
    try:
        from . import ensemble as E
        os.makedirs(d, exist_ok=True)
        if body.get("run"):
            run_dir = os.path.realpath(os.path.join(_runs_dir(project), body["run"]))
            f = os.path.realpath(os.path.join(run_dir, body.get("name") or ""))
            if not f.startswith(run_dir + os.sep) or not os.path.isfile(f) or not f.endswith(".pdb"):
                raise ValueError("no such ensemble in the run")
            text, label = open(f, errors="replace").read(), "%s / %s" % (body["run"], os.path.basename(f))
        else:
            st = body.get("structure") or {}
            text, label = st.get("text") or "", st.get("name") or "uploaded file"
        if not text.strip():
            raise ValueError("there is no structure")
        if len(text) > 80 * 2 ** 20:
            raise ValueError("the file is larger than 80 MB")
        inp = os.path.join(d, "input.pdb")
        if "_atom_site." in text:                                         # an mmCIF (the page accepts .cif) was written as input.pdb and failed: converted first
            import gemmi
            stc = gemmi.make_structure_from_block(gemmi.cif.read_string(text).sole_block())
            stc.setup_entities()
            text = stc.make_pdb_string(gemmi.PdbWriteOptions(minimal=True))
        open(inp, "w").write(clean_text(text))
        n_models = E.count_models(inp)
        chain = (body.get("chain") or "").strip() or None
        if chain is None:
            chains = [c["chain"] for c in E.core.list_chains(inp) if c.get("has_polymer")]
            if not chains:
                raise ValueError("the file has no protein chain")
            chain = chains[0]
        h = bool(body.get("hydrogens", True))
        job.update(state="running", message="%d models: Ramachandran, rotamers, geometry, contacts%s" % (n_models, ", clashes with hydrogens" if h else ""))
        workers = max(1, min(8, (os.cpu_count() or 2) - 1, n_models))
        ens = E.analyze_ensemble(inp, chain=chain, workers=workers, keep=True, hydrogens=h, record_intra="all")
        results = ens.pop("model_results")
        net = network(results)
        first = ens["first_model"]
        for k in ("contacts", "issues"):                                   # the lists of the first model are large and not needed by the page
            first.pop(k, None)
        numbers = ens.get("models_analysed") or list(range(1, len(results) + 1))
        clashes = clash_table(results, numbers)
        rama_pts = rama_points(inp, chain, numbers)
        spr = spread(inp, chain)
        E.write_csv(ens, os.path.join(d, "models.csv"))
        meta = dict(id=jid, label=label, chain=chain, hydrogens=h, models=n_models, created=time.strftime("%Y-%m-%dT%H:%M:%S"))
        res = dict(meta=meta, models=ens["models"], average=ens["average"], residue_rmsd=ens.get("residue_rmsd", []), network=net, ramachandran=first.get("ramachandran"), rotamer=first.get("rotamer"),
                   geometry=first.get("geometry"), hydrogens=first.get("hydrogens"), flips=first.get("flips"), summary=first.get("summary"), limits=LIMITS, clashes=clashes, rama_pts=rama_pts, spread=spr)
        json.dump(res, open(os.path.join(d, "result.json"), "w"))
        try:
            from . import ensemblereport as ER
            job.update(message="writing the report")
            ER.build(inp, [ens], os.path.join(d, "report.html"), chains=[chain], indices=list(range(min(n_models, 20))), hydrogens=h, workers=workers)
        except Exception as e:                                             # the page works without the full report
            job["report_error"] = "%s: %s" % (type(e).__name__, e)
        if body.get("run"):                                                # the restraints of the run against this ensemble: counts, contact map, violations
            try:
                from . import restraints as RS
                job.update(message="restraints and violations")
                res["restraints"] = RS.analyze(run_dir, body.get("name") or "", clean_text(text))
                res["meta"]["step"] = res["restraints"]["step"]
                json.dump(res, open(os.path.join(d, "result.json"), "w"))
            except Exception as e:
                res["restraints"] = dict(error="%s: %s" % (type(e).__name__, e))
                json.dump(res, open(os.path.join(d, "result.json"), "w"))
        job.update(state="done", message="")
    except Exception as e:
        job.update(state="error", message="%s: %s" % (type(e).__name__, e))


def start(project: str, body: dict) -> dict:
    env = environment()
    if not env["ok"]:
        raise ValueError("gemmi is not installed (%s): %s" % (env.get("error"), env.get("install")))
    jid = time.strftime("q-%Y%m%d-%H%M%S")
    d = os.path.join(root(project), jid)
    with _LOCK:
        if any(j["state"] == "running" for j in _JOBS.values()):
            raise ValueError("an analysis is running: wait for it")
        _JOBS[jid] = dict(id=jid, state="starting", message="", started=time.time())
    threading.Thread(target=_run, args=(project, jid, d, body), daemon=True).start()
    return dict(id=jid)


def status(project: str, jid: Optional[str] = None) -> dict:
    jid = jid or (sorted(_JOBS)[-1] if _JOBS else None)
    if jid in _JOBS:
        j = dict(_JOBS[jid])
        j["seconds"] = round(time.time() - j.pop("started", time.time()))
        return j
    return dict(id=jid, state="done" if jid and os.path.isfile(os.path.join(root(project), jid, "result.json")) else "none")


def list_results(project: str) -> List[dict]:
    out = []
    for f in sorted(glob.glob(os.path.join(root(project), "q-*", "result.json")), reverse=True)[:30]:
        try:
            m = json.load(open(f))["meta"]
            out.append(dict(id=m["id"], label=m["label"], models=m["models"], hydrogens=m["hydrogens"], created=m["created"]))
        except (OSError, ValueError, KeyError):
            pass
    return out


def result(project: str, jid: Optional[str] = None) -> Optional[dict]:
    if jid is None:
        r = list_results(project)
        jid = r[0]["id"] if r else None
    if not jid or not re.fullmatch(r"q-\d{8}-\d{6}", jid):
        return None
    f = os.path.join(root(project), jid, "result.json")
    if not os.path.isfile(f):
        return None
    res = json.load(open(f))
    inp = os.path.join(root(project), jid, "input.pdb")
    if os.path.isfile(inp) and (res.get("spread") is None and "spread" not in res or not res.get("rama_pts")) and res["meta"].get("models", 0) >= 1:      # an analysis of an older version: the parts that are cheap to make again
        try:
            n, ch = res["meta"]["models"], res["meta"]["chain"]
            if "spread" not in res:
                res["spread"] = spread(inp, ch) if n > 1 else None
            if not res.get("rama_pts"):
                res["rama_pts"] = rama_points(inp, ch, list(range(1, n + 1)))
            json.dump(res, open(f, "w"))
        except Exception:
            pass
    return res


def file(project: str, jid: str, kind: str):
    """(text, filename, mime): the report (html), the table of the models (csv) or the result (json)."""
    if not re.fullmatch(r"q-\d{8}-\d{6}", jid or ""):
        raise ValueError("bad id")
    name, mime = {"report": ("report.html", "text/html"), "csv": ("models.csv", "text/csv"), "json": ("result.json", "application/json"), "pdb": ("input.pdb", "text/plain")}[kind]
    p = os.path.join(root(project), jid, name)
    if not os.path.isfile(p):
        raise ValueError("there is no %s for this analysis" % name)
    return open(p, encoding="utf-8", errors="replace").read(), "quality-%s-%s" % (jid, name), mime
