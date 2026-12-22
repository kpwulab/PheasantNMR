"""Batch processing: process several experiments of a project folder with the same parameters and save them the way *Save .ucsf* does.

Per experiment the kind of data is recognised from the files: a plain 2D, a stack of planes (pseudo-3D relaxation: plane count and layout
are detected for every experiment), interleaved hetNOE (NOE / reference), IPAP (IP, AP, upfield, downfield) and 1D spectra (written as text, ppm and intensity).
The parameters of the source (the settings of the Phase tab, or the saved parameters of one experiment) are used for every experiment, which is what a
series of the same experiment recorded one after the other (time, temperature, titration ...) needs.
"""
from __future__ import annotations

import os
import shutil
import threading
import time
import uuid

from . import __version__

_JOBS: dict = {}


def kind_of(expdir: str) -> str:
    from .bruker import is_hetnoe, is_ipap, series_layout
    if not os.path.exists(os.path.join(expdir, "acqu2s")):
        return "1d"
    if is_hetnoe(expdir):
        return "hetnoe"
    if is_ipap(expdir):
        return "ipap"
    if series_layout(expdir)["nplanes"] > 1:
        return "stack"
    return "2d"


def process_experiment(expdir: str, params=None, overwrite: bool = False) -> dict:
    """Process one experiment and write its spectra and ``PheasantNMR.params``. Returns dict(exp, kind, ok, skipped, files, note, error)."""
    from .bruker import guess_plane_layout, series_layout
    from .params import write_params_txt
    from . import paths
    from .paths import ucsf_path, ipap_path, params_path, find_ucsf, find_ipap, register
    from .pipeline import merged, process, process_ipap, process_noe, process_planes
    from .ucsf import write_ucsf
    name = os.path.basename(expdir.rstrip("/"))
    if not os.path.exists(os.path.join(expdir, "acqus")):
        raise FileNotFoundError(f"{name}: not an experiment folder (no acqus)")
    p = merged(params)
    kind = kind_of(expdir)
    out = dict(exp=name, kind=kind, ok=False, skipped=False, files=[], note="")
    if kind == "1d":
        from .bruker import read_bruker
        from .pipeline import process_1d, write_1d_text
        f = paths.oned_path(expdir)
        if os.path.isfile(f) and not overwrite:
            out.update(skipped=True, note="already has a 1D spectrum (tick 'overwrite' to process it again)")
            return out
        npts = write_1d_text(f, process_1d(read_bruker(expdir), p), expdir)
        out.update(files=[f], note=f"{npts} points")
        pf = params_path(expdir)
        old = pf
        if os.path.isfile(old):
            os.makedirs(os.path.dirname(pf), exist_ok=True)
            shutil.copyfile(old, pf + ".previous")
        write_params_txt(pf, p, source=os.path.abspath(expdir), output=f)
        out["ok"] = True
        return out
    main = {"2d": ucsf_path(expdir), "hetnoe": ipap_path(expdir, "NOE"), "ipap": ipap_path(expdir, "IP"), "stack": ipap_path(expdir, "p01")}[kind]
    existing = {"2d": find_ucsf(expdir), "hetnoe": find_ipap(expdir, "NOE"), "ipap": find_ipap(expdir, "IP"), "stack": find_ipap(expdir, "p01")}[kind]
    if existing and not overwrite:
        out.update(skipped=True, note="already has a spectrum (tick 'overwrite' to process it again)")
        return out
    cm = f"Pheasant NMR {__version__}"
    if kind == "2d":
        spec = process(expdir, p)
        write_ucsf(main, spec, comment=cm)
        register(expdir, main, "2d", shape=spec.data.shape, params=p)
        out["files"] = [main]
        out["note"] = "x".join(str(v) for v in spec.data.shape)
    elif kind == "hetnoe":
        r = process_noe(expdir, p)
        for comp, key in (("NOE", "noe"), ("REF", "ref")):
            f = ipap_path(expdir, comp)
            write_ucsf(f, r[key], comment=f"{cm} {comp}")
            register(expdir, f, comp.lower(), comp=comp, shape=r[key].data.shape, params=p)
            out["files"].append(f)
        out["note"] = (f"saturated = {r['sat']} FIDs ({r['basis']})" + (f", median NOE/reference {r['ratio']:.2f} over {r['peaks']} peaks" if r["ratio"] else "")
                       + ("; ratio above 1: check the saturated FIDs setting" if r["ratio"] and r["ratio"] > 1 else ""))
    elif kind == "ipap":
        r = process_ipap(expdir, p)
        for comp, key in (("IP", "ip"), ("AP", "ap"), ("up", "up"), ("down", "down")):
            f = ipap_path(expdir, comp)
            write_ucsf(f, r[key], comment=f"{cm} {comp}")
            register(expdir, f, comp.lower(), comp=comp, shape=r[key].data.shape, params=p)
            out["files"].append(f)
        out["note"] = "IP, AP and the two doublet components"
    else:                                                    # stack of planes: plane count and layout are detected for this experiment
        n = series_layout(expdir)["nplanes"]
        g = guess_plane_layout(expdir, n)
        p = merged(dict(p, series=dict(n=n, layout=g["layout"])))
        sl = series_layout(expdir)
        vals = sl.get("values") or []
        for plane, spec in process_planes(expdir, p):
            f = ipap_path(expdir, plane)
            write_ucsf(f, spec, comment=f"{cm} {plane}")
            k = int(plane[1:]) - 1
            x = vals[k] if k < len(vals) and sl.get("unit") == "ms" else None
            register(expdir, f, "plane", comp=plane, x=x, x_unit="ms" if x is not None else None, shape=spec.data.shape, params=p)
            out["files"].append(f)
        out["note"] = f"{n} planes, {'interleaved' if g['layout'] == 2 else 'one after the other'} ({g['confidence']})"
    pf = params_path(expdir)
    old = pf
    if os.path.isfile(old):                                  # keep what was there before: the user may have curated it
        os.makedirs(os.path.dirname(pf), exist_ok=True)
        shutil.copyfile(old, pf + ".previous")
    write_params_txt(pf, p, source=os.path.abspath(expdir), output=main)
    out["ok"] = True
    return out


def start_batch(project: str, targets: list, params, overwrite: bool = False) -> str:
    """Process ``targets`` (experiment names in ``project``) one after the other in a background thread. Returns the job id."""
    jid = uuid.uuid4().hex[:8]
    job = dict(id=jid, total=len(targets), done=0, current=None, results=[], finished=False, cancelled=False, started=time.time())
    _JOBS[jid] = job

    def run():
        for name in targets:
            if job["cancelled"]:                             # Stop: the experiment that is running is finished (no half-written files), the next ones are not started
                break
            job["current"] = name
            d = os.path.join(project, os.path.basename(str(name)))
            try:
                r = process_experiment(d, params, overwrite)
            except Exception as e:                           # one failing experiment must not stop the others
                r = dict(exp=str(name), kind="?", ok=False, skipped=False, files=[], note="", error=f"{type(e).__name__}: {e}")
            job["results"].append(r)
            job["done"] += 1
        job["current"], job["finished"] = None, True

    threading.Thread(target=run, daemon=True).start()
    return jid


def cancel_batch(jid: str) -> dict:
    """Stop after the experiment that is running now; what was written stays."""
    if jid not in _JOBS:
        raise KeyError("unknown batch job")
    _JOBS[jid]["cancelled"] = True
    return dict(id=jid, cancelled=True)


def batch_status(jid: str) -> dict:
    if jid not in _JOBS:
        raise KeyError("unknown batch job")
    j = _JOBS[jid]
    return dict(j, results=list(j["results"]), seconds=round(time.time() - j["started"], 1))
