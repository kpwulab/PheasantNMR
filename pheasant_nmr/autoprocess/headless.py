"""autoProcess without the page (for autoPilot): a plain 2D or a 3D of a job, found and processed the same way as the buttons do (twod.auto2d / cube.auto3d, then
the final spectrum with LP and POLY and the temperature water referencing), written to the job's own UCSF with the autoProcess record. The parameters a person saved
for the job (windows, zero filling, region, NUS options, calibration offsets) are the start; their phases are not used. Series, hetNOE and IPAP stay on the page.

Returns dict(ok, output, record, result) or dict(ok=False, reason, result); ``choose`` True when the overall sign is unclear (nothing is written then)."""
from __future__ import annotations

import numpy as np

import json
import os
import time
from typing import Callable, Optional

from . import records as AR


def _saved_2d(expdir: str) -> dict:
    from ..params import read_params
    from .. import paths
    f = os.path.join(paths.out_dir(expdir), "PheasantNMR.params")
    try:
        return read_params(f) if os.path.isfile(f) else {}
    except Exception:
        return {}


def _is_hn(expdir: str) -> bool:
    """an HN-detected experiment: a 15N indirect dimension and 1H detected"""
    from ..bruker import read_jcamp
    try:
        nuc = [str(read_jcamp(os.path.join(expdir, fn)).get("NUC1", "")).strip("<>") for fn in ("acqus", "acqu2s", "acqu3s") if os.path.isfile(os.path.join(expdir, fn))]
    except Exception:
        return False
    return bool(nuc) and nuc[0] == "1H" and "15N" in nuc[1:]


AROMATIC_H_RANGE = (8.8, 6.3)          # ppm: the ring protons (Phe / Tyr / Trp, His HD2 / HE1)
AROMATIC_KEEP_HI = 9.0                 # ppm: the 1H window of a 13C-HSQC ends here at least when its aromatic region holds signals
AROMATIC_MIN_PEAKS = 3


def _aromatic_signals(expdir: str, p: dict) -> dict:
    """a 13C-HSQC (not the aromatic ring 2D) whose
    1H window would cut the ring protons is processed once over the whole 1H width with the phases found; peaks of the 1H range 6.3-8.8 ppm (S/N >= 10, contrast
    >= 5, the 13C as it is: the ring carbons are usually folded) decide. Before, the saved window (ubiquitin 7.0, ICV68 8.0 ppm) dropped the ring CH."""
    from ..autoassign import service as aas
    from ..pipeline import process
    from .. import picking
    if aas.kind_of_job(expdir) != "HSQC13C":
        return dict(keep=False, why="not a 13C-HSQC")
    if not p.get("ext"):
        return dict(keep=False, why="the whole 1H width is kept")
    if float(p["ext"][0]) >= AROMATIC_H_RANGE[0]:
        return dict(keep=False, why="the window already covers the aromatic region")
    q = dict(p, ext=None)
    q["lp"] = dict(q["lp"], on=False)
    S = process(expdir, q)
    ax = S.axes
    D = np.asarray(S.data, float)
    ih = [a.label for a in ax].index("1H")
    if ih == 0:
        D, ax = D.T, ax[::-1]
    out = []
    for sg in (1, -1):
        for pk in picking.pick(D * sg, [ax[0], ax[1]], mult=10.0, contrast=5.0, sign=1)["peaks"]:
            h = pk["pos"][1]
            if AROMATIC_H_RANGE[1] <= h <= AROMATIC_H_RANGE[0]:
                out.append((round(float(pk["pos"][0]), 2), round(float(h), 3), round(float(pk["snr"]))))
    return dict(keep=len(out) >= AROMATIC_MIN_PEAKS, n=len(out), peaks=out[:40], hi=AROMATIC_KEEP_HI)


def run2d(expdir: str, source: Optional[str] = None, progress: Optional[Callable] = None, hn_region=None, keep_aromatic: bool = False) -> dict:
    """``source``: the job whose saved parameters are the start (the original job when ``expdir`` is a copy); default ``expdir``. ``hn_region`` (hi, lo) ppm: the 1H region
    of an HN-detected spectrum (R4 in 8 M urea: "set a range to extract, 6.5 to 12"), replacing the saved / default one"""
    from ..pipeline import merged, process
    from ..ucsf import write_ucsf
    from ..paths import ucsf_path, register
    from .. import __version__
    from . import twod as A2
    p0 = merged(_saved_2d(source or expdir))
    if hn_region and _is_hn(expdir):
        p0["ext"] = [float(max(hn_region)), float(min(hn_region))]
    r = A2.auto2d(expdir, p0, progress=progress)
    if not r["ok"]:
        AR.save(expdir, False, r, p0)
        return dict(ok=False, reason=r.get("reason"), result=r)
    ph = r["phases"]
    p = merged(dict(p0, p0=ph["p0"], p1=ph["p1"], p0_2=ph["p0_2"], p1_2=ph["p1_2"], ext=r["ext"]))
    p["lp"] = dict(p["lp"], on=True)
    p["poly"] = dict(p["poly"], direct=True, indirect=True)
    p["ref"] = dict(on=True, temp=None, water_obs=None, water_ref=None)
    try:                                                                     # autoPilot only: if aromatic 1H or 13C signals are detected they are kept; other autoProcess uses the window the user defined
        aro = _aromatic_signals(expdir, p) if keep_aromatic else dict(keep=False, why="the 1H window of the user")
    except Exception as e:
        aro = dict(error=str(e))
    if aro.get("keep"):
        hi, lo = (p["ext"] or [None, None])
        p["ext"] = [max(float(hi), AROMATIC_KEEP_HI), float(lo)] if p["ext"] else None
        r.setdefault("warnings", []).append("aromatic region kept: %d peaks at 1H %.1f-%.1f ppm (the 1H window now ends at %.1f ppm)" % (
            aro["n"], AROMATIC_H_RANGE[1], AROMATIC_H_RANGE[0], p["ext"][0] if p["ext"] else aro.get("hi", 0)))
    r["aromatic"] = aro
    if r.get("choose"):
        return dict(ok=True, choose=True, result=r, params=p)
    spec = process(expdir, p)
    out = ucsf_path(expdir)
    if os.path.islink(out):                                                  # never write through a link into another folder
        os.unlink(out)
    write_ucsf(out, spec, comment=f"Pheasant NMR {__version__} autoProcess")
    try:
        register(expdir, out, "2d", params=p)
    except Exception:
        pass
    rec = AR.save(expdir, False, r, p, output=out)
    return dict(ok=True, output=out, record=rec, result=r)


def _params3d(source: str) -> tuple:
    """the 3D parameters of the job without its phases, LP and POLY off (the search), and the options (ist, poly order)"""
    from .. import threed as T3
    from ..pipeline import merged
    f = os.path.join(source, "PheasantNMR", "PheasantNMR-3D.params.json")
    doc = {}
    if os.path.isfile(f):
        try:
            doc = json.load(open(f))
        except (OSError, ValueError):
            doc = {}
    o = doc.get("options") or {}
    pl = doc.get("planes") or {}
    pa = dict(pl.get("f2f3") or merged({}))
    pb = dict(pl.get("f1f3") or {})
    p = T3.merged3d(T3.params_from_planes(pa, pb, rev=o.get("rev", "auto"), lp=False, poly=False, poly_order=int(o.get("poly_order", 1))))
    for dim, wv in (o.get("win") or {}).items():
        p[dim]["sp"] = dict(wv)
    p["calibration"] = dict(((doc.get("calibration") or {}).get("offsets")) or {})
    p["ref"] = dict(on=True, temp=None, water_obs=None, water_ref=None)
    return p, o


def final_cube(expdir: str, p: dict, r: dict, ist, cancel, workers, progress):
    """the cube with the phases ``r`` of auto3d found (LP and POLY of F1 / F2 on): (parameters, cube)"""
    from .. import threed as T3
    from . import cube as A3
    f3, f2, f1 = r["phases"]["f3"], r["phases"]["f2"], r["phases"]["f1"]
    q = T3.merged3d(p)
    q["f3"].update(p0=f3[0], p1=f3[1], ext=r["ext"])
    q["f2"].update(p0=f2[0], p1=f2[1], rev=bool(r.get("rev", False)))
    q["f1"].update(p0=f1[0], p1=f1[1])
    for dim in ("f1", "f2"):
        q[dim]["lp"] = dict(q[dim].get("lp") or {}, on=True)
        q[dim]["poly"] = True
    return q, A3._cube(expdir, q, ist, cancel, workers, progress=progress)


def run3d(expdir: str, source: Optional[str] = None, progress: Optional[Callable] = None, cancel=None, workers=None, hn_region=None) -> dict:
    from ..ucsf import write_ucsf
    from ..paths import ipap_path, register
    from .. import __version__
    from . import cube as A3
    say = progress or (lambda *a, **k: None)
    p, o = _params3d(source or expdir)
    if hn_region and _is_hn(expdir):                                         # the 1H region of an HN-detected 3D (see run2d)
        p["f3"]["ext"] = [float(max(hn_region)), float(min(hn_region))]
    ist = o.get("ist")
    t0 = time.time()
    r = A3.auto3d(expdir, p, ist=ist, progress=say, cancel=cancel, workers=workers)
    if not r["ok"]:
        AR.save(expdir, True, r, p)
        return dict(ok=False, reason=r.get("reason"), result=r)
    if r.get("choose"):
        return dict(ok=True, choose=True, result=r)
    fin = lambda m, fr: say("the final cube with LP and POLY", A3.PROG_SEARCH_END + (1.0 - A3.PROG_SEARCH_END) * min(max(float(fr or 0.0), 0.0), 1.0))
    q, cube = final_cube(expdir, p, r, ist, cancel, workers, fin)
    out = ipap_path(expdir, "3D")
    if os.path.islink(out):
        os.unlink(out)
    try:                                                                     # a mirrored / SW/4-moved axis found earlier (axischeck.py, PheasantNMR/axis_fix.json)
        from .. import axischeck
        cube = axischeck.apply_saved(cube, expdir)
    except Exception:
        pass
    write_ucsf(out, cube, comment=f"Pheasant NMR {__version__} 3D autoProcess", order=[0, 1, 2])
    try:                                                                     # an SM-NOESY: the 15N side phased on its own peaks, then the 13C and 15N parts (smnoesy.py)
        from .. import smnoesy
        if smnoesy.is_sm(expdir):
            smnoesy.drop_side(expdir, "13C")
            smnoesy.phase_15n(expdir, p, ist, say, cancel, workers)
        smnoesy.refresh(expdir)
    except Exception:
        pass
    try:
        register(expdir, out, "3d", comp="3D", shape=cube.data.shape, params=dict(threed=q, autoprocess=True))
    except Exception:
        pass
    rec = AR.save(expdir, True, r, q, output=out)
    r["seconds"] = round(time.time() - t0, 1)
    return dict(ok=True, output=out, record=rec, result=r)
