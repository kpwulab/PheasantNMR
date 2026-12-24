"""Interactive phasing tool: ``pheasant phase EXPDIR``.

A tiny stdlib HTTP server sends 1D slices (complex, before phasing) to a
browser page; phase maths runs client-side so sliders respond instantly.
Saving runs the full pipeline with the chosen values and writes a .ucsf plus
a params JSON that ``pheasant process --params`` can reuse.
"""
from __future__ import annotations

import json
import os
import secrets
import hmac
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np

from . import __version__, __codename__, funcs as f
from .bruker import read_bruker, series_layout, list_files, guess_plane_layout, read_jcamp, series_delay_note, list_path, list_has_unitless_times, counter_times, loop_delay
from .threed import nus_info, process_3d, merged3d, plane_spectrum, params_from_planes, POLY_ORDERS
from .threed import is_3d as _is_uniform_3d, read_bruker_3d as _read_uniform_3d
from . import nus as nusmod


def _pp_note(pulprog, expdir=None):
    """one line about the job's pulse program from its own pulseprogram file (pplib.describe), for the job list hover"""
    try:
        from . import pplib
        return pplib.describe(pulprog, expdir)
    except Exception:
        return ""


def is_3d(expdir):
    """A uniform 3D, or a NUS 3D that can be reconstructed (the page treats both as a 3D; the NUS one is reconstructed when it is processed)."""
    return _is_uniform_3d(expdir) or nusmod.is_nus_3d(expdir)


def read_bruker_3d(expdir):
    return nusmod.read_sparse_cube(expdir) if nusmod.is_nus_3d(expdir) and not _is_uniform_3d(expdir) else _read_uniform_3d(expdir)
from .pipeline import merged, direct_ft, indirect_ft, process
from .ucsf import write_ucsf
from .params import write_params_txt
from . import paths, session, exptype, dosy, calibration, expinfo, peaktable, peakio, sampleinfo, results, settings as usersettings
from .paths import (OUT, PARAMS_NAME, ucsf_path, ipap_path, params_path, find_ucsf, find_ipap, has_spectrum, find_analysis, analysis_path,
                    find_params_files, read_index, register)


def pack_view(spec, name, file_order=False):
    """(meta, raw float32 bytes) of a real 2D spectrum for the browser: rows = indirect (w1), columns =
    direct (w2), high ppm first on both."""
    if spec.data.ndim != 2:
        raise ValueError("the viewer shows 2D spectra only")
    d, ax = spec.data, spec.axes
    if not file_order:
        d, ax = d.T, ax[::-1]
    d = np.ascontiguousarray(d, dtype="<f4")
    meta = dict(ready=True, name=name, rows=int(d.shape[0]), cols=int(d.shape[1]),
                row=dict(label=ax[0].label, hi=float(ax[0].hi_ppm), dppm=float(ax[0].dppm), sf=float(ax[0].obs_mhz)),
                col=dict(label=ax[1].label, hi=float(ax[1].hi_ppm), dppm=float(ax[1].dppm), sf=float(ax[1].obs_mhz)),
                source="file" if file_order else "processed",
                max=float(np.abs(d).max()), noise=float(np.median(np.abs(d)) / 0.6745))
    return meta, d.tobytes()


_UCSF_CACHE = {}                            # (path, mtime) -> (meta, raw), a few recent files


def load_ucsf_pack(path):
    path = os.path.realpath(os.path.expanduser(path))
    if not path.lower().endswith(".ucsf") or not os.path.isfile(path):
        raise ValueError("not a .ucsf file")
    key = (path, os.path.getmtime(path))
    if key not in _UCSF_CACHE:
        from .ucsf import read_ucsf
        if len(_UCSF_CACHE) >= 24:
            _UCSF_CACHE.pop(next(iter(_UCSF_CACHE)))
        _UCSF_CACHE[key] = pack_view(read_ucsf(path), os.path.splitext(os.path.basename(path))[0], file_order=True)
    return _UCSF_CACHE[key]


def list_ucsf(project):
    """Every .ucsf in the project folder, in the ``Pheasant NMR`` folder of an experiment (where Pheasant NMR writes since 0.4) or loose in an experiment folder
    (older versions), with a label (experiment title) for the Analysis tab. The delay of a plane comes from the index of its job, else from the lists."""
    out, seen = [], set()

    def title_of(full):
        try:
            with open(os.path.join(full, "pdata", "1", "title"), errors="replace") as fh:
                return next((ln.strip() for ln in fh if ln.strip()), "")
        except OSError:
            return ""
    jobs = sorted((os.path.join(project, n) for n in os.listdir(project) if os.path.isdir(os.path.join(project, n)) and not n.startswith(".")
                   and n != OUT), key=paths.job_key)
    order = {c: i + 1 for i, (c, _) in enumerate(ALL_COMPS)}
    comp_of = lambda fn: next((c for c, _ in ALL_COMPS if re.search(rf"-{c}-PheasantNMR", fn)), "") or (re.search(r"-(p\d\d)-PheasantNMR", fn) or [None, ""])[1]
    for job in [None] + jobs:
        # (folder, job folder) pairs: the project itself, <job>/PheasantNMR (new), <job> (old, loose files)
        places = [(paths.out_dir(project), None), (project, None)] if job is None else [(paths.out_dir(job), job), (job, job)]
        for d, jd in places:
            if not os.path.isdir(d):
                continue
            exp = os.path.basename(jd) if jd else ""
            idx = read_index(jd) if jd else {}
            for fn in sorted(os.listdir(d), key=lambda fn: (order.get(comp_of(fn), 0), fn)):
                full = os.path.join(d, fn)
                if not fn.lower().endswith(".ucsf") or not os.path.isfile(full) or (exp, fn) in seen or re.search(r"-3D-PheasantNMR\.ucsf$", fn):      # a 3D cube is not a spectrum of the 2D analysis (it cannot be opened there: the list offered it and the page got an error)
                    continue
                seen.add((exp, fn))
                comp = comp_of(fn)
                x = None
                if re.fullmatch(r"p\d\d", comp or "") and exp:        # plane k of a stack: the delay recorded in the index, else the k-th value of the experiment's list
                    x = (idx.get(fn) or {}).get("x")
                    if x is None:
                        try:
                            sl = series_layout(jd)
                            vals = sl.get("values") or []
                            k = int(comp[1:]) - 1
                            x = vals[k] if k < len(vals) and sl.get("unit") == "ms" else None       # loop counters are not delays
                        except Exception:
                            x = None
                out.append(dict(path=full, file=fn, exp=exp, title=title_of(jd) if exp else "", comp=comp, x=x, mtime=os.path.getmtime(full)))
    return out


IPAP_COMPS = [("IP", "IP (in-phase)"), ("AP", "AP (anti-phase)"), ("up", "IP/AP upfield component (lower 15N ppm)"),
              ("down", "IP/AP downfield component (higher 15N ppm)")]
NOE_COMPS = [("NOE", "NOE (saturated)"), ("REF", "reference (no saturation)")]
ALL_COMPS = IPAP_COMPS + NOE_COMPS          # names that may appear in <n>-<comp>-PheasantNMR.ucsf


def _plane_x(state, comp):
    """The delay (ms) of plane ``comp`` ("p03") of the experiment that is open, from its list; None when unknown."""
    if not re.fullmatch(r"p\d\d", comp or ""):
        return None
    try:
        sl = series_layout(state.expdir)
        vals = sl.get("values") or []
        k = int(comp[1:]) - 1
        return vals[k] if k < len(vals) and sl.get("unit") == "ms" else None
    except Exception:
        return None


def _sm_info(expdir):
    """an SM-NOESY job or one of its parts (smnoesy.py): dict(part, parent) / dict(whole=True, parts), else None"""
    try:
        from . import smnoesy
        p = smnoesy.part_of(expdir)
        if p:
            return dict(part=p, parent=json.load(open(os.path.join(paths.out_dir(expdir), "job.json"))).get("parent"))
        if smnoesy.is_sm(expdir):
            return dict(whole=True, parts=[os.path.basename(smnoesy.part_dir(expdir, k)) for k in ("13C", "15N")])
    except Exception:
        pass
    return None


def _sm_guard(expdir):
    """the parts of an SM-NOESY are made from the processed cube of their job: they are not processed themselves"""
    from . import smnoesy
    p = smnoesy.part_of(expdir)
    if p:
        par = (_sm_info(expdir) or {}).get("parent") or "its SM-NOESY job"
        raise ValueError("this is the %s part of the SM-NOESY %s: process and phase %s; its 13C and 15N parts are made again when it is saved" % (p, par, par))


def _sm_drop13(expdir):
    try:
        from . import smnoesy
        smnoesy.drop_side(expdir, "13C")
    except Exception:
        pass


def _sm_15n(expdir, p, ist, prog, cancel, workers):
    try:
        from . import smnoesy
        if smnoesy.is_sm(expdir):
            smnoesy.phase_15n(expdir, p, ist, prog, cancel, workers)
    except Exception:
        pass


def _sm_refresh_parts(expdir, parts):
    try:
        from . import smnoesy
        return smnoesy.refresh(expdir, parts) or None
    except Exception as e:
        return "SM-NOESY part not made: %s" % e


def _sm_refresh(expdir):
    """an SM-NOESY: its 13C and 15N parts beside it (smnoesy.py); returns a warning when a part cannot be made, else None"""
    try:
        from . import smnoesy
        return smnoesy.refresh(expdir) or None
    except Exception as e:
        return "SM-NOESY parts not made: %s" % e


def is_bruker(path):
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "acqus"))


def acq_summary(expdir):
    """Acquisition size and spectral width per dimension, direct dimension first: [dict(label, td, sw_ppm, obs)] (``TD`` as Bruker gives it,
    real points; for a non-uniformly sampled dimension ``nus_td`` is the full grid)."""
    from .bruker import _label
    out = []
    for fn in ("acqus", "acqu2s", "acqu3s"):
        try:
            a = read_jcamp(os.path.join(expdir, fn))
        except OSError:
            break
        td = int(a.get("TD", 0) or 0)
        nus = int(a.get("NusTD", 0) or 0)
        if fn != "acqus" and td <= 1 and nus <= 1:
            continue                                   # a dimension that was not acquired (TD 1): the next file may be
        sfo = float(a.get("SFO1", 0) or 0)
        out.append(dict(label=_label(a.get("NUC1", "")), td=td, nus_td=nus if nus > 1 and nus != td else None,
                        sw_ppm=(float(a.get("SW_h", 0)) / sfo if sfo else None), obs=sfo))
    return out


def auto_title(full):
    """A label for an experiment folder without a TopSpin title (no ``pdata/1/title``): the pulse program and the dimensions with their nuclei,
    for example ``hncogpwg3d  3D 1H / 15N / 13C``. A non-uniformly sampled 3D (its ``ser`` holds only the sampled points, ``TD`` of the third
    dimension is 1 and ``NusTD`` gives the full grid) is marked ``NUS``: Pheasant NMR does not reconstruct those yet."""
    from .bruker import _label
    try:
        acq = read_jcamp(os.path.join(full, "acqus"))
    except OSError:
        return ""
    nuc, sparse = [_label(acq.get("NUC1", ""))], False
    for fn in ("acqu2s", "acqu3s"):
        try:
            a = read_jcamp(os.path.join(full, fn))
        except OSError:
            break
        td, nus = int(a.get("TD", 0) or 0), int(a.get("NusTD", 0) or 0)
        if td > 1 or nus > 1:
            nuc.append(_label(a.get("NUC1", "")))
            sparse = sparse or (nus > 1 and td != nus)
    n = len(nuc)
    prog = str(acq.get("PULPROG", "")).strip()
    return f"{prog}  {n}D{' NUS' if sparse else ''} " + " / ".join(x for x in nuc if x) if n > 1 else prog


def _peak_dims(state):
    """The dimensions of the open experiment for a peak table, the direct dimension first (1H, then 15N): [dict(axis, sf_mhz)]."""
    try:
        ax = list(state.spec.axes)[::-1] if state.spec is not None and state.spec.data.ndim == 3 else []
        d = [dict(axis=a.label, sf_mhz=round(float(a.obs_mhz), 4)) for a in ax]
        return d or [dict(axis="1H"), dict(axis="15N")]
    except Exception:
        return [dict(axis="1H"), dict(axis="15N")]


class ListDir(str):
    """A folder of an experiment together with the name of one of its peak lists (``up`` / ``down`` of an IPAP experiment); peaktable.peaks_path reads the name."""
    list_name = None


def _peak_job_dir(state, job):
    """The folder of the experiment whose peak table a request is about: the open one, or ``job`` (a folder of the project). ``job:up`` / ``job:down``: the list of that
    spectrum of an IPAP experiment (``peaks-up.json``)."""
    name = None
    if job and ":" in str(job):
        job, name = str(job).split(":", 1)
        if name not in ("up", "down"):
            raise ValueError(f"no such peak list: {name}")
    if not job:
        d = state.expdir
    else:
        job = str(job)
        d = os.path.join(state.project or "", job)
        if not state.project or os.path.basename(job) != job or not os.path.isdir(d):
            raise ValueError(f"no such experiment: {job}")
    if name:
        d = ListDir(d)
        d.list_name = name
    return d


def _peak_spectrum(state, ed, spectrum=None):
    """The processed 2D spectrum to read peak heights and positions from: the ``spectrum`` the page names (a .ucsf inside the project), else the job's own
    ``<job>-PheasantNMR.ucsf``, else, for a series (planes), its first saved plane. None when there is nothing."""
    if spectrum:
        p = os.path.realpath(str(spectrum))
        root = os.path.realpath(state.project or "")
        if not (state.project and p.lower().endswith(".ucsf") and os.path.isfile(p) and (p == root or p.startswith(root + os.sep))):
            raise ValueError("that spectrum is not a .ucsf of this project")
        return p
    up = find_ipap(ed, ed.list_name) if getattr(ed, "list_name", None) else find_ucsf(ed)
    if up:
        return up
    import glob
    planes = sorted(glob.glob(os.path.join(paths.out_dir(ed), "*.ucsf")))
    return planes[0] if planes else None


def peaks_for(state, expdir=None):
    """The peak table of the open experiment (or of ``expdir``, another experiment of the project): its ``peaks.json``; else made from its Analysis (not saved); else an empty one. Returns (table, source)."""
    expdir = expdir or state.expdir
    t = peaktable.load(expdir)
    if t is not None:
        return t, "file"
    job = os.path.basename(expdir.rstrip("/"))
    exp = (exptype.classify(expdir) or {}).get("label", "")
    if getattr(expdir, "list_name", None):                      # the list of one spectrum of an IPAP experiment: nothing is made from the Analysis
        return peaktable.new_table(job, _peak_dims(state), exp), "new"
    jf = paths.job_analysis_path(expdir)
    if os.path.isfile(jf):
        try:
            a = json.load(open(jf))
            if a.get("peaks"):
                return peaktable.from_analysis(a, _peak_dims(state), job, exp), "analysis"
        except (OSError, ValueError):
            pass
    return peaktable.new_table(job, _peak_dims(state), exp), "new"


def funcs_windows():
    return set(f.WINDOWS) | {"none"}


def window_axis(state, which):
    """(points, sweep width in Hz) of one dimension for the preview of a window function: ``which`` d = direct, i = indirect (1D / 2D), f3 / f2 / f1 (3D)."""
    if state.is3d:
        a = {k: read_jcamp(os.path.join(state.expdir, fn)) for k, fn in (("f3", "acqus"), ("f2", "acqu2s"), ("f1", "acqu3s"))}
        k = {"d": "f3", "i": "f2"}.get(which, which)
        ax = a[k]
        td = int(ax.get("NusTD") or ax.get("TD") or 0) if k != "f3" else int(ax.get("TD") or 0)
        return (td // 2 if k != "f3" else td // 2), float(ax["SW_h"])
    spec = state.spec
    if which in ("d", "f3") or spec.data.ndim == 1:
        return int(spec.axes[-1].td or spec.data.shape[-1]), float(spec.axes[-1].sw_hz)
    return int(spec.data.shape[0]), float(spec.axes[0].sw_hz)


def _flat_params(d, prefix=""):
    """A nested parameter dict as (name, value) rows: ``sp.off = 0.5``."""
    rows = []
    for k, v in d.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            rows += _flat_params(v, name + ".")
        elif not isinstance(v, (list, tuple)) or len(v) <= 8:
            rows.append((name, v))
    return rows


def processing_info(state):
    """What the information page shows about the processing: the parameters in the session now, the size of the result on screen, and the settings
    saved with the job. Not a claim that the two agree: the page shows both."""
    if state.is3d:
        now = state.params3d if isinstance(state.params3d, dict) else {}
        kind = "3D"
    else:
        now = state.params if isinstance(state.params, dict) else {}
        kind = "series" if state.series_kind == "planes" else "2D"
    shown = None
    if state.view:
        m = state.view.get("meta", {})
        if m.get("rows"):
            shown = dict(rows=m["rows"], cols=m["cols"], source=m.get("source"), row=m.get("row"), col=m.get("col"))
    return dict(kind=kind, params=[dict(name=k, value=v) for k, v in _flat_params(now)], shown=shown, referencing=_referencing_info(state, now),
                calibration=(state.calibration3d if state.is3d else (now.get("calibration") if isinstance(now, dict) else None)),
                shift_notes=_shift_notes(state.expdir, 3 if state.is3d else 2))


def _referencing_info(state, now):
    """The water / temperature referencing for the information page: on or off, the temperature, and the carrier of every axis before and after (15N and 13C follow the 1H zero through the IUPAC
    ratios). A 3D is referenced when its processing was run with the box ticked (the same settings as the 2D); the axes of a 3D are read from the acquisition files. ``ok`` False when the data are
    not 1H-detected or there is nothing to read the axes from."""
    ref = (now.get("ref") if isinstance(now, dict) else None) or {}
    out = dict(on=bool(ref.get("on")), ok=False, is3d=bool(state.is3d))
    try:
        from types import SimpleNamespace
        from .bruker import _label
        from .reference import settings, new_carriers
        spec = getattr(state, "spec", None)
        if state.is3d:                                   # the axes from the acquisition files, F1, F2, direct last (the order of a processed 3D)
            ax, te = [], None
            for fn in ("acqu3s", "acqu2s", "acqus"):
                a = read_jcamp(os.path.join(state.expdir, fn))
                sfo = float(a.get("SFO1", 0))
                ax.append(SimpleNamespace(label=_label(a.get("NUC1", "")), obs_mhz=sfo, car_ppm=float(a.get("O1", 0)) / sfo if sfo else 0.0))
                te = a.get("TE", te) if fn == "acqus" else te
            spec = SimpleNamespace(axes=ax, meta=dict(te=float(te) if te not in (None, "") else None))
        if spec is not None:
            st_ = settings(spec, dict(ref))
            if st_ is not None:
                out.update(ok=True, temp=st_["temp"], water_obs=st_["water_obs"], water_ref=st_["water_ref"],
                           carriers=[dict(label=l, old=o, new=n) for l, o, n in new_carriers(spec, dict(ref))])
    except Exception:
        pass
    return out


def _axis_shift(state):
    """How far the processing of the open experiment moves each axis from the nominal one (ppm): the water / temperature referencing (if on) plus the confirmed offsets of the calibration. One value per
    dimension of a peak table, the direct dimension first. None when it cannot be known (no spectrum). The peaks of the job follow this (``peaktable.follow_frame``)."""
    from types import SimpleNamespace
    from .bruker import _label
    from .reference import new_carriers
    if state.mode != "phase" or not state.expdir:
        return None
    if state.is3d:                           # not for a 3D yet: a saved cube does not say which axes it was made with (cubes made before the referencing was applied in 3D carry a ticked box that was never used)
        return None
    if False:
        ax = []
        for fn in ("acqu3s", "acqu2s", "acqus"):
            a = read_jcamp(os.path.join(state.expdir, fn))
            sfo = float(a.get("SFO1", 0))
            ax.append(SimpleNamespace(label=_label(a.get("NUC1", "")), obs_mhz=sfo, car_ppm=float(a.get("O1", 0)) / sfo if sfo else 0.0))
            te = a.get("TE") if fn == "acqus" else None
        spec = SimpleNamespace(axes=ax, meta=dict(te=float(te) if te not in (None, "") else None))
        p3 = state.params3d if isinstance(state.params3d, dict) else {}
        ref = p3.get("ref") or (state.params or {}).get("ref") or {}
        off = ((p3.get("calibration") if isinstance(p3.get("calibration"), dict) else None) or (state.calibration3d or {}).get("offsets") or {})
        off = off.get("offsets", off) if isinstance(off, dict) else {}
        cal = [float(off.get(d, 0) or 0) for d in ("f1", "f2", "f3")]
    else:
        spec = state.spec
        if spec is None:
            return None
        p = state.params if isinstance(state.params, dict) else {}
        if getattr(state, "auto_ucsf", False):           # a saved spectrum on the screen: the parameters it was made with (not those of the job just opened)
            p = getattr(state, "view_frame", None)
            if not isinstance(p, dict):
                return None                               # a saved file that does not say how it was made: the table is left as it is
        ref = p.get("ref") or {}
        off = ((p.get("calibration") or {}).get("offsets") or {})
        cal = [float(off.get(d, 0) or 0) for d in ("f1", "f2")][-len(spec.axes):]
        if len(cal) < len(spec.axes):
            cal = [0.0] * (len(spec.axes) - len(cal)) + cal
    delta = [0.0] * len(spec.axes)
    if ref.get("on"):
        nc = new_carriers(spec, dict(ref))
        if nc:
            delta = [n - o for _, o, n in nc]
    return [d + c for d, c in zip(delta, cal)][::-1]


def _on_spectrum(state, axes, pts, sn=5.0):
    """Share of the peaks (``pts``: [ppm per dimension], ``axes``: the nucleus of each dimension of the table, matched to the rows / columns of the 2D on the
    screen) that sit within one point of a local maximum of |intensity| above ``sn`` x noise; None without a 2D view or other nuclei (peaktable.ALIGN)."""
    v = state.view
    if not v or not v.get("meta", {}).get("ready") or not pts:
        return None
    m = v["meta"]
    labs = [m["row"]["label"], m["col"]["label"]]
    if len(axes) != 2 or sorted(axes) != sorted(labs) or labs[0] == labs[1]:
        return None
    d = np.abs(np.frombuffer(v["raw"], dtype="<f4").reshape(m["rows"], m["cols"]))
    thr, hit, n_ok = sn * float(m.get("noise") or 0.0), 0, 0
    for p in pts:
        if len(p) != 2 or any(x is None for x in p):
            continue
        ppm = dict(zip(axes, p))
        i0 = int(round((m["row"]["hi"] - ppm[labs[0]]) / m["row"]["dppm"]))
        j0 = int(round((m["col"]["hi"] - ppm[labs[1]]) / m["col"]["dppm"]))
        if not (2 <= i0 < m["rows"] - 2 and 2 <= j0 < m["cols"] - 2):
            continue
        n_ok += 1
        w = d[i0 - 1:i0 + 2, j0 - 1:j0 + 2]
        a, b = np.unravel_index(int(np.argmax(w)), w.shape)
        ii, jj = i0 - 1 + a, j0 - 1 + b
        if d[ii, jj] >= thr and d[ii, jj] >= d[ii - 1:ii + 2, jj - 1:jj + 2].max():
            hit += 1
    return hit / n_ok if n_ok else None


def _shift_notes(expdir, ndim=3):
    """The SR notes of the pulse program for the calibration panel; a file that cannot be read or parsed gives no notes, never an error for the page."""
    try:
        return calibration.suggestions(expdir, ndim)
    except Exception:
        return []


def stack_1d(project, names, p, auto=False):
    """Process 1D experiments of ``project`` with the parameters ``p`` and return them for a stacked plot, at full resolution and compact: per job
    dict(name, title, te, ns, label, p0, p1, n, hi, dppm, y) with ``y`` = the real spectrum as little-endian float32 in base64 and the ppm of
    point i = ``hi - i * dppm``. The browser keeps them, so a change of the ppm range only draws again. ``auto``: ACME auto-phase of every spectrum
    instead of the p0 / p1 of ``p``. The ``ext`` of ``p`` is ignored (the range is chosen in the browser). A job that cannot be processed returns
    dict(name, error)."""
    import base64
    from .pipeline import direct_ft_1d, finish_1d
    p = merged(p)
    out = []
    for name in list(names)[:200]:
        name = os.path.basename(str(name))
        d = os.path.join(project, name)
        try:
            spec = read_bruker(d)
            if spec.data.ndim != 1:
                raise ValueError("not a 1D experiment")
            s = direct_ft_1d(spec, p)
            pp = dict(p, ext=None)
            if auto:
                pp["p0"], pp["p1"] = f.autophase_acme(s.data)
            r = finish_1d(s, pp)
            y = np.real(r.data).astype("<f4")
            try:
                ns = int(read_jcamp(os.path.join(d, "acqus")).get("NS", 0) or 0)
            except OSError:
                ns = 0
            title = ""
            try:
                with open(os.path.join(d, "pdata", "1", "title"), errors="replace") as fh:
                    title = next((ln.strip() for ln in fh if ln.strip()), "")
            except OSError:
                title = auto_title(d)
            out.append(dict(name=name, title=title, te=spec.meta.get("te"), ns=ns, label=r.x.label, p0=float(pp["p0"]), p1=float(pp["p1"]),
                            n=int(len(y)), hi=float(r.x.hi_ppm), dppm=float(r.x.dppm), y=base64.b64encode(y.tobytes()).decode("ascii")))
        except Exception as e:
            out.append(dict(name=name, error=f"{type(e).__name__}: {e}"))
    return out


def strips_jobs(state):
    """For the Strips page: the experiments of the project with a saved cube (axes, calibration state) and those with a peak list (HSQC lists to pick from)."""
    from . import strips
    cubes, lists = [], []
    proj = state.project
    if not proj or not os.path.isdir(proj):
        return dict(cubes=cubes, lists=lists)
    for name in sorted(os.listdir(proj), key=paths.job_key):
        full = os.path.join(proj, name)
        if name.startswith(".") or not os.path.isdir(full):
            continue
        path = paths.find_ipap(full, "3D") if is_bruker(full) else None
        if path:
            try:
                axes = strips.header(path)
                ex = (exptype.classify(full) or {})
                off, dec = None, None
                try:
                    pj = json.load(open(paths.params3d_path(full)))
                    c = pj.get("calibration") or {}
                    off, dec = c.get("offsets"), c.get("decisions")
                except (OSError, ValueError):
                    pass
                try:
                    notes = [dict(dim=n["dim"], text=n["text"], ppm=n["ppm"]) for n in calibration.suggestions(full, 3)]
                except Exception:
                    notes = []
                cubes.append(dict(job=name, experiment=ex.get("label", ""), kind=ex.get("kind", ""), axes=axes, roles=strips.default_roles(axes),
                                  offsets=off, decisions=dec, sr_notes=notes, file=os.path.basename(path)))
            except Exception as e:
                cubes.append(dict(job=name, error=f"{type(e).__name__}: {e}"))
        try:
            t = peaktable.load(full)
        except Exception:
            t = None
        if t and t.get("peaks"):
            lists.append(dict(job=name, n=len(t["peaks"]), dims=[d.get("axis") for d in t.get("dims", [])], experiment=(t.get("spectrum") or {}).get("experiment", "")))
    return dict(project=proj, cubes=cubes, lists=lists, current=os.path.basename(state.expdir.rstrip("/")) if state.expdir else "")


def strips_peaks(state, job):
    t = peaktable.load(os.path.join(state.project, job))
    if not t:
        return dict(job=job, dims=[], peaks=[])
    out = []
    for q in t.get("peaks", []):
        try:
            out.append(dict(id=q["id"], label=(peaktable.label_of(q.get("assignment") or {}) if peaktable.is_assigned(q.get("assignment") or {}) else ""), ppm=[(p or {}).get("ppm") for p in q.get("pos", [])]))
        except Exception:
            continue
    return dict(job=job, dims=[d.get("axis") for d in t.get("dims", [])], peaks=out)


# ---------------------------------------------------------------- 3D peak picking (the same method as the 2D one; picking.py works on any number of dimensions)
_P3_CACHE = {}              # (cube key, sign, drop) -> every candidate down to 3 x noise (the page applies the thresholds itself)


def _p3_dir(state, job):
    """(folder, folder) of an experiment: the peak list of a 3D experiment is its own ``peaks.json`` (the Peaks tab shows it), the dimensions in the order of a table,
    the direct dimension first (1H, 15N, 13C: the axes of the cube reversed). A ``peaks-3d.json`` of 0.5.3 development (axes of the cube in file order) is converted once."""
    job = str(job or "")
    d = os.path.join(state.project or "", job)
    if not job:
        raise ValueError("no 3D experiment chosen: no processed 3D cube is saved in this project (process the 3D with Auto-save on, or press Save cube)")
    if not state.project or os.path.basename(job) != job or not os.path.isdir(d):
        raise ValueError("no such experiment: %s" % job)
    old = ListDir(d)
    old.list_name = "3d"
    if peaktable.load(d) is None and os.path.isfile(peaktable.peaks_path(old)):
        t = peaktable.load(old)
        if t and len(t.get("dims", [])) == 3:
            t["dims"] = t["dims"][::-1]
            for q in t["peaks"]:
                q["pos"] = q["pos"][::-1]
            peaktable.save(d, t)
            os.replace(peaktable.peaks_path(old), peaktable.peaks_path(old) + ".converted")
    return d, d


def _p3_cube(state, job):
    from . import strips
    full = os.path.join(state.project or "", job)
    cur = os.path.basename(state.expdir.rstrip("/")) if state.expdir else ""
    path = paths.find_ipap(full, "3D")
    if job == cur and state.cube is not None and not path:
        return state.cube, ("live", id(state.cube))
    if path:
        st = os.stat(path)
        return strips.load_saved(path)[0], (path, st.st_mtime_ns, st.st_size)
    raise ValueError("experiment %s has no saved cube: process it with Auto-save on, or press Save cube" % job)


def peaks3d_get(state, job):
    d, ld = _p3_dir(state, job)
    t = peaktable.load(ld)
    return dict(table=t, file=os.path.basename(peaktable.peaks_path(ld)))


def peaks3d_pick(state, body):
    """Pick the peaks of the saved cube of ``job``. ``dry`` + ``all``: every candidate down to 3 x noise with its signal-to-noise and contrast (nothing is saved)."""
    import time
    from . import picking
    job = str(body.get("job") or "")
    d, ld = _p3_dir(state, job)
    cube, key = _p3_cube(state, job)
    sign, drop = int(body.get("sign", 0)), float(body.get("drop", 0.8))
    labs = [a.label for a in cube.axes]
    rl = labs[::-1]                                                 # the table has the direct dimension first
    if body.get("suggest") or body.get("decoy"):                         # the contrast by decoys (autopick.py): HSQC-root decoys with the project's HSQC table, else sign decoys
        from . import autopick as AP
        from .autoassign import service as aas
        kind = aas.saved_kind(d) or aas.kind_of_job(d)
        roots = AP.hsqc_roots_of(state.project, kind) if kind else None
        state.busy = dict(what="Choosing the settings by decoys", t0=time.time())
        try:
            lvl = body.get("level") if body.get("level") in AP.PICK_LEVELS else "standard"     # strict / standard / weak (the target FDR)
            if body.get("suggest"):
                cand = AP.candidates(cube.data, cube.axes)
                ch = AP.choose(cand, kind, cube.axes, roots, AP.fdr_for(kind, lvl))
                return dict(suggest=dict(method=ch["method"], mult=AP.MULT, contrast=round(ch["contrast"], 1), fdr=ch.get("fdr"), kind=kind,
                                         n=int(ch["n"]) if ch.get("n") is not None else int((cand["con"] >= ch["contrast"]).sum()), n_on=ch.get("n_on"), roots=ch.get("roots"),
                                         strict=round(ch["strict"], 1) if ch.get("strict") else None, offset=ch.get("offset")))
            peaks, info = AP.pick3d(cube, kind, roots, AP.fdr_for(kind, lvl))
        finally:
            state.busy = None
        new = [peaktable.new_peak(0, list(map(float, pos[::-1])), height=float(h), pos_source="picked",
                                  origin=dict(kind="auto", method="decoy", **({"p": round(p, 3)} if p is not None else {}))) for pos, h, p in peaks]
        tol = [{"1H": 0.02, "15N": 0.2, "13C": 0.2}.get(n, 0.1) for n in rl]
        t = peaktable.load(ld)
        if t is None:
            t = peaktable.new_table(job, [dict(axis=a.label, sf_mhz=round(float(getattr(a, "obs_mhz", 0) or 0), 4)) for a in cube.axes[::-1]], (exptype.classify(d) or {}).get("label", ""))
        elif [x.get("axis") for x in t["dims"]] != rl:
            raise ValueError("the saved peak list has the dimensions %s, the cube %s" % (", ".join(str(x.get("axis")) for x in t["dims"]), ", ".join(rl)))
        before = len(t["peaks"])
        added = peaktable.merge(t, new, "add", origin=None, tol=tol)
        peaktable.save(ld, t)
        return dict(table=t, found=len(new), added=added, had=before, decoy={k: v for k, v in info.items() if k != "offset"})
    state.busy = dict(what="Picking the peaks of the 3D cube", t0=time.time())
    try:
        if body.get("dry") and body.get("all"):
            ck = (key, sign, drop)
            if ck not in _P3_CACHE:
                _P3_CACHE.clear()
                _P3_CACHE[ck] = picking.pick(cube.data, cube.axes, mult=3.0, contrast=0.0, sign=sign, drop=drop, max_peaks=20000)
            res = _P3_CACHE[ck]
            return dict(labels=labs, peaks=[pk["pos"] for pk in res["peaks"]], snr=[round(pk["snr"], 2) for pk in res["peaks"]],
                        contrast=[round(pk["contrast"], 2) for pk in res["peaks"]], sigma=res["noise"]["sigma"], sigma_global=res["noise"]["sigma_global"])
        res = picking.pick(cube.data, cube.axes, mult=float(body.get("mult", 6)), contrast=float(body.get("contrast", 10)), sign=sign, drop=drop)
    finally:
        state.busy = None
    tol = [{"1H": 0.02, "15N": 0.2, "13C": 0.2}.get(n, 0.1) for n in rl]
    new = [peaktable.new_peak(0, pk["pos"][::-1], height=pk["height"], pos_source="picked", origin=dict(kind="auto", snr=round(pk["snr"], 1), contrast=round(pk["contrast"], 1)))
           for pk in res["peaks"]]
    t = peaktable.load(ld)
    if t is None:
        t = peaktable.new_table(job, [dict(axis=a.label, sf_mhz=round(float(getattr(a, "obs_mhz", 0) or 0), 4)) for a in cube.axes[::-1]], (exptype.classify(d) or {}).get("label", ""))
    elif [x.get("axis") for x in t["dims"]] != rl:
        raise ValueError("the saved peak list has the dimensions %s, the cube %s" % (", ".join(str(x.get("axis")) for x in t["dims"]), ", ".join(rl)))
    before = len(t["peaks"])
    added = peaktable.merge(t, new, "add", origin=None, tol=tol)
    peaktable.save(ld, t)
    return dict(table=t, found=len(new), added=added, had=before, sigma=res["noise"]["sigma"], sigma_global=res["noise"]["sigma_global"], mult=res["mult"])


def strippick_api(state, path, body):
    """Strip picking at the HSQC peaks with a probability per peak (strippick.py): run (nothing saved), save (backup, then add / replace), strip (one root's 2D strip)"""
    import time
    from . import strippick
    from .autoassign import service as aas
    job = str(body.get("job") or "")
    d, ld = _p3_dir(state, job)
    cube, _ = _p3_cube(state, job)
    if path.endswith("/run"):
        state.busy = dict(what="Strip picking at the HSQC peaks", t0=time.time())
        try:
            r = strippick.run(state.project, job, cube, aas.saved_kind(d) or aas.kind_of_job(d), body.get("hsqc_job") or None, body.get("kind") or None)      # the pulse program when no kind was saved
        finally:
            state.busy = None
        return r
    if path.endswith("/save"):
        return strippick.save(state.project, job, cube, float(body.get("p_min", 0.7)), str(body.get("mode") or "add"), (exptype.classify(d) or {}).get("label", ""))
    return strippick.strip(job, cube, int(body.get("root", 0)), float(body["wh"]) if body.get("wh") else None)


def _hsqc_check_3d(cube, expdir: str, rev):
    """Every HSQC-based 3D must match the 15N- or 13C-HSQC of its project (hsqccheck.py). With REV "auto" a 15N axis that is mirrored against the HSQC is
    reversed here (the automatic decision of the processing was wrong); a REV chosen by hand is not changed, the page only warns. The result is in cube.meta["hsqc_check"]."""
    from . import hsqccheck
    try:
        chk = hsqccheck.check(cube, os.path.dirname(os.path.abspath(expdir)), os.path.basename(os.path.abspath(expdir)))
    except Exception as e:                                             # the check must never stop the processing
        chk = dict(level="unknown", text="the HSQC check failed: %s" % e)
    if chk.get("level") == "mirrored" and chk.get("nucleus") == "15N" and rev == "auto":
        cube = hsqccheck.flip_axis(cube, chk["axis"])
        cube.meta["rev15n"] = not bool(cube.meta.get("rev15n"))
        chk.update(fixed=True, text=chk["text"] + "; the 15N axis was reversed automatically (REV auto), it now matches the HSQC")
    cube.meta["hsqc_check"] = chk
    return cube


def peaks3d_fit(state, body):
    """Line shape fit (fitting3d.py) of the peaks of the 3D list on the saved cube: height, volume with errors, line widths of the ticked peaks (``ids``, else all)."""
    import time
    from . import picking, fitting3d
    job = str(body.get("job") or "")
    d, ld = _p3_dir(state, job)
    cube, key = _p3_cube(state, job)
    t = peaktable.load(ld)
    if t is None or not t["peaks"]:
        raise ValueError("there are no peaks to fit: pick them first")
    ax = cube.axes[::-1]                                              # table order: the direct dimension first
    if [x.get("axis") for x in t["dims"]] != [a.label for a in ax]:
        raise ValueError("the peak list of this experiment does not belong to this cube")
    model, lw = body.get("model", "gaussian"), body.get("lw", "group")
    sel = set(body["ids"]) if body.get("ids") is not None else {q["id"] for q in t["peaks"]}
    if not sel:
        raise ValueError("no peaks to fit: tick the peaks first")
    cax = cube.axes                                                   # the cube in file order; table dimension k is cube axis 2 - k
    pts = [tuple((cax[kc].hi_ppm - q["pos"][2 - kc]["ppm"]) / cax[kc].dppm for kc in range(3)) for q in t["peaks"]]
    t0 = time.time()
    state.busy = dict(what="Fitting the line shapes of the 3D peaks", t0=t0)
    try:
        sigma = picking.noise_estimate(cube.data)["sigma"]
        res = fitting3d.fit(cube.data, pts, sigma, model=model, lw=lw)
    finally:
        state.busy = None
    done, bad, mis, big = 0, [], [], 0
    for q, r in zip(t["peaks"], res):
        if q["id"] not in sel:
            continue
        if not r.get("ok"):
            bad.append(q["id"])
            continue
        for k in range(3):
            kc = 2 - k
            pe = r["pos_err"][kc]
            q["pos"][k]["err"] = None if pe is None else float(pe * cax[kc].dppm)
            q["pos"][k]["lw_hz"] = float(r["widths"][kc] * cax[kc].dppm * cax[kc].obs_mhz)
            if body.get("move"):
                q["pos"][k]["ppm"] = float(cax[kc].hi_ppm - r["pos"][kc] * cax[kc].dppm)
        if body.get("move"):
            q["pos_source"] = "optimized"
        q["height"], q["height_err"] = r["height"], r["height_err"]
        q["volume"], q["volume_err"] = r["volume"], r["volume_err"]
        q["fit"] = dict(model=model, lw=lw, group=r["group"], group_size=r["group_size"], rms=round(r["rms"], 2), misfit=round(r["misfit"], 4), at_bound=r["at_bound"],
                        widths_pts=[round(w, 3) for w in r["widths"][::-1]], noise=sigma, kind=r.get("fit_kind", "shape"))
        mis.append(r["misfit"])
        big = max(big, r["group_size"])
        done += 1
    peaktable.save(ld, t)
    heights = sum(1 for q, r in zip(t["peaks"], res) if q["id"] in sel and r.get("ok") and r.get("fit_kind") == "heights")
    return dict(table=t, fitted=done, failed=bad, seconds=round(time.time() - t0, 1), model=model, lw=lw, largest=big, heights_only=heights, mean_misfit=float(np.mean(mis)) if mis else None, max_misfit=float(np.max(mis)) if mis else None)


def peaks3d_edit(state, body):
    d, ld = _p3_dir(state, body.get("job"))
    t = peaktable.load(ld)
    if t is None:
        raise ValueError("there is no 3D peak list yet")
    if body.get("clear"):
        n = len(t["peaks"])
        t["peaks"] = []
    else:
        n = peaktable.delete_peaks(t, set(body.get("delete") or []))
    peaktable.save(ld, t)
    return dict(table=t, removed=n)



def strips_one(state, q):
    """One strip as JSON (the data base64, float32 little endian, rows = vertical ppm from high to low)."""
    import base64
    from . import strips
    job = q.get("job", [""])[0]
    full = os.path.join(state.project, job)
    cur = os.path.basename(state.expdir.rstrip("/")) if state.expdir else ""
    path = paths.find_ipap(full, "3D")
    if job == cur and state.cube is not None and not path:
        cube, st = state.cube, state.cube_stats()
    elif path:
        cube, st = strips.load_saved(path)
    else:
        raise ValueError(f"experiment {job} has no saved cube")
    rng = lambda k: (lambda a, _, b: (float(a), float(b)) if a != "" and b != "" else None)(*q.get(k, [""])[0].partition(":"))
    r = strips.strip(cube, int(q["fix"][0]), float(q["at"][0]), int(q["x"][0]), rng("xr"), int(q["y"][0]), rng("yr"))
    arr = r.pop("data")
    r.update(job=job, noise=st["noise"], max=st["max"], min=st["min"], shape=list(arr.shape), data=base64.b64encode(arr.astype("<f4").tobytes()).decode("ascii"))
    return r


def list_jobs(project):
    """Bruker experiment folders directly inside ``project``, numbered ones first
    in numeric order, each with its title and whether parameters were saved."""
    jobs = []
    for name in os.listdir(project):
        full = os.path.join(project, name)
        if name.startswith(".") or not paths.safe_label(name) or not is_bruker(full):          # a folder name with < > & " ' ` is never listed: the page writes job names into its markup
            continue
        title, title_all = "", ""
        try:
            with open(os.path.join(full, "pdata", "1", "title"), errors="replace") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
            title, title_all = (lines[0] if lines else ""), "\n".join(lines)
        except OSError:
            pass
        try:                                             # (the user puts the information of the data in the TopSpin title): the notes of the experiment
            from . import sampleinfo                     # (typed in Info) or else the whole TopSpin title, for the hover of the job list
            notes = (sampleinfo.load(full).get("notes") or "").strip() or title_all
        except Exception:
            notes = title_all
        title = title or auto_title(full)               # raw data without TopSpin processing have no title
        try:
            ex = exptype.classify(full)                  # what the experiment is, in words (from the pulse program and what ser holds)
        except Exception:
            ex = dict(label="", kind="full", text="", note="")
        try:
            pulprog = str(read_jcamp(os.path.join(full, "acqus")).get("PULPROG", ""))
        except OSError:
            pulprog = ""
        has_ucsf = has_spectrum(full)
        ndim = 1 + sum(os.path.exists(os.path.join(full, fn)) for fn in ("acqu2s", "acqu3s"))
        smi = _sm_info(full)                             # an SM-NOESY and its parts: say what each is (smnoesy.py)
        if smi and smi.get("part"):
            ex = dict(ex, label="3D %s-NOESY-HSQC (%s part of the SM-NOESY %s)" % (smi["part"], smi["part"], smi.get("parent") or ""))
        elif smi and smi.get("whole"):
            ex = dict(ex, label="3D SM-NOESY (13C + 15N; parts %s)" % ", ".join(smi["parts"]))
        jobs.append(dict(name=name, title=ex.get("label") or pulprog or title, topspin_title=title, exp_kind=ex.get("kind"), exp_text=ex.get("text", ""), exp_note=ex.get("note", ""), notes=notes[:800], pp_note=_pp_note(pulprog, full), pulprog=pulprog, ndim=ndim, has_ucsf=has_ucsf, has_params=bool(find_saved_params(full)),
                         has3d=os.path.isfile(paths.params3d_path(full)), saved=bool(find_saved_params(full)) or has_ucsf or os.path.isfile(paths.params3d_path(full)) or os.path.isfile(dosy.saved_path(full)),
                         mark=paths.read_mark(full)))
    jobs.sort(key=lambda j: paths.job_key(j["name"]))
    try:                                                   # a combined project (several data folders, multiproject.py): where each job comes from
        from . import multiproject
        src = multiproject.job_source(project)
    except Exception:
        src = {}
    for j in jobs:
        if j["name"] in src:
            j["source"] = src[j["name"]]
    return jobs


class State:
    remember_session = False          # set by serve(): only the running server writes the session file (not tests / scripts)
    is3d, cube, view3d = False, None, None          # a uniform 3D session (see threed.py): the processed cube and what the 2D view shows of it

    def __init__(self, expdir=None, params_file=None, ucsf=None):
        self.lock = threading.Lock()
        self.calc_lock = threading.Lock()       # one long calculation (IST of a NUS 2D) at a time; self.lock is not held meanwhile
        self.busy = None                        # what the long calculation is, for the page: dict(what, t0)
        self.ipap, self.ipap_set, self.view_comp, self.series_kind = False, None, None, None
        self.nplanes, self.series_layout_ = 1, 1
        self.params_file = params_file
        self.allow_browse = True
        self.view = None            # dict(meta=..., raw=bytes) of the processed 2D spectrum
        self.view_spec = None       # the previewed Spectrum and the parameters that made it
        self.view_params = None
        self.mode = "view" if ucsf else "phase"
        if expdir is None and not ucsf:          # no folder known yet (a first start): the page asks for it, see ``serve``
            self.mode, self.expdir, self.project, self.name = "home", "", "", ""
            self.params, self.spec = merged(None), None
            return
        if ucsf:
            from .ucsf import read_ucsf
            self.expdir = os.path.abspath(ucsf)
            self.project = os.path.dirname(self.expdir)      # the folder of the file: the Analysis tab and the sidebar list its .ucsf files
            self.name = os.path.splitext(os.path.basename(ucsf))[0]
            self.params = merged(None)
            self.spec = None
            self.set_view(read_ucsf(ucsf), file_order=True)
            return
        self.expdir = os.path.abspath(expdir)
        self.project = os.path.dirname(self.expdir)
        self.name = os.path.basename(self.expdir.rstrip("/"))
        self.params = merged(json.load(open(params_file)) if params_file else None)
        self._reset3d()
        self.is3d = is_3d(self.expdir)
        if self.is3d:                # a uniform 3D: phase on two planes (2D tools), then process the cube and look at projections / planes
            self._f2, self._f1 = {}, {}
            self.mode = "phase"
            self.set_plane(self._restore3d() or "f2f3")
            self.autoload_ucsf()
            return
        self.spec = read_bruker(self.expdir)
        self._f2 = {}   # key: sp params -> direct-FT spectrum
        self._f1 = {}   # key: (sp, p0, p1, ext) -> indirect-FT spectrum
        self.ipap = bool(self.spec.meta.get("ipap") or self.spec.meta.get("hetnoe"))   # interleaved data: several spectra from one experiment
        self.series_kind = "noe" if self.spec.meta.get("hetnoe") else ("ipap" if self.spec.meta.get("ipap") else None)
        self.ipap_set, self.view_comp = None, None   # processed parts of this session (IP/AP/up/down or NOE/REF)
        self.nplanes, self.series_layout_, self.series_auto = 1, 1, None
        self._auto_series()
        self.autoload_ucsf()

    def _auto_series(self):
        """A stack of planes (pseudo-3D relaxation series ...): set it up from the list files / the size of the 3rd dimension and a
        guess of the row layout (interleaved or one after the other); the user can still change both in the Series block."""
        self.series_auto = None
        if self.spec is None or self.series_kind:                 # hetNOE and IPAP are not stacks
            return
        try:
            sl = series_layout(self.expdir)
            if sl["nplanes"] > 1:
                g = guess_plane_layout(self.expdir, sl["nplanes"])
                self.set_series(sl["nplanes"], g["layout"])
                self.series_auto = dict(n=sl["nplanes"], layout=g["layout"], source=sl["source"], unit=sl["unit"], basis=g["basis"],
                                        confidence=g["confidence"], detail=g["detail"], list_mismatch=sl.get("list_mismatch") or [],
                                        delay_note=series_delay_note(self.expdir, sl["nplanes"]))
        except Exception as e:                                    # never prevent opening the experiment
            self.series_auto = dict(error=f"{type(e).__name__}: {e}")

    def _file_frame(self, path):
        """The processing parameters a saved spectrum was written with (its entry in the job's index.json), merged; None when the file does not say.: the peaks follow the axes of the
        spectrum on the screen, so a saved spectrum shown again needs the referencing / calibration it was made with, not the default parameters of a job just opened."""
        try:
            e = paths.read_index(self.expdir).get(os.path.basename(path)) or {}
            return merged(e["params"]) if isinstance(e.get("params"), dict) else None
        except Exception:
            return None

    def autoload_ucsf(self):
        """If this experiment already has <number>-PheasantNMR.ucsf, show it in the 2D view."""
        self.auto_ucsf = False
        self.view_frame = None
        if self.is3d:                                   # a saved cube comes back with its projection
            path = find_ipap(self.expdir, "3D")
            if path:
                from .ucsf import read_ucsf
                try:
                    self.cube = read_ucsf(path)
                    self.job3d = dict(state="done", msg="loaded " + os.path.basename(path), saved=True)
                    self.show3d("proj", 0)
                except Exception as e:
                    self.cube, self.job3d = None, dict(state="idle", msg=f"saved cube not read: {e}")
            return
        if getattr(self, "ipap", False):
            for comp, _ in self.comps():
                if find_ipap(self.expdir, comp):
                    from .ucsf import read_ucsf
                    try:
                        self.set_view(read_ucsf(find_ipap(self.expdir, comp)), file_order=True)
                        self.auto_ucsf, self.view_comp = True, comp
                        self.view_frame = self._file_frame(find_ipap(self.expdir, comp))
                    except Exception:
                        pass
                    return
            return
        path = find_ucsf(self.expdir)
        if path:
            from .ucsf import read_ucsf
            try:
                self.set_view(read_ucsf(path), file_order=True)
                self.auto_ucsf = True
                self.view_frame = self._file_frame(path)
            except Exception:
                pass

    def solvent_summary(self):
        """Declared and detected solvent of the current experiment (cached), with the reference hint for non-aqueous solvents."""
        if self.spec is None:
            return None
        key = (self.expdir, getattr(self.spec, "_sv", None))
        if getattr(self, "_solv_key", None) != self.expdir:
            from .solvent import detect
            try:
                self._solv = detect(self.spec, self.spec.meta.get("solvent", ""), self.spec.meta.get("te"))
            except Exception as e:      # never let a detection problem block the experiment
                self._solv = dict(declared=self.spec.meta.get("solvent", "").strip("<>"), family=None, detected=None, consistent=True,
                                  note=f"solvent check failed: {e}", evidence=[], tms=False)
            self._solv_key = self.expdir
            s = self._solv
        return self._solv

    def remember(self):
        """Keep the open project and job as the last session (see ``session.py``)."""
        if self.remember_session and self.project and self.expdir:
            session.save(self.project, os.path.basename(self.expdir.rstrip("/")))

    def go_home(self, path):
        """Use ``path`` as the home folder: a folder of Bruker experiments, a single experiment (its parent becomes
        the home folder) or a folder of .ucsf files. Returns a short description of what was found."""
        path = os.path.realpath(os.path.expanduser(path))
        if not os.path.isdir(path):
            raise ValueError("not a folder")
        if is_bruker(path):
            self.load_experiment(path)
            return dict(project=self.project, kind="experiments", experiments=len(list_jobs(self.project)))
        jobs = list_jobs(path)
        if jobs:
            first = session.last_job(path) if self.remember_session else None
            self.load_experiment(os.path.join(path, first or jobs[0]["name"]))       # back to the job last open in this folder
            self.project = path
            self.remember()
            return dict(project=path, kind="experiments", experiments=len(jobs))
        files = [f for f in sorted(os.listdir(path)) if f.lower().endswith(".ucsf")]
        if not files:
            raise ValueError("no Bruker experiments and no .ucsf files in this folder")
        from .ucsf import read_ucsf
        with self.lock:
            self.project, self.mode, self.spec, self.expdir = path, "view", None, os.path.join(path, files[0])
            self.ipap, self.ipap_set, self.view_comp, self.series_kind = False, None, None, None
        self.name = os.path.splitext(files[0])[0]
        self.set_view(read_ucsf(self.expdir), file_order=True)
        self.remember()
        return dict(project=path, kind="ucsf", files=len(files))

    def _reset3d(self):
        self.is3d, self.cube = False, None
        self.calibration3d = calibration.normalize()
        self.params3d = merged3d(None)
        self.job3d = dict(state="idle", msg="")
        self.view3d = None
        self.opts3d, self.saved3d = dict(rev="auto", lp=False, poly=False, poly_order=1, ist=dict(itr=nusmod.IST_DEFAULTS["itr"], gamma=nusmod.IST_DEFAULTS["gamma"])), None
        self.td3d, self.plane, self.plane_params = None, None, {}        # the time-domain cube, the plane being phased and the parameters of each plane

    def _clear_caches(self):
        """Forget everything computed from the previous experiment (direct / indirect FT, the 1D spectrum, the cos / sin parts, the solvent check).
        The keys of these caches are the processing parameters only, so a cache left over from another experiment would be served for the new one."""
        self._f2, self._f1 = {}, {}
        for a in ("_ab", "_ab_key", "_f1d", "_f1d_key", "_solv_key"):
            if hasattr(self, a):
                delattr(self, a)

    def load_experiment(self, expdir):
        """Switch the phasing session to another Bruker experiment folder."""
        if is_3d(expdir):
            with self.lock:
                self.expdir = os.path.abspath(expdir)
                self.project = os.path.dirname(self.expdir)
                self.name = os.path.basename(self.expdir.rstrip("/"))
                self.params = merged(None)
                self.spec, self.ipap, self.series_kind, self.ipap_set, self.view_comp = None, False, None, None, None
                self.nplanes, self.series_layout_ = 1, 1
                self._clear_caches()
                self.view = self.view_spec = self.view_params = None
                self.mode = "phase"
                self._reset3d()
                self.is3d = True
            self.set_plane(self._restore3d() or "f2f3")
            self.autoload_ucsf()
            self.remember()
            return
        spec = read_bruker(expdir)
        with self.lock:
            self._reset3d()
            self.expdir = os.path.abspath(expdir)
            self.project = os.path.dirname(self.expdir)
            self.name = os.path.basename(self.expdir.rstrip("/"))
            self.params = merged(None)
            self.spec = spec
            self.ipap = bool(spec.meta.get("ipap") or spec.meta.get("hetnoe"))
            self.series_kind = "noe" if spec.meta.get("hetnoe") else ("ipap" if spec.meta.get("ipap") else None)
            self.ipap_set, self.view_comp = None, None
            self.nplanes, self.series_layout_ = 1, 1
            self._clear_caches()
            self.view = self.view_spec = self.view_params = None
            self.mode = "phase"
        self._auto_series()
        self.autoload_ucsf()
        self.remember()

    # ---- uniform 3D: process in a thread, then look at projections / planes in the 2D view
    def _is_nus(self):
        return nusmod.is_nus_3d(self.expdir) and not _is_uniform_3d(self.expdir)

    def info_calibration2d(self):
        """The calibration panel of a 2D or a series (F1 indirect, F2 direct)."""
        roles = ("F1 indirect", "F2 direct")
        axes = [dict(role=r, label=a.label, obs=a.obs_mhz) for r, a in zip(roles, [self.spec.axes[0], self.spec.axes[-1]])]
        return dict(calibration=calibration.normalize(self.params.get("calibration")), shift_notes=_shift_notes(self.expdir, 2), axes=axes)

    def set_calibration2d(self, value):
        """Keep the confirmed offsets with the 2D parameters and in the job's params file; the page reloads and reprocesses."""
        value = calibration.normalize(value)
        p = merged(self.params)
        p["calibration"] = value
        write_params_txt(params_path(self.expdir), p, source=self.expdir)
        self.params = p
        self._clear_caches()
        return value

    def info3d(self):
        """Axes of a 3D experiment from its acquisition files (direct dimension first) and the current processing parameters."""
        from .bruker import _label
        axes = []
        for fn, role in (("acqus", "F3 direct"), ("acqu2s", "F2"), ("acqu3s", "F1")):
            a = read_jcamp(os.path.join(self.expdir, fn))
            axes.append(dict(label=_label(a.get("NUC1", "")), role=role, td=int(a.get("NusTD") or a.get("TD", 0)) if self._is_nus() and fn != "acqus" else int(a.get("TD", 0)), sw_hz=float(a.get("SW_h", 0)), obs=float(a.get("SFO1", 0)),
                             mode=int(a.get("FnMODE", 0) or 0)))
        return dict(axes=axes, params=self.params3d, opts=self.opts3d, saved=self.saved3d, calibration=self.calibration3d, shift_notes=_shift_notes(self.expdir), nus=(nusmod.read_nus_summary(self.expdir) if self._is_nus() else None))

    def cube_stats(self):
        """Noise and largest |value| of the whole cube, and per axis the index of the plane with the strongest signal (cached for this cube)."""
        c = self.cube
        if getattr(self, "_stats_for", None) is not c:
            d = c.data
            ab = np.abs(d)
            self._stats = dict(noise=float(np.median(ab[:, :, ::4]) / 0.6745), max=float(ab.max()),
                               best=[int(np.argmax(ab.max(axis=tuple(j for j in range(3) if j != a)))) for a in range(3)])
            self._stats_for = c
        return self._stats

    def status3d(self):
        c = self.cube
        out = dict(self.job3d, has_cube=c is not None, params=self.params3d, view=self.view3d, plane=self.plane, planes_set=sorted(self.plane_params))
        if c is not None:
            best = self.cube_stats()["best"]
            out["cube"] = [dict(label=a.label, n=int(n), hi=float(a.hi_ppm), dppm=float(a.dppm), obs=float(a.obs_mhz), best=best[i]) for i, (a, n) in enumerate(zip(c.axes, c.data.shape))]
        return out

    _SHARED_DIRECT = ("p0", "p1", "ext", "sol")          # the 1H (direct) dimension is the same in both planes of a 3D: these follow the plane edited last

    def _sync_direct(self, src):
        """Copy the 1H settings of plane ``src`` to the other plane, so the phase found on one plane is the one the other starts from (and the cube uses)."""
        dst = "f1f3" if src == "f2f3" else "f2f3"
        if src in self.plane_params and dst in self.plane_params:
            a, b = self.plane_params[src], self.plane_params[dst]
            for k in self._SHARED_DIRECT:
                b[k] = json.loads(json.dumps(a[k]))

    def _opts3d(self, o):
        """The 3D options of the page: REV, LP, POLY and (NUS) the IST settings, with defaults for what is missing."""
        i = o.get("ist") or {}
        ist = dict(itr=int(i.get("itr") or nusmod.IST_DEFAULTS["itr"]), gamma=float(i.get("gamma") or nusmod.IST_DEFAULTS["gamma"]),
                   extend=float(i.get("extend") or nusmod.IST_DEFAULTS["extend"]))
        if not 1 <= ist["itr"] <= 20000 or not 0.5 < ist["gamma"] < 1.0:
            raise ValueError("IST: iterations 1 ... 20000 and threshold factor between 0.5 and 1")
        if not 1.0 <= ist["extend"] <= 4.0:
            raise ValueError("IST: the extension of the time domain must be between 1 and 4 times the acquired grid")
        win = {k: dict(v) for k, v in (o.get("win") or {}).items() if k in ("f3", "f2", "f1") and isinstance(v, dict) and v}
        for v in win.values():
            if v.get("type", "sp") not in funcs_windows():
                raise ValueError("unknown window function " + str(v.get("type")))
        order = int(o.get("poly_order") or 1)
        if order not in POLY_ORDERS:
            raise ValueError("POLY order must be one of " + ", ".join(str(x) for x in POLY_ORDERS))
        return dict(rev=o.get("rev", "auto"), lp=bool(o.get("lp")), poly=bool(o.get("poly")), poly_order=order, ist=ist, win=win)

    def copy_params3d(self, job):
        """Take the phases and options of another job's saved 3D parameters (same kind of experiment, processed before): the plane parameters replace the
        ones of this job, nothing is processed."""
        path = paths.params3d_path(os.path.join(self.project, str(job)))
        doc = json.load(open(path))
        planes = {k: merged(v) for k, v in (doc.get("planes") or {}).items() if k in ("f2f3", "f1f3")}
        if not planes:
            raise ValueError(f"job {job} has no saved 3D parameters")
        keep = self.plane or "f2f3"
        self.plane_params = planes
        self.opts3d = self._opts3d(dict(doc.get("options") or {}, ist=self.opts3d.get("ist")))
        self.params = self.plane_params.get(keep) or self._plane_defaults(keep)
        self.plane_params[keep] = self.params
        self._f2, self._f1 = {}, {}
        self.view = self.view_spec = self.view_params = None
        return dict(plane=keep, params=self.params, opts=self.opts3d)

    def save_params3d(self, opts=None, params=None):
        """Write ``<job>/PheasantNMR/PheasantNMR-3D.params.json``: the parameters of both phasing planes, the plane being phased and the 3D options (REV, LP, POLY)."""
        import datetime
        if params:
            self.params = merged(params)
        if self.plane:
            self.plane_params[self.plane] = self.params
            self._sync_direct(self.plane)
        if opts:
            self.opts3d = self._opts3d(opts)
        path = paths.params3d_path(self.expdir)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        doc = dict(format=1, pheasant=__version__, job=paths.job_name(self.expdir), saved=datetime.datetime.now().isoformat(timespec="seconds"),
                   plane=self.plane, options=self.opts3d, calibration=self.calibration3d, calibration_notes=_shift_notes(self.expdir), planes={k: {kk: vv for kk, vv in v.items() if kk != "display"} for k, v in self.plane_params.items()})
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(doc, fh, indent=1)
        os.replace(tmp, path)
        self.saved3d = dict(path=path, when=doc["saved"].replace("T", " ")[:16])
        return path

    def _restore3d(self):
        """Read the saved 3D parameters of this job into the session (nothing is processed); returns the plane that was being phased, or None."""
        path = paths.params3d_path(self.expdir)
        try:
            doc = json.load(open(path))
            self.calibration3d = calibration.normalize(doc.get("calibration"))
            self.plane_params = {k: merged(v) for k, v in (doc.get("planes") or {}).items() if k in ("f2f3", "f1f3")}
            o = doc.get("options") or {}
            self.opts3d = self._opts3d(o)
            self.saved3d = dict(path=path, when=str(doc.get("saved", "")).replace("T", " ")[:16])
            plane = doc.get("plane") if doc.get("plane") in self.plane_params else None
            if plane:
                self._sync_direct(plane)
            return plane
        except (OSError, ValueError, TypeError, AttributeError):
            self.plane_params, self.saved3d = {}, None
            return None

    def _plane_defaults(self, which):
        """2D parameters for a plane of a 3D: the usual 3D windows, 1H region of the amides, no LP, no POLY (the cube is first checked without them)."""
        d = merged3d(None)
        p = merged(None)
        p.update(sp=dict(d["f2"]["sp"]), ext=list(d["f3"]["ext"]), sol=dict(on=True, fl=16, shape=2))
        try:                                                           # an SM-NOESY: the whole 1H window (its 13C part lies below the amide region)
            from . import smnoesy
            if smnoesy.is_sm(self.expdir):
                p.update(ext=None)
        except Exception:
            pass
        p["lp"]["on"] = False
        if which == "f1f3" and "f2f3" in self.plane_params:       # the 1H phase found on the first plane is the starting point
            a = self.plane_params["f2f3"]
            p.update(p0=a["p0"], p1=a["p1"], ext=a["ext"], sol=dict(a["sol"]))
        return p

    def set_plane(self, which, params=None):
        """Switch to a plane of the cube for phasing: ``"f2f3"`` (1H x 15N, first 13C point) or ``"f1f3"`` (1H x 13C, first 15N point). The parameters
        of the plane left are kept, ``params`` (from the page) first."""
        if self.td3d is None:
            self.td3d = read_bruker_3d(self.expdir)
        if params and self.plane:
            self.plane_params[self.plane] = merged(params)
        if self.plane:
            self._sync_direct(self.plane)                         # the 1H phase set on the plane being left carries over
        offsets = self.calibration3d["offsets"]
        raw = calibration.shifted(self.td3d, [offsets[d] for d in calibration.DIMS])
        spec = plane_spectrum(raw, which)
        with self.lock:
            self.spec, self.plane = spec, which
            self.params = self.plane_params.get(which) or self._plane_defaults(which)
            self.plane_params[which] = self.params
            self._f2, self._f1 = {}, {}
            for a in ("_ab_key", "_f1d_key", "_solv_key"):
                if hasattr(self, a):
                    delattr(self, a)
            self.view = self.view_spec = self.view_params = None
        return dict(plane=which, params=self.params)

    def cancel3d(self):
        with self.lock:
            if self.job3d.get("state") in ("running", "stopping"):
                self._cancel3d.set()
                self.job3d.update(state="stopping", msg="Stopping…")
        return self.status3d()

    def process3d(self, opts, params=None):
        _sm_guard(self.expdir)
        import time
        expdir = self.expdir
        if params:                                           # the settings on the page, also when the plane was not processed
            self.params = merged(params)
        with self.lock:
            if self.job3d.get("state") in ("running", "stopping"):
                raise ValueError("a 3D job is already running (one heavy job at a time)")
            self._cancel3d = cancel = threading.Event()
            from .parallel import default_workers
            w = (opts or {}).get("workers")
            if w not in (None, ""):                                  # the number of cores chosen on the page: kept for the next time
                workers = usersettings.save_workers(w)
            else:
                workers = default_workers()
            self.job3d = dict(state="running", msg="reading the data", frac=0.0, t=0.0, workers=workers)
        self.plane_params[self.plane] = self.params
        self._sync_direct(self.plane)
        opts = opts or {}
        self.opts3d = self._opts3d(opts)
        p = merged3d(params_from_planes(self.plane_params.get("f2f3") or self._plane_defaults("f2f3"), self.plane_params.get("f1f3"),
                                        rev=opts.get("rev", "auto"), lp=bool(opts.get("lp")), poly=bool(opts.get("poly")),
                                        poly_order=self.opts3d["poly_order"]))
        for dim, wv in (self.opts3d.get("win") or {}).items():       # window functions chosen on the page (the defaults of threed.py otherwise)
            p[dim]["sp"] = dict(wv)
        p["calibration"] = dict(self.calibration3d["offsets"])
        p["ref"] = dict(merged(self.params).get("ref") or {})              # the water / temperature referencing of the page (params_from_planes does not carry it)
        t0 = time.time()

        def run():
            try:
                def prog(m, fr=None):
                    if not cancel.is_set():
                        self.job3d.update(msg=m, frac=fr, t=round(time.time() - t0, 1))
                if nusmod.is_nus_3d(expdir) and not _is_uniform_3d(expdir):
                    cube = nusmod.process_nus_3d(expdir, p, ist=self.opts3d["ist"], progress=prog, cancel=cancel, workers=workers)
                else:
                    cube = process_3d(_read_uniform_3d(expdir), p, progress=prog, cancel=cancel, workers=workers)
                if cancel.is_set():
                    from .parallel import ProcessingCancelled
                    raise ProcessingCancelled("Stopped by user")
                if self.expdir != expdir:                         # another experiment was opened meanwhile
                    return
                try:                                              # axis fixes found by autoPilot (axischeck.py) before the HSQC check, so a 15N mirror is not reversed twice
                    from . import axischeck
                    cube = axischeck.apply_saved(cube, expdir)
                except Exception:
                    pass
                cube = _hsqc_check_3d(cube, expdir, opts.get("rev", "auto"))     # the cube against the 15N / 13C HSQC of the project (REV auto: a mirrored 15N axis is reversed)
                with self.lock:
                    self.cube, self.params3d = cube, p
                self.show3d("proj", 0)
                self.job3d = dict(state="done", msg="done", seconds=round(time.time() - t0, 1), rev15n=cube.meta.get("rev15n"),
                                  rev_evidence=cube.meta.get("rev_evidence"), orientation=cube.meta.get("orientation"), sampling=cube.meta.get("nus_check"), hsqc=cube.meta.get("hsqc_check"), saved=False)
            except Exception as e:
                from .parallel import ProcessingCancelled
                self.job3d = dict(state="cancelled" if isinstance(e, ProcessingCancelled) else "error", msg=str(e) if isinstance(e, ProcessingCancelled) else f"{type(e).__name__}: {e}")
        threading.Thread(target=run, daemon=True).start()

    def autoprocess3d(self, opts=None, params=None):
        _sm_guard(self.expdir)
        """0.8.0 autoProcess of the 3D: the phases of all three dimensions by iteration on the full cube without LP / POLY (autoprocess/cube.py), then the final cube
        with LP and POLY, written to the job's one 3D UCSF (header "autoProcess") with its own record (PheasantNMR-3D.autoprocess.json; the manual 3D parameters
        are not touched). When the phases cannot be found the job ends with state "autofail" and the reason; nothing is written but the record."""
        import time
        from .autoprocess import cube as A3, records as AR
        expdir = self.expdir
        if params:
            self.params = merged(params)
        with self.lock:
            if self.job3d.get("state") in ("running", "stopping"):
                raise ValueError("a 3D job is already running (one heavy job at a time)")
            self._cancel3d = cancel = threading.Event()
            from .parallel import default_workers
            w = (opts or {}).get("workers")
            workers = usersettings.save_workers(w) if w not in (None, "") else default_workers()
            self.job3d = dict(state="running", msg="autoProcess: reading the data", frac=None, t=0.0, workers=workers, auto=True)
        if self.plane:
            self.plane_params[self.plane] = self.params
            self._sync_direct(self.plane)
        opts = dict(opts or {})
        self.opts3d = self._opts3d(opts)
        pa = dict(self.plane_params.get("f2f3") or self._plane_defaults("f2f3"))
        pb = dict(self.plane_params.get("f1f3") or {})
        p = merged3d(params_from_planes(pa, pb, rev=opts.get("rev", "auto"), lp=False, poly=False, poly_order=self.opts3d["poly_order"]))
        for dim, wv in (self.opts3d.get("win") or {}).items():
            p[dim]["sp"] = dict(wv)
        p["calibration"] = dict(self.calibration3d["offsets"])
        p["ref"] = dict(on=True, temp=None, water_obs=None, water_ref=None)        # always the temperature-dependent water referencing
        t0 = time.time()

        def run():
            try:
                def prog(m, fr=None):
                    if not cancel.is_set():
                        self.job3d.update(msg="autoProcess: " + str(m), frac=fr, t=round(time.time() - t0, 1))
                r = A3.auto3d(expdir, p, ist=self.opts3d["ist"], progress=prog, cancel=cancel, workers=workers)
                if cancel.is_set():
                    from .parallel import ProcessingCancelled
                    raise ProcessingCancelled("Stopped by user")
                if not r["ok"]:
                    rec = AR.save(expdir, True, r, p)
                    self.job3d = dict(state="autofail", msg="autoProcess gave up: " + r["reason"], auto_result=r, record=rec, seconds=round(time.time() - t0, 1))
                    return
                f3, f2, f1 = r["phases"]["f3"], r["phases"]["f2"], r["phases"]["f1"]
                q = merged3d(p)
                q["f3"].update(p0=f3[0], p1=f3[1], ext=r["ext"])
                q["f2"].update(p0=f2[0], p1=f2[1], rev=bool(r.get("rev", False)))
                q["f1"].update(p0=f1[0], p1=f1[1])
                for dim in ("f1", "f2"):                                         # the final cube: LP and POLY always
                    q[dim]["lp"] = dict(q[dim].get("lp") or {}, on=True)
                    q[dim]["poly"] = True
                self.job3d.update(msg="autoProcess: the final cube with LP and POLY", frac=A3.PROG_SEARCH_END)
                fin = lambda m, fr: prog("the final cube with LP and POLY", A3.PROG_SEARCH_END + (1.0 - A3.PROG_SEARCH_END) * min(max(float(fr or 0.0), 0.0), 1.0))
                cube = A3._cube(expdir, q, self.opts3d["ist"], cancel, workers, progress=fin)
                if self.expdir != expdir:
                    return
                if r.get("choose"):                                              # positive and negative peaks, no rule: the person picks A or B (nothing written yet)
                    from .autoprocess import core as AK
                    a0, a1_, ax_ = cube.axes
                    h0, h1, hxx = a0.ppm_scale(), a1_.ppm_scale(), ax_.ppm_scale()
                    sproj = lambda ax: np.where(cube.data.max(axis=ax) >= -cube.data.min(axis=ax), cube.data.max(axis=ax), cube.data.min(axis=ax)).T
                    m2, m1 = AK.preview_map(sproj(0), hxx, h1), AK.preview_map(sproj(1), hxx, h0)
                    neg = lambda m: dict(m, data=(-np.asarray(m["data"])).round(2).tolist())
                    self._auto_pending3d = dict(cube=cube, q=q, r=r, expdir=expdir, t0=t0, p=p)
                    self.job3d = dict(state="choose", msg="autoProcess: positive and negative peaks and no rule for this experiment - choose A or B", auto=True, auto_result=r,
                                      labels=[str(ax_.label), str(a1_.label), str(a0.label)],
                                      options=[dict(label="A", note="the major peaks positive", maps=[m2, m1]), dict(label="B", note="flipped (A + 180 deg)", maps=[neg(m2), neg(m1)])])
                    return
                with self.lock:
                    self.cube, self.params3d = cube, q
                    for k in ("f2f3", "f1f3"):                                   # the phasing planes show the found phases (the manual 3D record is not written)
                        pp = dict(self.plane_params.get(k) or self._plane_defaults(k))
                        pp.update(p0=f3[0], p1=f3[1], ext=r["ext"], p0_2=(f2 if k == "f2f3" else f1)[0], p1_2=(f2 if k == "f2f3" else f1)[1])
                        self.plane_params[k] = merged(pp)
                self.show3d("proj", 0)
                out = ipap_path(expdir, "3D")
                write_ucsf(out, cube, comment=f"Pheasant NMR {__version__} 3D autoProcess", order=[0, 1, 2])
                _sm_drop13(expdir)
                _sm_15n(expdir, p, self.opts3d["ist"], prog, cancel, workers)    # an SM-NOESY: the 15N side phased on its own peaks (smnoesy.phase_15n)
                self.sm_warning = _sm_refresh(expdir)                          # an SM-NOESY: its 13C and 15N parts beside it (smnoesy.py)
                paths.register(expdir, out, "3d", comp="3D", shape=cube.data.shape, params=dict(threed=q, autoprocess=True))
                rec = AR.save(expdir, True, r, q, output=out)
                self.job3d = dict(state="done", msg="autoProcess done" + (("; \u26a0 " + self.sm_warning) if getattr(self, "sm_warning", None) else ""), seconds=round(time.time() - t0, 1), rev15n=cube.meta.get("rev15n"), saved=True, auto=True,
                                  auto_result=r, output=out, record=rec, sampling=cube.meta.get("nus_check"))
            except Exception as e:
                import traceback
                from .parallel import ProcessingCancelled
                self.job3d = dict(state="cancelled" if isinstance(e, ProcessingCancelled) else "error", msg=str(e) if isinstance(e, ProcessingCancelled) else f"{type(e).__name__}: {e}",
                                  trace=traceback.format_exc()[-1500:])
        threading.Thread(target=run, daemon=True).start()

    def choose3d(self, choice: str, remember: bool = True):
        """the A / B choice of a 3D autoProcess that waits (job state "choose"): B = the cube negated (1H p0 + 180); the cube is written with its record"""
        from .autoprocess import records as AR
        pend = getattr(self, "_auto_pending3d", None)
        if not pend or self.job3d.get("state") != "choose":
            raise ValueError("no 3D autoProcess result is waiting for a choice")
        cube, q, r, expdir = pend["cube"], pend["q"], pend["r"], pend["expdir"]
        if choice == "B":
            cube.data = -cube.data
            q["f3"]["p0"] = ((float(q["f3"]["p0"]) + 360.0) % 360.0) - 180.0
            r["phases"]["f3"] = [round(q["f3"]["p0"], 1), r["phases"]["f3"][1]]
        if remember:
            usersettings.save_sign_choice(str(read_jcamp(os.path.join(expdir, "acqus")).get("PULPROG", "")).strip("<>"), choice)
        f3, f2, f1 = r["phases"]["f3"], r["phases"]["f2"], r["phases"]["f1"]
        with self.lock:
            self.cube, self.params3d = cube, q
            for k in ("f2f3", "f1f3"):
                pp = dict(self.plane_params.get(k) or self._plane_defaults(k))
                pp.update(p0=f3[0], p1=f3[1], ext=r["ext"], p0_2=(f2 if k == "f2f3" else f1)[0], p1_2=(f2 if k == "f2f3" else f1)[1])
                self.plane_params[k] = merged(pp)
        self.show3d("proj", 0)
        out = ipap_path(expdir, "3D")
        write_ucsf(out, cube, comment=f"Pheasant NMR {__version__} 3D autoProcess", order=[0, 1, 2])
        _sm_drop13(expdir)
        _sm_15n(expdir, pend.get("p") or q, self.opts3d["ist"], None, None, None)      # an SM-NOESY: the 15N side phased on its own peaks (smnoesy.phase_15n)
        self.sm_warning = _sm_refresh(expdir)                          # an SM-NOESY: its 13C and 15N parts beside it (smnoesy.py)
        paths.register(expdir, out, "3d", comp="3D", shape=cube.data.shape, params=dict(threed=q, autoprocess=True))
        r.update(choose=False, chosen=choice)
        rec = AR.save(expdir, True, r, q, output=out)
        import time
        self.job3d = dict(state="done", msg="autoProcess done" + (("; \u26a0 " + self.sm_warning) if getattr(self, "sm_warning", None) else ""), seconds=round(time.time() - pend["t0"], 1), saved=True, auto=True, auto_result=r, output=out, record=rec)
        self._auto_pending3d = None
        return self.status3d()

    def show3d(self, mode="proj", axis=0, idx=0):
        """Put a projection (largest value along ``axis``) or one plane of the cube (axes: 0 = 13C, 1 = 15N, 2 = 1H) into the 2D view."""
        from .core import Spectrum
        c = self.cube
        if c is None:
            raise ValueError("process the 3D first")
        axis = int(axis)
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1 or 2")
        n, ax = c.data.shape[axis], c.axes
        keep = [i for i in range(3) if i != axis]
        if mode == "proj":
            mx, mn = c.data.max(axis=axis), c.data.min(axis=axis)
            d, idx, what = np.where(mx >= -mn, mx, mn), -1, f"projection along {ax[axis].label}"
        else:
            idx = int(min(max(int(idx), 0), n - 1))
            d, what = np.take(c.data, idx, axis=axis), f"{ax[axis].label} plane {idx + 1}/{n} ({ax[axis].hi_ppm - idx * ax[axis].dppm:.2f} ppm)"
        spec = Spectrum(np.ascontiguousarray(d), [ax[i].copy() for i in keep])
        name, self.name = self.name, f"{self.name}  3D {what}"
        try:
            meta = self.set_view(spec, file_order=True)
        finally:
            self.name = name
        if mode != "proj":                    # planes are browsed one after the other: one scale for the whole cube, so signals can be compared
            st = self.cube_stats()
            meta["noise"], meta["max"] = st["noise"], st["max"]
            meta["plane3d"] = axis            # the page keeps contour level, spacing and zoom while the planes of one kind are browsed
        self.view3d = dict(mode=mode, axis=axis, idx=idx, n=int(n), what=what)
        return self.view3d

    def proj3d(self, axis):
        """The projection along ``axis`` (largest value) as (meta, float32 bytes) for the browser, without changing what the 2D view shows."""
        from .core import Spectrum
        c = self.cube
        if c is None:
            raise ValueError("process the 3D first")
        axis = int(axis)
        keep = [i for i in range(3) if i != axis]
        mx, mn = c.data.max(axis=axis), c.data.min(axis=axis)
        d = np.where(mx >= -mn, mx, mn)
        return pack_view(Spectrum(np.ascontiguousarray(d), [c.axes[i].copy() for i in keep]), self.name, file_order=True)

    def volume3d(self, regions=(None, None, None), max_voxels=2_000_000):
        """The reduced copy of the processed cube for the isosurface view (see ``cube3d``): (float32 array, meta dict); kept until the region, the size or the cube changes."""
        from .cube3d import reduced_volume
        c = self.cube
        if c is None:
            raise ValueError("process the 3D first")
        key = (tuple(tuple(r) if r else None for r in regions), int(max_voxels), id(c))
        if getattr(self, "_vol_key", None) != key:
            arr, meta = reduced_volume(c, regions, max_voxels)
            st = self.cube_stats()
            meta.update(noise=st["noise"], full_max=st["max"], name=self.name, id=getattr(self, "_vol_id", 0) + 1)
            self._vol_id = meta["id"]
            self._vol_key, self._vol = key, (arr, meta)
        return self._vol

    def save3d(self, sm_part=None):
        _sm_guard(self.expdir)
        if self.cube is None:
            raise ValueError("process the 3D first")
        if sm_part in ("13C", "15N"):                                  # an SM-NOESY phased by hand for one side
            from . import smnoesy
            if not smnoesy.is_sm(self.expdir):
                raise ValueError("not an SM-NOESY")
            path = ipap_path(self.expdir, "3D13C" if sm_part == "13C" else "3D15N")  # each side its own file (an extract of that side is fine), the job's cube untouched
            write_ucsf(path, self.cube, comment=f"Pheasant NMR {__version__} 3D, SM-NOESY {sm_part} side phased by hand", order=[0, 1, 2])
            self.sm_warning = _sm_refresh_parts(self.expdir, (sm_part,))
            self.job3d = dict(self.job3d, saved=True)
            return path
        path = ipap_path(self.expdir, "3D")
        write_ucsf(path, self.cube, comment=f"Pheasant NMR {__version__} 3D", order=[0, 1, 2])
        try:                                                           # processed by hand: the 15N-side cube of an earlier autoProcess no longer matches (smnoesy.drop_15n);
            from . import smnoesy                                      # the cube of an autoProcess saved again keeps it
            smnoesy.drop_side(self.expdir, "13C")
            if not (getattr(self, "job3d", None) or {}).get("auto"):
                smnoesy.drop_side(self.expdir, "15N")
        except Exception:
            pass
        self.sm_warning = _sm_refresh(self.expdir)                     # an SM-NOESY: its 13C and 15N parts beside it (smnoesy.py)
        paths.register(self.expdir, path, "3d", comp="3D", shape=self.cube.data.shape, params=dict(threed=self.params3d))
        self.job3d = dict(self.job3d, saved=True)
        self.save_params3d()                                   # the parameters that made this cube are kept next to it
        return path

    def write_view(self, kind, out=None, display=None, tag=""):
        """Write the processed 2D result of this session: ``kind`` "ucsf" (every component of an IPAP / NOE / plane set, else the spectrum) or
        "params". ``out`` is a file name (default: the job's ``Pheasant NMR`` folder); returns what was written."""
        if self.view_spec is None and not self.ipap_set:
            raise ValueError("process the spectrum first (Phase tab: Process & view 2D)")
        if kind == "ucsf" and self.ipap_set:
            files = []
            for comp, spec in self.ipap_set.items():
                fn = ipap_path(self.expdir, comp)
                if out and not re.search(r"-PheasantNMR\.ucsf$", out):
                    fn = os.path.splitext(out)[0] + f"-{comp}.ucsf"
                write_ucsf(fn, spec, comment=f"Pheasant NMR {__version__} {comp}" + (f" {tag}" if tag else ""))
                files.append(fn)
                if os.path.dirname(os.path.abspath(fn)) == os.path.abspath(paths.out_dir(self.expdir)):
                    register(self.expdir, fn, "plane" if re.fullmatch(r"p\d\d", comp) else comp.lower(), comp=comp,
                             x=_plane_x(self, comp), x_unit="ms" if _plane_x(self, comp) is not None else None, shape=spec.data.shape, params=self.view_params)
            return " and ".join(os.path.basename(f) for f in files)
        if kind == "ucsf":
            out = out or ucsf_path(self.expdir)
            write_ucsf(out, self.view_spec, comment=f"Pheasant NMR {__version__}" + (f" {tag}" if tag else ""))
            if os.path.dirname(os.path.abspath(out)) == os.path.abspath(paths.out_dir(self.expdir)):
                register(self.expdir, out, "2d", shape=self.view_spec.data.shape, params=self.view_params)
            return out
        out = out or params_path(self.expdir)
        pv = dict(self.view_params)
        if display:
            pv["display"] = merged({"display": display})["display"]
        write_params_txt(out, pv, source=self.expdir)
        return out

    def autosave2d(self):
        """After a 2D (or IPAP / NOE / plane set) is processed: write the spectrum and the parameters to the job's ``Pheasant NMR`` folder, as *Save* did.
        Not for 3D (the cube is saved on request). Returns dict(files=..., params=...), dict(error=...) or None."""
        if self.mode != "phase" or self.is3d or not self.expdir:
            return None
        try:
            return dict(files=self.write_view("ucsf"), params=self.write_view("params"))
        except Exception as e:
            return dict(error=f"{type(e).__name__}: {e}")

    def comps(self):
        if getattr(self, "series_kind", None) == "planes":
            sl = series_layout(self.expdir) if self.nplanes > 1 else {}
            vals, unit = sl.get("values") or [], (" ms" if sl.get("unit") == "ms" else "")
            if len(vals) != self.nplanes:
                vals = []
            return [(f"p{k + 1:02d}", f"plane {k + 1}" + (f"  ({vals[k]:g}{unit})" if k < len(vals) else "")) for k in range(self.nplanes)]
        return NOE_COMPS if getattr(self, "series_kind", None) == "noe" else IPAP_COMPS

    def set_series(self, n, layout):
        """Read the experiment as a stack of ``n`` planes (``layout`` 1 = one after the other, 2 = interleaved) and work on plane 1."""
        n, layout = max(1, int(n)), int(layout)
        spec = read_bruker(self.expdir, nplanes=n, plane=0, layout=layout)
        with self.lock:
            self.spec = spec
            self._f2, self._f1 = {}, {}
            for a in ("_ab_key", "_f1d_key", "_solv_key"):
                if hasattr(self, a):
                    delattr(self, a)
            self.view = self.view_spec = self.view_params = None
            self.nplanes, self.series_layout_ = n, layout
            self.series_kind = "planes" if n > 1 else ("noe" if spec.meta.get("hetnoe") else ("ipap" if spec.meta.get("ipap") else None))
            self.ipap = bool(n > 1 or spec.meta.get("ipap") or spec.meta.get("hetnoe"))
            self.ipap_set, self.view_comp = None, None
        return dict(n=n, layout=layout, rows=int(spec.data.shape[0]))

    def select_comp(self, comp):
        """Show another IPAP component: the one processed in this session, else its saved .ucsf."""
        from .ucsf import read_ucsf
        if self.ipap_set and comp in self.ipap_set:
            meta = self.set_view(self.ipap_set[comp], params=self.view_params)
        elif find_ipap(self.expdir, comp):
            meta = self.set_view(read_ucsf(find_ipap(self.expdir, comp)), file_order=True)
        else:
            raise ValueError(f"component {comp} is not available yet: process the experiment first")
        self.view_comp = comp
        return dict(component=comp, **{k: meta[k] for k in ("name",)})

    def open_ucsf(self, path):
        """Show a processed .ucsf in the 2D view (no processing session needed)."""
        from .ucsf import read_ucsf
        name = self.name
        self.name = os.path.splitext(os.path.basename(path))[0]
        try:
            return self.set_view(read_ucsf(path), file_order=True)
        finally:
            self.name = name

    def set_view(self, spec, file_order=False, params=None):
        """Store a processed real 2D spectrum for the browser viewer, as rows =
        indirect (w1), columns = direct (w2), high ppm first on both."""
        meta, raw = pack_view(spec, self.name, file_order)
        d = raw
        with self.lock:
            self.view = dict(meta=meta, raw=d)
            self.view_spec, self.view_params = (None if file_order else spec), params
        if not file_order:
            self.auto_ucsf = False
        return meta

    def f2(self, p):
        key = json.dumps([p["sp"], p["flip"], p["zf"], p["ref"], p["sol"], p["calibration"], p["ist"]], sort_keys=True)
        with self.lock:
            hit = self._f2.get(key)
        if hit is not None:
            return hit
        with self.calc_lock:                    # the IST of a NUS 2D takes tens of seconds: the other requests (info, peaks, ...) must not wait for it
            with self.lock:
                hit = self._f2.get(key)
            if hit is None:
                nus = bool(self.spec.meta.get("nus2d"))
                if nus:
                    import time
                    self.busy = dict(what="Reconstructing the non-uniformly sampled data (IST, %d iterations)" % int((p.get("ist") or {}).get("itr", 500) or 500),
                                     t0=time.time())
                try:
                    hit = direct_ft(self.spec, p)
                finally:
                    self.busy = None
                with self.lock:
                    self._f2 = {key: hit}
            return hit

    def f1(self, p):
        key = json.dumps([p["sp"], p["p0"], p["p1"], p["ext"], p["flip"], p["poly"], p["lp"], p["zf"], p["ref"], p["sol"], p["calibration"], p["ist"]], sort_keys=True)
        f2 = self.f2(p)
        with self.lock:
            if key not in self._f1:
                self._f1 = {key: indirect_ft(f2, p)}
            return self._f1[key]

    def ab(self, p):
        key = json.dumps([p["sp"], p["flip"], p["zf"], p["ref"], p["sol"], p["calibration"], p["ist"]], sort_keys=True)
        f2 = self.f2(p)
        with self.lock:
            if getattr(self, "_ab_key", None) != key:
                from .pipeline import indirect_ft_parts
                self._ab, self._ab_key = indirect_ft_parts(f2, p), key
            return self._ab

    def pslice(self, x_ppm, y_ppm, p):
        """Unphased complex slices through the picked point (1H ppm, 15N ppm): along 1H at that 15N
        row and along 15N at that 1H column, as the F2-real (A) and F2-imaginary (B) parts."""
        A, B = self.ab(p)
        ppm2, ppm1 = A.axes[0].ppm_scale(), A.axes[1].ppm_scale()
        j, i = int(np.argmin(abs(ppm2 - x_ppm))), int(np.argmin(abs(ppm1 - y_ppm)))

        def pack(a, b):
            sc = float(max(abs(a).max(), abs(b).max())) or 1.0
            r = lambda v: [round(float(t), 5) for t in v / sc]
            return dict(ar=r(a.real), ai=r(a.imag), br=r(b.real), bi=r(b.imag), scale=sc)
        return dict(j=j, i=i, n2=len(ppm2), n1=len(ppm1), ppm2=[round(float(v), 4) for v in ppm2],
                    ppm1=[round(float(v), 4) for v in ppm1], f2=float(ppm2[j]), f1=float(ppm1[i]),
                    label2=A.axes[0].label, label1=A.axes[1].label,
                    row=pack(A.data[:, i], B.data[:, i]), col=pack(A.data[j, :], B.data[j, :]))

    def amide_rows(self, p):
        """Indirect-FT data (rows = 1H points); the amide region 12-5.5 ppm unless an extract region is set."""
        d = self.f1(p).data
        if not p["ext"]:
            ax = self.f2(p).x
            d = d[max(0, ax.ppm_to_pt(12.0)):min(d.shape[0] - 1, ax.ppm_to_pt(5.5)) + 1]
        return d

    def f1d(self, p):
        key = json.dumps([p["oned"], p["zf"]["direct"], p["ref"], p["sol"]], sort_keys=True)
        with self.lock:
            if getattr(self, "_f1d_key", None) != key:
                from .pipeline import direct_ft_1d
                self._f1d, self._f1d_key = direct_ft_1d(self.spec, p), key
            return self._f1d

    def slice1d(self, p, baseline=False):
        """The unphased complex 1D spectrum (the displayed region only, like the 2D slices); with ``baseline`` also the POLY
        baseline of the spectrum phased with p0 / p1, in the same units."""
        s = self.f1d(p)
        ax, n = s.x, len(s.data)
        lo, hi = 0, n - 1
        if p["ext"]:
            lo, hi = max(0, ax.ppm_to_pt(p["ext"][0])), min(n - 1, ax.ppm_to_pt(p["ext"][1]))
        row, ppm = s.data[lo:hi + 1], ax.ppm_scale()[lo:hi + 1]
        scale = float(np.abs(row).max()) or 1.0
        out = dict(idx=0, count=1, scale=scale, label=ax.label, sf=float(ax.obs_mhz or 0), off=lo, full=n,
                   ppm=[round(float(v), 5) for v in ppm],
                   re=[round(float(v), 5) for v in (row.real / scale)], im=[round(float(v), 5) for v in (row.imag / scale)])
        if baseline:
            ph = f.ps(s, p["p0"], p["p1"], di=True)
            corr = f.poly(ph, p["poly"]["order"])
            out["base"] = [round(float(v), 5) for v in ((ph.data - corr.data)[lo:hi + 1] / scale)]
        return out

    def slice(self, dim, idx, p):
        if self.spec.data.ndim == 1:
            return self.slice1d(p)
        """One complex slice (unphased). For the direct dimension only the
        extract region is sent; ``off``/``full`` let the page keep phase
        indexing relative to the full transformed spectrum."""
        if dim == 2:
            s = self.f2(p)
            cos = s.data[:, 0, :]
            ax = s.x
            lo, hi = 0, cos.shape[1] - 1
            if p["ext"]:
                lo = max(0, ax.ppm_to_pt(p["ext"][0]))
                hi = min(hi, ax.ppm_to_pt(p["ext"][1]))
            cos = cos[:, lo:hi + 1]
            idx = 0     # projection onto 1H = first increment (t1 = 0): the sum over F1 of the final spectrum
            row, count = cos[0], 1
            ppm = ax.ppm_scale()[lo:hi + 1]
            off, full = lo, ax.n
        else:
            s = self.f1(p)
            ax = s.x
            idx, count = 0, 1
            row = self.amide_rows(p).sum(axis=0)    # projection onto 15N: sum over the 1H points
            ppm = ax.ppm_scale()
            off, full = 0, ax.n
        scale = float(np.abs(row).max()) or 1.0
        return dict(idx=idx, count=count, scale=scale, label=ax.label, sf=float(ax.obs_mhz or 0), off=off, full=full,
                    ppm=[round(float(v), 5) for v in ppm],
                    re=[round(float(v), 5) for v in (row.real / scale)],
                    im=[round(float(v), 5) for v in (row.imag / scale)])


def find_saved_params(expdir):
    """Parameter files saved for this experiment, newest first (``PheasantNMR/PheasantNMR.params``, an older loose ``PheasantNMR.params``, any ``*.params.txt``)."""
    return find_params_files(expdir)


def default_dir(state):
    proj = getattr(state, "project", "") or ""
    if proj and os.path.isdir(proj):         # a project is open: every chooser begins in the project folder
        return proj
    if not state.expdir:                     # a first start without a folder: begin in the home directory of the person
        return os.path.expanduser("~")
    p = state.expdir
    return os.path.dirname(p) if os.path.isdir(p) else os.path.dirname(p) or os.getcwd()


STRUCTURE_EXT = (".pdb", ".ent", ".cif", ".mmcif")


def _exts(q):
    """the extensions asked for in a query (``exts=.fasta,.txt``): a tuple of lower-case ``.xxx``; anything else is dropped"""
    raw = (q.get("exts", [""])[0] or "").lower().split(",")
    return tuple(x for x in raw if re.fullmatch(r"\.[a-z0-9]{1,8}", x))
STRUCTURE_MAX = 50 * 1024 * 1024


def list_dir(path, state, probe=False, archives=False, structures=False, exts=None):
    """Directory listing for the Open dialog and the folder chooser: folders, .ucsf files, and folders that are Bruker experiments (contain acqus);
    ``probe``: for every folder, how many Bruker experiments it holds (a data folder), at most the first 400 entries looked at."""
    if not state.allow_browse:
        raise PermissionError("file browsing is disabled when serving on a non-local address")
    path = os.path.realpath(os.path.expanduser(path))
    if os.path.isfile(path):
        path = os.path.dirname(path)
    entries = []
    for name in sorted(os.listdir(path), key=str.lower):
        if name.startswith("."):
            continue
        full = os.path.join(path, name)
        if os.path.isdir(full):
            kind = "bruker" if os.path.exists(os.path.join(full, "acqus")) else "dir"
        elif name.lower().endswith(".ucsf"):
            kind = "ucsf"
        elif archives and name.lower().endswith(".tar"):          # a project archive (projmove), for the Import chooser only
            kind = "archive"
        elif structures and name.lower().endswith(STRUCTURE_EXT):   # the template chooser of Project settings
            kind = "structure"
        elif exts and name.lower().endswith(exts):                  # the file chooser of the file boxes (sequence, peak list, structure, NEF)
            kind = "file"
        else:
            continue
        e = dict(name=name, kind=kind)
        if kind in ("archive", "structure", "file"):
            try:
                e["bytes"] = os.path.getsize(full)
            except OSError:
                pass
        if probe and kind == "dir":
            try:
                sub = os.listdir(full)[:400]
                e["experiments"] = sum(1 for x in sub if not x.startswith(".") and os.path.exists(os.path.join(full, x, "acqus")))
            except OSError:
                e["experiments"] = 0
        entries.append(e)
    places = [dict(name="Home", path=os.path.expanduser("~")), dict(name="/ (whole disk)", path="/")]
    if getattr(state, "project", "") and os.path.isdir(state.project):
        places.insert(0, dict(name="This project", path=state.project))
    for top in ("/data", "/ssd", "/mnt", "/media", "/Volumes"):              # the big data disks, when there are
        if os.path.isdir(top):
            places.append(dict(name=top, path=top))
    try:
        from . import projects
        for d in sorted({os.path.dirname(p["path"]) for p in projects.listing() if p.get("exists")}):
            places.append(dict(name=os.path.basename(d) or d, path=d))
    except Exception:
        pass
    return dict(path=path, parent=os.path.dirname(path), entries=entries, places=places)


def saved_summary(state):
    if state.mode != "phase" or state.params_file:
        return None
    files = find_saved_params(state.expdir)
    if not files:
        return None
    from .params import read_params
    import datetime
    p = merged(read_params(files[0]))
    when = datetime.datetime.fromtimestamp(os.path.getmtime(files[0])).strftime("%Y-%m-%d %H:%M")
    return dict(path=files[0], when=when, count=len(files), p0=p["p0"], p1=p["p1"], p0_2=p["p0_2"],
                p1_2=p["p1_2"], flip=bool(p["flip"]), poly=p["poly"])


def _params_from_query(q):
    p = merged(None)
    for k in ("p0", "p1", "p0_2", "p1_2"):
        if k in q:
            p[k] = float(q[k][0])
    if "flip" in q:
        p["flip"] = q["flip"][0] == "1"
    if "istitr" in q:
        p["ist"].update(itr=int(float(q["istitr"][0])), gamma=float(q.get("istgam", ["0.99"])[0]))
    if "cal" in q:
        p["calibration"] = calibration.normalize(json.loads(q["cal"][0]))
    if "polyd" in q:
        p["poly"]["direct"] = q["polyd"][0] == "1"
    for key, name in (("spd", "sp"), ("oned", "oned")):          # window functions: a JSON dict of the parameters
        if key in q:
            p[name].update(json.loads(q[key][0]))
    if "spi" in q:
        p["sp_ind"] = json.loads(q["spi"][0]) or None
    if "win" in q:
        p["oned"].update(win=int(q["win"][0]), lb=float(q.get("lb", ["0.3"])[0]))
    if "solon" in q:
        p["sol"].update(on=q["solon"][0] == "1", fl=int(q.get("solfl", ["16"])[0]), shape=int(q.get("solsh", ["2"])[0]))
    if "refon" in q:
        num = lambda k: float(q[k][0]) if q.get(k, [""])[0] not in ("", "null") else None
        p["ref"].update(on=q["refon"][0] == "1", temp=num("reft"), water_obs=num("refw"), water_ref=num("refwr"))
    if "zfd" in q:
        p["zf"].update(direct=float(q["zfd"][0]), indirect=float(q.get("zfi", ["2"])[0]))
    if "lpon" in q:
        p["lp"].update(on=q["lpon"][0] == "1", order=int(q.get("lpord", ["8"])[0]),
                       pred=int(q.get("lppred", ["0"])[0]), fb=q.get("lpfb", ["1"])[0] == "1")
    if "ext" in q:
        e = q["ext"][0]
        p["ext"] = None if e == "none" else [float(x) for x in e.split(":")]
    return p


def saved_display(state):
    """Display settings stored with this experiment's newest saved parameters (None if none)."""
    if state.mode != "phase":
        return None
    files = find_saved_params(state.expdir)
    if not files:
        return None
    from .params import read_params
    return merged(read_params(files[0]))["display"]


def params_from_source(state, body):
    """The parameters named by ``source``: "current" (``params`` of the request) or an experiment's saved parameters."""
    from .params import read_params
    src = body.get("source")
    if src == "current":
        return merged(body.get("params"))
    d = os.path.join(state.project, os.path.basename(str(src)))
    files = find_saved_params(d) if is_bruker(d) else []
    if not files:
        raise ValueError(f"experiment {src}: no saved parameters")
    return merged(read_params(files[0]))


def copy_params(state, body):
    """Copy processing parameters to other experiments of the project as PheasantNMR.params.
    ``source``: an experiment name (its saved parameters) or "current" (``params`` in the
    request, the settings in the Phase tab). Targets that already have saved parameters are
    skipped unless ``overwrite``."""
    from .params import read_params
    src = body.get("source")
    if src == "current":
        p = merged(body.get("params"))
    else:
        d = os.path.join(state.project, os.path.basename(str(src)))
        files = find_saved_params(d) if is_bruker(d) else []
        if not files:
            raise ValueError(f"experiment {src}: no saved parameters")
        p = merged(read_params(files[0]))
    done, skipped = [], []
    for name in body.get("targets", []):
        d = os.path.join(state.project, os.path.basename(str(name)))
        if not is_bruker(d) or name == src:
            continue
        out = params_path(d)
        if find_saved_params(d) and not body.get("overwrite"):
            skipped.append(name)
            continue
        write_params_txt(out, p, source=d)
        done.append(name)
    return dict(copied=done, skipped=skipped)


def make_handler(state: State, page: bytes):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json", csp=None):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")                         # no other page may show this one in a frame (clicks on buttons that are not seen)
            self.send_header("Content-Security-Policy", csp or "frame-ancestors 'none'; base-uri 'self'; form-action 'self'; script-src-attr 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _guard(self, post):
            """Only this page may talk to the server. Every request: the Host must be this computer when the server listens on this computer only (a web page that reaches the
            server through a rebinding of its own domain name arrives with that name). A POST from a browser (it carries Origin or Sec-Fetch-Site): same origin only and
            JSON, except the picture upload, which sends the picture itself. Requests without these headers (curl, scripts, the tests) pass."""
            h = self.headers
            tok = getattr(state, "token", None)
            if tok:                                                   # a key is needed (--require-token, or a server that listens beyond this computer)
                from http.cookies import SimpleCookie
                ck = SimpleCookie(h.get("Cookie") or "")
                have = [x for x in ((ck["pheasant_token"].value if "pheasant_token" in ck else ""), h.get("X-Pheasant-Token") or "") if x]
                if not any(hmac.compare_digest(x, tok) for x in have):
                    u_ = urlparse(self.path)
                    given = parse_qs(u_.query).get("token", [""])[0]
                    if not post and u_.path == "/" and given and hmac.compare_digest(given, tok):
                        self.send_response(302)                       # the key in the address becomes a cookie of this page only, and leaves the address
                        self.send_header("Set-Cookie", "pheasant_token=%s; Path=/; HttpOnly; SameSite=Strict" % tok)
                        self.send_header("Location", "/")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return False
                    self._send(401, dict(error="a key is needed: open the address that Pheasant NMR printed when it started (it ends with ?token=...)"))
                    return False
            if state.allow_browse:
                host = (h.get("Host") or "").strip().lower()
                name = host[1:host.index("]")] if host.startswith("[") and "]" in host else host.rsplit(":", 1)[0] if host.count(":") == 1 else host
                if host and name not in ("127.0.0.1", "localhost", "::1"):
                    self._send(403, dict(error="Pheasant NMR answers requests addressed to this computer only (127.0.0.1 or localhost)"))
                    return False
            if post:
                org, site = h.get("Origin"), h.get("Sec-Fetch-Site")
                if (org and urlparse(org).netloc != h.get("Host")) or (site and site != "same-origin") or (org == "null"):
                    self._send(403, dict(error="accepted from this page only"))
                    return False
                if (org or site) and "application/json" not in (h.get("Content-Type") or "") and urlparse(self.path).path != "/api/export/save":
                    self._send(403, dict(error="accepted from this page only"))
                    return False
            return True

        def do_GET(self):
            if not self._guard(False):
                return
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/":
                    # only the page's own scripts run: each carries a number made for this answer; markup that comes in through a title, name or label of a data
                    # file (an event handler, a javascript: address, a script in a frame) cannot know it. strict-dynamic: the Mol* viewer the page loads itself
                    nonce = secrets.token_urlsafe(18)
                    body = page.replace(b"<script>", b'<script nonce="%s">' % nonce.encode()).replace(b"<script id=", b'<script nonce="%s" id=' % nonce.encode())
                    return self._send(200, body, "text/html; charset=utf-8",
                                      csp="script-src 'nonce-%s' 'strict-dynamic' 'unsafe-eval' 'wasm-unsafe-eval'; worker-src 'self' blob:; object-src 'none'; "
                                          "frame-ancestors 'none'; base-uri 'self'; form-action 'self'" % nonce)
                if u.path == "/api/license":                        # voluntary registration (licensing.py, registration.py): state only, nothing is gated
                    from . import licensing as _lic, registration as _reg
                    return self._send(200, dict(_lic.status(), form=dict(positions=_reg.POSITIONS, group_sizes=_reg.GROUP_SIZES, uses=_reg.USES)))
                if u.path == "/api/busy":
                    import time
                    b = state.busy
                    return self._send(200, dict(busy=bool(b), what=b["what"] if b else "", seconds=round(time.time() - b["t0"], 1) if b else 0))
                if u.path == "/api/4d/list":                        # the 4D experiments of the project (tab "4D spectra"): read-only
                    from .nus4d import service as _s4
                    return self._send(200, dict(project=state.project, experiments=_s4.list_experiments(state.project)))
                if u.path == "/api/4d/info":
                    from .nus4d import service as _s4
                    d = os.path.join(state.project, os.path.basename((q.get("job") or [""])[0]))
                    i = _s4.info(d)
                    ext = [int(x) for x in (q.get("ext") or ["1,1,1"])[0].split(",")]
                    try:                                                # the experiment information (expinfo.py, as the Info tab): title, run, temperature, scans, mixing time
                        from . import expinfo as _ei
                        _x = _ei.collect(d)
                        exp = dict(experiment=_x.get("experiment"), mixing=(_x.get("delays") or {}).get("mixing"), nus=_x.get("nus"))
                    except Exception as e:
                        exp = dict(error=str(e))
                    return self._send(200, dict(info=i, exp=exp, estimate=_s4.estimate(i, zf=float((q.get("zf") or ["2"])[0]), batch=int((q.get("batch") or ["64"])[0]), ext=ext)))
                if u.path == "/api/4d/plane":                       # any 2D plane of a reconstructed 4D at full resolution (the plane viewer)
                    from .nus4d import service as _s4
                    try:
                        d = os.path.join(state.project or "", os.path.basename((q.get("job") or [""])[0]))
                        ps = (q.get("pos") or ["max"])[0]
                        pos = _s4.max_pos(d) if ps == "max" else [float(x) for x in ps.split(",")]
                        return self._send(200, _s4.plane(d, int((q.get("x") or ["1"])[0]), int((q.get("y") or ["0"])[0]), pos, int((q.get("half") or ["0"])[0])))
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path in ("/api/4d/pick", "/api/4d/pick/export", "/api/4d/pick/suggest"):  # peak picking of a reconstructed 4D (nus4d/service.pick), the export of the last picking, a threshold from the data
                    from .nus4d import service as _s4
                    try:
                        d = os.path.join(state.project or "", os.path.basename((q.get("job") or [""])[0]))
                        if u.path.endswith("suggest"):
                            return self._send(200, _s4.suggest_snr(d, state.project))
                        if u.path.endswith("export"):
                            fmt = (q.get("fmt") or ["poky"])[0]
                            text, w = _s4.export_picks(d, fmt)
                            return self._send(200, dict(text=text, warnings=w, filename="%s-4Dpeaks.%s" % (os.path.basename(d), {"poky": "list", "csv": "csv", "nef": "nef"}.get(fmt, "txt"))))
                        snr_q = (q.get("snr") or [""])[0]
                        return self._send(200, _s4.pick(d, snr=float(snr_q) if snr_q not in ("", "auto", "0") else None, max_peaks=int((q.get("max") or ["20000"])[0]),
                                                        diagonal=(q.get("diag") or ["1"])[0] not in ("0", "false")))
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path in ("/api/4d/cross3d", "/api/4d/strip3d"):  # 4D against a 3D NOESY of any folder (nus4d/analysis.py): cross-check of the picks, strip vs plane
                    from .nus4d import analysis as _a4
                    try:
                        d = os.path.join(state.project or "", os.path.basename((q.get("job") or [""])[0]))
                        p3 = (q.get("path3d") or [""])[0]
                        if p3 and not os.path.isabs(p3):
                            p3 = os.path.join(state.project or "", p3)
                        if u.path.endswith("cross3d"):
                            return self._send(200, _a4.cross_check(d, p3, float((q.get("snr") or ["5"])[0])))
                        return self._send(200, _a4.strip_plane(d, p3, float((q.get("x") or ["0"])[0]), float((q.get("h") or ["0"])[0])))
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path == "/api/4d/roots":                       # the detected groups a strip can be opened for (HSQC table or the diagonal of an NN / CC 4D), labelled by SpinWeave
                    from .nus4d import service as _s4
                    try:
                        return self._send(200, _s4.roots(state.project or "", os.path.basename((q.get("job") or [""])[0])))
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path in ("/api/4d/process/status", "/api/4d/view"):  # the reconstruction of a 4D (nus4d/process.py): its state, and projections of the result
                    from .nus4d import service as _s4
                    try:
                        d = os.path.join(state.project or "", os.path.basename((q.get("job") or [""])[0]))
                        if u.path == "/api/4d/process/status":
                            return self._send(200, _s4.process_status(d))
                        if q.get("f3") and q.get("f4"):                     # /api/4d/view?job=&f3=&f4=: the NOE plane and strip of one amide
                            return self._send(200, _s4.point_view(d, float(q["f3"][0]), float(q["f4"][0])))
                        return self._send(200, _s4.view(d, int((q.get("pair") or ["0"])[0])))
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path == "/api/4d/schedule":                    # a preview of a Poisson-gap-like schedule (no files are read or written)
                    from .nus4d import service as _s4
                    return self._send(200, _s4.schedule_preview([int(x) for x in (q.get("grid") or ["14,30,14"])[0].split(",")], float((q.get("fraction") or ["0.15"])[0]), int((q.get("seed") or ["1"])[0])))
                if u.path == "/api/gpu/status":                     # the cards and the queue of GPU jobs (gpu_queue.py)
                    from . import gpu_queue as _gq
                    return self._send(200, _gq.status())
                if u.path == "/api/info" and state.mode == "home":
                    return self._send(200, dict(version=__version__, codename=__codename__, name="", expdir="", mode="home", project="", params=state.params, dims=[], ndim=0, current="",
                                                solvent="", has_view=False, kind3d=False, info3d=None, nus3d=None, exp=None, acq=None, dosy=None, layout={}))
                if u.path == "/api/info":
                    if state.mode == "phase" and state.view is None:
                        state.autoload_ucsf()      # a file saved since start-up is picked up on reload
                    ax = state.spec.axes if state.spec is not None else []
                    return self._send(200, dict(
                        version=__version__, codename=__codename__, name=state.name, expdir=state.expdir, mode=state.mode,
                        has_view=state.view is not None,
                        params=state.params,
                        dims=[dict(label=a.label, td=a.td, sw_hz=a.sw_hz, obs=a.obs_mhz) for a in ax],
                        default_output=ucsf_path(state.expdir) if state.mode == "phase" else os.path.join(os.getcwd(), state.name + ".ucsf"),
                        auto_ucsf=getattr(state, "auto_ucsf", False), ipap=getattr(state, "ipap", False), series=getattr(state, "series_kind", None), solvent=state.solvent_summary(),
                        layout={k: v for k, v in (series_layout(state.expdir) if state.mode == "phase" and state.spec is not None else {}).items()},
                        nplanes=state.nplanes, series_layout=getattr(state, "series_layout_", 1), series_auto=getattr(state, "series_auto", None),
                        ndim=(state.spec.data.ndim if state.spec is not None else 0),
                        acq=acq_summary(state.expdir) if state.mode == "phase" else None,
                        exp=exptype.classify(state.expdir) if state.mode == "phase" else None,
                        dosy=(dosy.info(state.expdir) if state.mode == "phase" and not state.is3d and dosy.is_dosy(state.expdir) else None),
                        nus2d=(dict(sampled=state.spec.meta["nus2d"]["sampled"], grid=state.spec.meta["nus2d"]["grid"], amount=state.spec.meta["nus2d"]["sampled"] / state.spec.meta["nus2d"]["grid"])
                               if state.mode == "phase" and not state.is3d and state.spec is not None and state.spec.meta.get("nus2d") else None),
                        calib2d=(state.info_calibration2d() if state.mode == "phase" and not state.is3d and state.spec is not None and state.spec.data.ndim == 3 else None),
                        kind3d=state.is3d, info3d=(state.info3d() if state.is3d else None), sm=(_sm_info(state.expdir) if state.mode == "phase" else None),
                        nus3d=(nus_info(state.expdir) if state.mode == "phase" and not state.is3d else None),
                        nus=(nusmod.read_nus_summary(state.expdir) if state.is3d and nusmod.is_nus_3d(state.expdir) and not _is_uniform_3d(state.expdir) else None),
                        default_params=params_path(state.expdir),
                        project=state.project, current=os.path.basename(state.expdir.rstrip("/")),
                        explicit_params=bool(state.params_file),
                        saved_params=saved_summary(state)))
                if u.path == "/api/3d/display":
                    try:
                        return self._send(200, json.load(open(paths.display3d_path(state.expdir))))
                    except (OSError, ValueError):
                        return self._send(200, {})
                if u.path == "/api/3d/status":
                    return self._send(200, state.status3d())
                if u.path == "/api/3d/proj":
                    import base64
                    meta, raw = state.proj3d(q.get("axis", ["0"])[0])
                    return self._send(200, dict(meta=meta, data=base64.b64encode(raw).decode("ascii")))
                if u.path == "/api/strips/jobs":
                    return self._send(200, strips_jobs(state))
                if u.path == "/api/strips/peaks":
                    return self._send(200, strips_peaks(state, q.get("job", [""])[0]))
                if u.path == "/api/strips/strip":
                    return self._send(200, strips_one(state, q))
                if u.path.startswith("/api/autoassign/"):
                    from .autoassign import service as aas
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        if what == "lists":
                            return self._send(200, aas.list_tables(state.project))
                        if what == "result":
                            return self._send(200, aas.load_result(state.project) or {})
                        if what == "summary":                             # completeness by atom and explained peaks by spectrum (autoassign/summary.py)
                            return self._send(200, aas.assignment_summary(state.project))
                        if what == "export":
                            text, mime, fn = aas.export(state.project, (q.get("fmt") or ["csv"])[0], float((q.get("min_p") or ["0.5"])[0]))
                            return self._send(200, dict(text=text, mime=mime, filename=fn))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/autonoe/"):
                    from .autonoe import service as ano
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        if what == "lists":
                            return self._send(200, ano.list_tables(state.project))
                        if what == "result":
                            return self._send(200, ano.load_result(state.project) or {})
                        if what == "export":
                            text, mime, fn = ano.export(state.project, (q.get("fmt") or ["csv"])[0])
                            return self._send(200, dict(text=text, mime=mime, filename=fn))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/xplor5c/"):                   # method 5c (structure/xplor5c): setup, status, result
                    from .structure.xplor5c import service as x5
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        run = (q.get("run") or [None])[0]
                        if not state.project:
                            raise ValueError("no project is open")
                        if what == "setup":
                            return self._send(200, x5.setup(state.project))
                        if what == "status":
                            return self._send(200, x5.status(state.project, run))
                        if what == "result":
                            return self._send(200, x5.result(state.project, run))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/structure/calc3d/"):
                    from .structure.calc3d import service as c3d
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        run_ = (q.get("run") or [None])[0]
                        if what == "setup":
                            return self._send(200, c3d.setup(state.project))
                        if what == "runs":
                            return self._send(200, dict(runs=c3d.list_runs(state.project)))
                        if what == "status":
                            return self._send(200, c3d.status(state.project, run_) or {})
                        if what == "result":
                            return self._send(200, c3d.result(state.project, run_) or {})
                        if what == "file":
                            text, fn = c3d.file(state.project, (q.get("name") or [""])[0], run_)
                            return self._send(200, dict(text=text, filename=fn))
                        if what == "deposit_zip":                         # the zip of the deposition folder of a run (pheasant_nmr/deposit)
                            st_ = c3d.status(state.project, run_) or {}
                            d_ = os.path.join(c3d.root(state.project), st_.get("run", ""), "deposition")
                            zs = [f for f in os.listdir(d_) if f.endswith(".zip")] if os.path.isdir(d_) else []
                            if not zs:
                                raise ValueError("make the deposition files first")
                            return self._send(200, open(os.path.join(d_, zs[0]), "rb").read(), "application/zip")
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/autopilot/"):                       # autoPilot (docs/AUTOPILOT.md)
                    from .autopilot import service as aps
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        run = (q.get("run") or [None])[0]
                        if what == "setup":
                            return self._send(200, aps.setup_info(state.project))
                        if what == "status":
                            return self._send(200, aps.status(state.project, run) or {})
                        if what == "runs":
                            return self._send(200, dict(runs=aps.list_runs(state.project)))
                        if what == "report":                                   # the report of a run, text or PDF (autopilot/report.py)
                            from .autopilot import report as apr
                            if (q.get("fmt") or ["txt"])[0] == "pdf":
                                from . import exportsave, pdfreport
                                title, secs = apr.sections(state.project, run)
                                pdf = pdfreport.build(title, secs)
                                saved = exportsave.save(state.project, "autopilot-%s-report.pdf" % title.split(": ")[-1], pdf)
                                return self._send(200, dict(path=saved, pages=pdf.count(b"/Type /Page ")))
                            text, fn = apr.text(state.project, run)
                            return self._send(200, dict(text=text, filename=fn))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/rx/"):                              # autoRelax (relaxauto.py)
                    from . import relaxauto as RXA
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        if not state.project:
                            raise ValueError("autoRelax needs a project folder")
                        g = lambda k, d=None: (q.get(k) or [d])[0]
                        if what == "jobs":
                            return self._send(200, RXA.jobs(state.project))
                        if what == "methods":                       # the equations of Data analysis > Relaxation / Peak ratios (the same text as the page)
                            return self._send(200, dict(methods=RXA.methods_analysis(g("kind", "relax"), g("model", "exp"), g("heights", "track"))))
                        if what == "ss_sources":                    # secondary structure for the stacked plot (asked on the page)
                            return self._send(200, dict(sources=RXA.ss_sources(state.project)))
                        if what == "ss":
                            return self._send(200, RXA.ss_get(state.project, g("id", "")))
                        if what == "status":
                            return self._send(200, RXA.status(g("id")))
                        if what == "runs":
                            return self._send(200, dict(runs=RXA.list_runs(state.project)))
                        if what == "result":
                            return self._send(200, RXA.load_run(state.project, g("run")))
                        if what == "file":
                            fn = g("f")
                            if fn not in ("report.txt", "residues.csv"):
                                raise ValueError("unknown file")
                            with open(os.path.join(RXA.runs_dir(state.project), os.path.basename(g("run")), fn)) as fh:
                                return self._send(200, dict(text=fh.read(), filename=fn))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/csp/"):                             # autoCSP-Kd (cspauto.py)
                    from . import cspauto as CSA
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        if not state.project:
                            raise ValueError("autoCSP-Kd needs a project folder")
                        g = lambda k, d=None: (q.get(k) or [d])[0]
                        if what == "jobs":
                            return self._send(200, CSA.jobs(state.project))
                        if what == "status":
                            return self._send(200, CSA.status(g("id")))
                        if what == "runs":
                            return self._send(200, dict(runs=CSA.list_runs(state.project)))
                        if what == "result":
                            return self._send(200, CSA.load_run(state.project, g("run")))
                        if what == "strips":
                            return self._send(200, CSA.strips(state.project, g("run"), g("label"), float(g("zoom", "1"))))
                        if what == "file":
                            fn = g("f")
                            if fn not in ("report.txt", "residues.csv", "global.csv"):
                                raise ValueError("unknown file")
                            fp = os.path.join(CSA.runs_dir(state.project), os.path.basename(g("run")), fn)
                            if fn == "global.csv" and not os.path.isfile(fp):            # runs saved before global.csv existed
                                with open(fp, "w") as fh:
                                    fh.write(CSA.global_csv(CSA.load_run(state.project, g("run"))))
                            with open(fp) as fh:
                                return self._send(200, dict(text=fh.read(), filename=fn))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/mf/"):                              # Analysis > ModelFree (mfpage.py, modelfree.py)
                    from . import mfpage as MFP
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        if not state.project:
                            raise ValueError("ModelFree needs a project folder")
                        g = lambda k, d=None: (q.get(k) or [d])[0]
                        if what == "sources":
                            return self._send(200, dict(MFP.sources(state.project), structures=MFP.structures(state.project), defaults=dict(
                                csa_ppm=-172.0, r_nh_A=1.02, mc=MFP.MF.MC_N)))
                        if what == "status":
                            return self._send(200, MFP.status(g("id")))
                        if what == "example":
                            return self._send(200, dict(text=MFP.EXAMPLE_CSV, filename="modelfree_example.csv"))
                        if what == "runs":
                            return self._send(200, dict(runs=MFP.list_runs(state.project)))
                        if what == "result":
                            return self._send(200, MFP.load_run(state.project, g("run", "")))
                        if what == "file":
                            fp = MFP.file_path(state.project, g("run", ""), g("f", ""))
                            if fp.endswith((".svg", ".png", ".pdf")):
                                ct = {"svg": "image/svg+xml", "png": "image/png", "pdf": "application/pdf"}[fp.rsplit(".", 1)[1]]
                                return self._send(200, open(fp, "rb").read(), ct)
                            with open(fp) as fh:
                                return self._send(200, dict(text=fh.read(), filename=os.path.basename(fp)))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/tc/"):                              # temperature coefficients (tempcoef.py)
                    from . import tempcoef as TC
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        if not state.project:
                            raise ValueError("the temperature analysis needs a project folder")
                        g = lambda k, d=None: (q.get(k) or [d])[0]
                        if what == "jobs":
                            return self._send(200, dict(TC.jobs(state.project), current=os.path.basename(state.expdir) if state.expdir else None))
                        if what == "status":
                            return self._send(200, TC.status(g("id")))
                        if what == "runs":
                            return self._send(200, dict(runs=TC.list_runs(state.project)))
                        if what == "result":
                            return self._send(200, TC.load_run(state.project, g("run")))
                        if what == "file":
                            fn = g("f")
                            if fn not in ("report.txt", "peaks.csv", "shifts.csv"):
                                raise ValueError("unknown file")
                            with open(os.path.join(TC.runs_dir(state.project), os.path.basename(g("run")), fn)) as fh:
                                return self._send(200, dict(text=fh.read(), filename=fn))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path == "/api/export/info":                               # the export folder in the left panel (path, number of files)
                    from . import exportsave
                    if not state.project:
                        return self._send(200, dict(path=None, files=0))
                    d = os.path.join(state.project, exportsave.FOLDER)
                    n = 0
                    for _r, _d, fs in os.walk(d):
                        n += sum(1 for f in fs if not f.endswith(".part"))
                        if n > 9999:
                            break
                    return self._send(200, dict(path=d, files=n, exists=os.path.isdir(d), local=bool(state.allow_browse)))
                if u.path.startswith("/api/hdx/"):                             # HDX (hdx.py)
                    from . import hdx as HDX
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        if not state.project:
                            raise ValueError("HDX needs a project folder")
                        g = lambda k, d=None: (q.get(k) or [d])[0]
                        if what == "jobs":
                            out = []
                            for n in HDX.project_jobs(state.project):
                                sg = HDX.signature(os.path.join(state.project, n))
                                npk, nas = HDX.peak_counts(os.path.join(state.project, n)) if len(sg) == 3 else (0, 0)
                                out.append(dict(name=n, pulprog=sg[0], ndim=len(sg) - 1, peaks=npk, assigned=nas))
                            return self._send(200, dict(jobs=out, current=os.path.basename(state.expdir) if state.expdir else None))
                        if what == "series":
                            S = HDX.series(state.project, g("first"), g("last") or None, g("ref", "auto") if g("ref", "auto") != "none" else None,
                                           g("timing", "mid"), float(g("dead", "0") or 0))
                            return self._send(200, S)
                        if what == "status":
                            return self._send(200, HDX.status(g("id")))
                        if what == "runs":
                            return self._send(200, dict(runs=HDX.list_runs(state.project)))
                        if what == "result":
                            return self._send(200, HDX.load_run(state.project, g("run")))
                        if what == "file":
                            fn = g("f")
                            if fn not in ("report.txt", "peaks.csv", "intensities.csv", "ratios.csv"):
                                raise ValueError("unknown file")
                            fp = os.path.join(HDX.runs_dir(state.project), os.path.basename(g("run")), fn)
                            if fn == "ratios.csv" and not os.path.isfile(fp):                # a run from before the ratios file: made now
                                return self._send(200, dict(text=HDX.ratios_csv(HDX.load_run(state.project, g("run"))), filename=fn))
                            with open(fp) as fh:
                                return self._send(200, dict(text=fh.read(), filename=fn))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/quality/"):
                    from .quality import service as qs
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        jid = (q.get("id") or [None])[0]
                        if what == "env":
                            return self._send(200, qs.environment())
                        if what == "sources":
                            return self._send(200, dict(sources=qs.sources(state.project), results=qs.list_results(state.project)))
                        if what == "status":
                            return self._send(200, qs.status(state.project, jid))
                        if what == "result":
                            return self._send(200, qs.result(state.project, jid) or {})
                        if what in ("report", "csv", "json", "pdb"):
                            text, fn, mime = qs.file(state.project, jid, what)
                            return self._send(200, text.encode("utf-8"), mime + "; charset=utf-8")
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/structure/s2cs/"):
                    from .structure import s2cs_service as s2c
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        if what == "status":
                            return self._send(200, s2c.status())
                        if what == "result":
                            return self._send(200, s2c.load_result(state.project) or {})
                        if what == "export":
                            text, mime, fn = s2c.export(state.project, (q.get("fmt") or ["csv"])[0])
                            return self._send(200, dict(text=text, mime=mime, filename=fn))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path.startswith("/api/structure/cnnshift/"):
                    from .structure import service as csn
                    try:
                        what = u.path.rsplit("/", 1)[1]
                        if what == "sources":
                            return self._send(200, dict(sources=csn.project_sources(state.project)))
                        if what == "source":
                            return self._send(200, csn.project_list(state.project, (q.get("id") or [""])[0]))
                        if what == "status":
                            return self._send(200, csn.status())
                        if what == "progress":
                            return self._send(200, csn.progress())
                        if what == "result":
                            return self._send(200, csn.load_result(state.project) or {})
                        if what == "rama":
                            return self._send(200, csn.rama())
                        if what == "ramaregion":
                            return self._send(200, csn.rama_region((q.get("cls") or ["general"])[0], (q.get("phi") or ["0"])[0], (q.get("psi") or ["0"])[0]))
                        if what == "export":
                            text, mime, fn = csn.export(state.project, (q.get("fmt") or ["tsv"])[0])
                            return self._send(200, dict(text=text, mime=mime, filename=fn))
                        raise ValueError("unknown request")
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path == "/api/peaks3d":
                    try:
                        return self._send(200, peaks3d_get(state, q.get("job", [""])[0]))
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path == "/api/window":              # the window function for the preview on the page: ~300 points of it
                    try:
                        typ = q.get("type", ["sp"])[0]
                        par = {k: float(v[0]) for k, v in q.items() if k not in ("type", "dim") and v[0] not in ("", "null")}
                        n, sw = window_axis(state, q.get("dim", ["d"])[0])
                        w = f.window_values(typ, n, sw, **par)
                        step = max(1, len(w) // 300)
                        return self._send(200, dict(n=int(n), sw=sw, aq=n / sw, x=[round(float(i) / max(n - 1, 1), 5) for i in range(0, len(w), step)],
                                                    w=[round(float(v), 5) for v in w[::step]]))
                    except Exception as e:
                        return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
                if u.path == "/api/3d/volume":
                    regs = []
                    for k in ("f1", "f2", "f3"):
                        v = q.get(k, [""])[0]
                        a, _, b = v.partition(":")
                        regs.append((float(a), float(b)) if a != "" and b != "" else None)
                    arr, meta = state.volume3d(regs, int(float(q.get("max", ["2000000"])[0])))
                    return self._send(200, meta)
                if u.path == "/api/3d/volume/data":
                    vol = getattr(state, "_vol", None)
                    if vol is None or int(q.get("id", ["0"])[0]) != vol[1]["id"]:
                        return self._send(409, dict(error="the volume changed: ask for it again"))
                    return self._send(200, vol[0].astype("<f4").tobytes(), "application/octet-stream")
                if u.path == "/api/3d/view":
                    return self._send(200, state.show3d(q.get("mode", ["proj"])[0], q.get("axis", ["0"])[0], q.get("idx", ["0"])[0]))
                if u.path == "/api/saved_params":
                    files = find_saved_params(state.expdir) if state.mode == "phase" else []
                    want = q.get("path", [files[0] if files else ""])[0]
                    if want not in files:
                        raise ValueError("no saved parameters found for this experiment")
                    from .params import read_params
                    return self._send(200, dict(path=want, params=merged(read_params(want))))
                if u.path.startswith("/molstar/"):
                    from .quality import service as qs
                    name, d = os.path.basename(u.path), qs.molstar_dir()
                    if not d or name not in ("molstar.js", "molstar.css") or not os.path.isfile(os.path.join(d, name)):
                        return self._send(404, dict(error="Mol* is not installed here"))
                    return self._send(200, open(os.path.join(d, name), "rb").read(), "application/javascript" if name.endswith(".js") else "text/css")
                if u.path.startswith("/assets/"):
                    name = os.path.basename(u.path)
                    fn = os.path.join(os.path.dirname(__file__), "assets", name)
                    if name not in ("banner.png", "logo.png", "mark.png", "favicon.png") or not os.path.isfile(fn):
                        return self._send(404, dict(error="not found"))
                    return self._send(200, open(fn, "rb").read(), "image/png")
                if u.path == "/api/ref":
                    from .reference import settings, new_carriers, water_ppm
                    p = _params_from_query(q)
                    p["ref"]["on"] = True
                    out = dict(te=state.spec.meta.get("te"), ok=False)
                    if state.spec.axes[-1].label == "1H":
                        st_ = settings(state.spec, p["ref"])
                        out.update(ok=True, temp=st_["temp"], water_obs=st_["water_obs"], water_ref=st_["water_ref"],
                                   water_from_temp=water_ppm(st_["temp"]),
                                   carriers=[dict(label=l, old=o, new=n) for l, o, n in new_carriers(state.spec, p["ref"])])
                    return self._send(200, out)
                if u.path in ("/api/ucsf/list", "/api/ucsf/meta", "/api/ucsf/data", "/api/analysis"):
                    if not state.allow_browse or not state.project:
                        raise PermissionError("the Analysis tab needs a local project folder")
                    if u.path == "/api/ucsf/list":
                        return self._send(200, dict(project=state.project, files=list_ucsf(state.project)))
                    if u.path == "/api/analysis":
                        if q.get("job"):                                # the analysis of another job of the project (autoRelax reads the jobs it analysed)
                            jd = os.path.join(state.project, os.path.basename(q["job"][0]))
                            jf = paths.job_analysis_path(jd)
                            out = paths.fix_analysis_paths(state.project, json.load(open(jf))) if os.path.isfile(jf) else {}
                            return self._send(200, out or {})
                        jf = paths.job_analysis_path(state.expdir) if state.expdir and is_bruker(state.expdir) else None
                        fn = jf if jf and os.path.isfile(jf) else find_analysis(state.project)       # this job's own analysis, else the shared one of older versions
                        out = paths.fix_analysis_paths(state.project, json.load(open(fn))) if fn else {}
                        if out is not None:
                            out["own"] = bool(jf and fn == jf)          # the job's own analysis, not the shared one of older versions that is borrowed
                        return self._send(200, out)
                    meta, raw = load_ucsf_pack(q["path"][0])
                    return self._send(200, meta if u.path == "/api/ucsf/meta" else raw,
                                      "application/json" if u.path == "/api/ucsf/meta" else "application/octet-stream")
                if u.path == "/api/pslice":
                    return self._send(200, state.pslice(float(q["x"][0]), float(q["y"][0]), _params_from_query(q)))
                if u.path == "/api/peaklist":
                    from .peaklist import read_peaklist
                    if not state.allow_browse:
                        raise PermissionError("reading a peak list needs a local server")
                    return self._send(200, dict(peaks=read_peaklist(os.path.realpath(os.path.expanduser(q["path"][0])))))
                if u.path == "/api/batch/status":
                    from .batch import batch_status
                    return self._send(200, batch_status(q["id"][0]))
                if u.path == "/api/assign/sources":
                    if not state.allow_browse or not state.project:
                        raise PermissionError("assignments need a local project folder")
                    from .assign import find_sources
                    return self._send(200, dict(sources=find_sources(state.project)))
                if u.path == "/api/assign/peaks":
                    if not state.allow_browse or not state.project:
                        raise PermissionError("assignments need a local project folder")
                    from .assign import source_peaks
                    return self._send(200, dict(peaks=source_peaks(state.project, os.path.realpath(q["path"][0]))))
                if u.path == "/api/peaklist/list":
                    out = []
                    for dd in ([state.project] if state.project else []) + ([os.path.join(state.project, n) for n in sorted(os.listdir(state.project))
                                                                             if os.path.isdir(os.path.join(state.project, n))] if state.project and os.path.isdir(state.project) else []):
                        for fn in sorted(os.listdir(dd)):
                            if fn.lower().endswith((".list", ".csv", ".tsv")) and os.path.isfile(os.path.join(dd, fn)):
                                out.append(os.path.join(dd, fn))
                    return self._send(200, dict(files=out))
                if u.path == "/api/expinfo":
                    if state.mode != "phase" or not state.expdir:
                        return self._send(200, dict(none=True))
                    d = expinfo.collect(state.expdir)
                    d["processing"] = processing_info(state)
                    d["version"] = __version__
                    return self._send(200, d)
                if u.path == "/api/peaks":
                    if state.mode != "phase" or not state.expdir:
                        return self._send(200, dict(none=True, formats=peakio.FORMATS))
                    ed = _peak_job_dir(state, (q.get("job") or [""])[0])
                    t, src = peaks_for(state, ed)
                    base = str(ed)                    # an IPAP experiment has a list for each of its up and down spectra besides its own
                    lists = [n for n in ("up", "down") if os.path.isfile(os.path.join(paths.out_dir(base), f"peaks-{n}.json")) or find_ipap(base, n)]
                    return self._send(200, dict(table=t, source=src, path=peaktable.peaks_path(ed), formats=peakio.FORMATS, job=os.path.basename(ed.rstrip("/")), lists=lists if len(lists) == 2 else [], list=getattr(ed, "list_name", None) or ""))
                if u.path == "/api/results":                   # the pool: the results of the experiments of the project side by side
                    if not state.project or not os.path.isdir(state.project):
                        return self._send(200, dict(none=True))
                    tol = (float((q.get("tol_h") or [results.TOL[0]])[0]), float((q.get("tol_n") or [results.TOL[1]])[0]))
                    have = results.jobs_with_results(state.project)
                    out = dict(result_jobs=have, tol=list(tol))
                    if have:
                        out["table"] = results.pool(state.project, tol)
                    return self._send(200, out)
                if u.path == "/api/ipap/lists":               # the two lists of the IPAP analysis of one experiment
                    from . import ipaplists
                    return self._send(200, ipaplists.load(_peak_job_dir(state, (q.get("job") or [""])[0])))
                if u.path == "/api/analyses":                 # the registered analyses (see analyses/): what they produce and what they store in the Peaks
                    from . import analyses
                    return self._send(200, dict(analyses=analyses.declarations()))
                if u.path == "/api/sample":                   # what the person says about the sample: project (all experiments) and this experiment, kept apart from the peaks
                    if state.mode != "phase" or not state.expdir:
                        return self._send(200, dict(none=True))
                    ex = expinfo.experiment(state.expdir)
                    dims = expinfo.dimensions(state.expdir)
                    auto = dict(field_1H_MHz=next((d["sfo_mhz"] for d in dims if d["nucleus"] == "1H"), None), temperature_K=ex.get("temperature_k"), solvent=ex.get("solvent"),
                                pulse_program=ex.get("pulprog"), date=ex.get("date"), topspin=(ex.get("run") or {}).get("topspin"), probe=ex.get("probe"))
                    return self._send(200, dict(fields={k: dict(label=v[0], kind=v[1]) for k, v in sampleinfo.FIELDS.items()}, project=sampleinfo.load(state.project),
                                                experiment=sampleinfo.load(state.expdir), auto=auto, title_lines=expinfo.title_lines(state.expdir), project_path=sampleinfo.path(state.project), experiment_path=sampleinfo.path(state.expdir)))
                if u.path == "/api/settings":
                    return self._send(200, dict(workers=usersettings.workers(), default_workers=__import__("pheasant_nmr.parallel", fromlist=["x"]).default_workers(), cores=__import__("pheasant_nmr.parallel", fromlist=["x"]).max_workers(), logical=os.cpu_count() or 1))
                if u.path == "/api/series/delays":
                    # x values for spectra from consecutive experiments (expno k -> entry k of the list of the first one)
                    pths = q.get("path", [])
                    exps = sorted({os.path.dirname(x) for x in pths}, key=paths.job_key)
                    ls = list_files(exps[0]) if exps else {}
                    name = next((n for n in ("vdlist", "vplist", "vclist") if n in ls), None)
                    out, vals, unit, note = {}, (ls.get(name) if name else None), None, ""
                    if name in ("vdlist", "vplist"):
                        unit = "ms"
                        lp = list_path(exps[0], name)
                        if lp and list_has_unitless_times(lp, name):
                            note = "the values have no unit (m, u, s) and are read as seconds"
                    elif name == "vclist":
                        t = counter_times(exps[0], vals)
                        ld = None if t else loop_delay(exps[0])
                        if t:
                            vals, unit, note = t, "ms", "counters converted with a time file"
                        elif ld:
                            vals, unit, note = [c * ld["ms"] for c in vals], "ms", f"derived: counter x {ld['name']} ({ld['ms']:g} ms, \"{ld['description']}\")"
                        else:
                            unit = "counts"
                    if name:
                        for x in pths:
                            d = os.path.dirname(x)
                            if d in exps and exps.index(d) < len(vals):
                                out[x] = vals[exps.index(d)]
                    return self._send(200, dict(source=name, values=out, unit=unit, note=note))
                if u.path == "/api/project":                   # the manifest of a combined project (several data folders), or null
                    from . import multiproject
                    return self._send(200, dict(project=state.project, combined=multiproject.load(state.project) if state.project else None))
                if u.path == "/api/system":                    # this computer: cores, memory, GPUs, disk space / quota, Python (the Projects screen)
                    from . import sysinfo, projects
                    return self._send(200, sysinfo.summary([os.path.dirname(p["path"]) for p in projects.listing() if p.get("exists")]))
                if u.path == "/api/programs":                  # external programs (POKY, Xplor-NIH, CYANA, Python with OpenMM): where they are
                    from . import programs
                    return self._send(200, dict(programs=programs.listing()))
                if u.path == "/api/projects/printjobs":        # the figure print jobs of the open project (figure dialog)
                    from . import projects
                    return self._send(200, dict(jobs=projects.get_print_jobs(state.project or state.expdir) if (state.project or state.expdir) else []))
                if u.path in ("/api/projects/settings", "/api/projects/template"):     # the open project's sequence / first residue / template structure
                    from . import projects
                    if not state.project:
                        return self._send(200, dict(none=True))
                    return self._send(200, projects.get_settings(state.project) if u.path.endswith("settings") else (projects.template_text(state.project) or dict(none=True)))
                if u.path == "/api/projects":                  # the person's projects and the open one
                    from . import projects
                    cur = next((p for p in projects.listing() if state.project and os.path.realpath(p["path"]) == os.path.realpath(state.project)), None)
                    return self._send(200, dict(projects=projects.listing(), current=cur, mode=state.mode, can_browse=state.allow_browse))
                if u.path == "/api/jobs":
                    if state.project and os.path.isdir(state.project):            # a combined project: raw files collected after a job was made are linked in (multiproject.sync)
                        try:
                            from . import multiproject
                            multiproject.sync(state.project)
                        except Exception:
                            pass
                    ucsfs = []
                    if state.project and os.path.isdir(state.project):
                        ucsfs = [dict(file=f, path=os.path.join(state.project, f), name=os.path.splitext(f)[0])
                                 for f in sorted(os.listdir(state.project)) if f.lower().endswith(".ucsf")]
                    return self._send(200, dict(project=state.project, ucsfs=ucsfs, current=state.name,
                                                jobs=list_jobs(state.project) if state.project else []))
                if u.path == "/api/ls":
                    return self._send(200, list_dir(q.get("path", [""])[0] or default_dir(state), state, q.get("probe", ["0"])[0] == "1",
                                                     q.get("archives", ["0"])[0] == "1", q.get("structures", ["0"])[0] == "1", exts=_exts(q)))
                if u.path == "/api/read_text_file":                  # a file chosen in Pheasant's own chooser for a file box (local server only)
                    if not state.allow_browse:
                        raise PermissionError("file browsing is disabled when serving on a non-local address")
                    ex = _exts(q)
                    fp = os.path.realpath(os.path.expanduser(q.get("path", [""])[0]))
                    if not ex or not fp.lower().endswith(ex) or not os.path.isfile(fp):
                        raise ValueError("not a file of the kinds asked for (%s)" % ", ".join(ex or ()))
                    if os.path.getsize(fp) > STRUCTURE_MAX:
                        raise ValueError("file larger than 50 MB")
                    with open(fp, encoding="utf-8", errors="replace") as fh:
                        return self._send(200, dict(name=os.path.basename(fp), text=fh.read(), path=fp))
                if u.path == "/api/structure_file":                 # a template chosen in Pheasant's own chooser (local server only)
                    if not state.allow_browse:
                        raise PermissionError("file browsing is disabled when serving on a non-local address")
                    fp = os.path.realpath(os.path.expanduser(q.get("path", [""])[0]))
                    if not fp.lower().endswith(STRUCTURE_EXT) or not os.path.isfile(fp):
                        raise ValueError("not a structure file (.pdb, .ent, .cif, .mmcif)")
                    if os.path.getsize(fp) > STRUCTURE_MAX:
                        raise ValueError("structure file larger than 50 MB")
                    with open(fp, encoding="utf-8", errors="replace") as fh:
                        return self._send(200, dict(name=os.path.basename(fp), text=fh.read(), path=fp))
                if u.path == "/api/flipcheck":
                    from .orient import detect_flip
                    return self._send(200, detect_flip(state.spec, _params_from_query(q)))
                if u.path == "/api/view/meta":
                    if not state.view:
                        return self._send(200, dict(ready=False))
                    meta = dict(state.view["meta"], display=saved_display(state))
                    if getattr(state, "ipap", False):
                        have = set(state.ipap_set or {}) | {c for c, _ in state.comps() if find_ipap(state.expdir, c)}
                        meta.update(component=state.view_comp, components=[dict(name=c, label=l) for c, l in state.comps() if c in have])
                    return self._send(200, meta)
                if u.path == "/api/view/select":
                    return self._send(200, state.select_comp(q["name"][0]))
                if u.path == "/api/view/data":
                    if not state.view:
                        return self._send(404, dict(error="nothing processed yet"))
                    return self._send(200, state.view["raw"], "application/octet-stream")
                if u.path == "/api/slice":
                    dim = int(q.get("dim", ["2"])[0])
                    idx = int(q["idx"][0]) if "idx" in q else -1
                    return self._send(200, state.slice(dim, idx, _params_from_query(q)))
                if u.path == "/api/dosy/saved":
                    return self._send(200, dosy.load_saved(state.expdir) or {})
                if u.path == "/api/baseline1d":
                    return self._send(200, dict(base=state.slice1d(_params_from_query(q), baseline=True)["base"]))
                if u.path == "/api/auto" and state.spec.data.ndim == 1:
                    p0, p1 = f.autophase_acme(state.f1d(_params_from_query(q)).data)
                    return self._send(200, dict(p0=p0, p1=p1))
                if u.path == "/api/auto":
                    dim = int(q.get("dim", ["2"])[0])
                    idx = int(q["idx"][0]) if "idx" in q else -1
                    p = _params_from_query(q)
                    sl = state.slice(dim, idx, p)
                    from .core import Spectrum
                    row = np.array(sl["re"]) + 1j * np.array(sl["im"])
                    if dim == 1:   # a sum of many columns has a rolling baseline that biases auto-phasing: use the strongest column
                        d = state.amide_rows(p)
                        row = d[int(np.argmax(np.abs(d).max(axis=1)))]
                    p0 = f.autophase0(Spectrum(row[None, :], [state.spec.axes[-1]]))
                    return self._send(200, dict(p0=p0))
                return self._send(404, dict(error="not found"))
            except Exception as e:  # report to the page instead of dropping the socket
                return self._send(500, dict(error=f"{type(e).__name__}: {e}"))

        def do_POST(self):
            if not self._guard(True):
                return
            path = urlparse(self.path).path
            if path.startswith("/api/license/"):                                # voluntary registration; no other request looks at the license
                from . import licensing as _lic, registration as _reg
                org = self.headers.get("Origin")
                if (org and urlparse(org).netloc != self.headers.get("Host")) or self.headers.get("Sec-Fetch-Site") == "cross-site" \
                        or "application/json" not in (self.headers.get("Content-Type") or ""):
                    return self._send(403, dict(error="registration requests are accepted from this page only"))
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    if n > 64000:
                        return self._send(413, dict(error="request too large"))
                    b = json.loads(self.rfile.read(n) or b"{}")
                    if path == "/api/license/activate":                    # paste or file text; a code that does not verify never replaces the stored one
                        try:
                            _lic.activate(str(b.get("code") or ""), confirm=bool(b.get("confirm")))
                        except _lic.LicenseError as e:
                            return self._send(409 if e.state == "needs_confirm" else 400, dict(error=str(e), state=e.state))
                        return self._send(200, _lic.status())
                    if path == "/api/license/check":                       # the summary of a pasted / imported code, before it is saved
                        try:
                            return self._send(200, dict(ok=True, license=_lic.verify(str(b.get("code") or "")).as_dict()))
                        except _lic.LicenseError as e:
                            return self._send(400, dict(error=str(e), state=e.state))
                    if path == "/api/license/deactivate":
                        _lic.deactivate()
                        return self._send(200, _lic.status())
                    if path == "/api/license/clear_pending":
                        _lic.clear_pending()
                        return self._send(200, _lic.status())
                    if path == "/api/license/reminder":                    # the automatic reminder due today (claimed: other tabs / reloads get none)
                        return self._send(200, dict(kind=None if state.busy else _lic.reminder()))
                    if path in ("/api/license/register", "/api/license/resend"):
                        try:
                            if path == "/api/license/resend":
                                out = _reg.resend(str(b.get("email") or ""), b.get("request_id"))
                            else:
                                op = "renew_academic" if b.get("op") == "renew_academic" else "register_academic"
                                out = _reg.register(op, b.get("form") or {}, b.get("request_id"))
                        except _reg.ServiceError as e:
                            return self._send(503, dict(error=str(e), retry=e.retry))
                        return self._send(200 if out.get("ok") else 400, out)
                    return self._send(404, dict(error="unknown license request"))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/export/open":                                     # show <project>/export[/folder] in Finder / Explorer / the file manager
                org = self.headers.get("Origin")
                if (org and urlparse(org).netloc != self.headers.get("Host")) or self.headers.get("Sec-Fetch-Site") == "cross-site" \
                        or "application/json" not in (self.headers.get("Content-Type") or ""):
                    return self._send(403, dict(error="accepted from this page only"))
                try:
                    from . import exportsave, procutil
                    if not state.allow_browse or not state.project:
                        raise PermissionError("only when Pheasant NMR runs on this computer with a project open")
                    body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4000)) or b"{}")
                    sub = str(body.get("folder") or "")
                    d = os.path.join(state.project, exportsave.FOLDER, exportsave.safe_name(sub)) if sub else os.path.join(state.project, exportsave.FOLDER)
                    os.makedirs(d, exist_ok=True)
                    return self._send(200, dict(path=d, opened_with=procutil.open_folder(d)))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/export/save":                                     # an exported file into <project>/export/ (exportsave.py); the body is the file itself
                try:
                    from . import exportsave
                    q = parse_qs(urlparse(self.path).query)
                    data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                    saved = exportsave.save(state.project, (q.get("name") or [""])[0], data, (q.get("folder") or [""])[0], (q.get("overwrite") or [""])[0] == "1")
                    return self._send(200, dict(path=saved, folder=os.path.dirname(saved), name=os.path.basename(saved)))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/export/pdf":                                      # a multi-page report (pdfreport.py) into <project>/export/[folder/]
                try:
                    import base64
                    from . import exportsave, pdfreport
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    secs = []
                    for s_ in body.get("sections") or []:
                        if s_.get("kind") == "image" and s_.get("jpeg"):
                            s_ = dict(s_, jpeg=base64.b64decode(str(s_["jpeg"]).split(",")[-1]))
                        secs.append(s_)
                    pdf = pdfreport.build(str(body.get("title") or "Pheasant NMR report"), secs)
                    saved = exportsave.save(state.project, str(body.get("name") or "report.pdf"), pdf, str(body.get("folder") or ""), bool(body.get("overwrite")))
                    return self._send(200, dict(path=saved, pages=pdf.count(b"/Type /Page ") , bytes=len(pdf)))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/4d/autopick":                                     # the 4D picking in one step (candidates, the project's 3D NOESY found, cross-check, the rule of)
                try:
                    from .nus4d import service as _s4
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    d = os.path.join(state.project or "", os.path.basename(str(body.get("job") or "")))
                    return self._send(200, _s4.auto_pick(d, state.project))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/4d/pick/save":                                   # the last 4D picking into the peak table of that experiment (the old table copied first)
                try:
                    from .nus4d import service as _s4
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    d = os.path.join(state.project or "", os.path.basename(str(body.get("job") or "")))
                    return self._send(200, _s4.save_picks(d, min_snr=float(body["min_snr"]) if body.get("min_snr") else None, confirmed_3d=bool(body.get("confirmed_3d")), project=state.project))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/4d/process", "/api/4d/process/stop"):           # start / stop the reconstruction of a 4D NUS experiment (background thread, GPU queue)
                try:
                    from .nus4d import service as _s4
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    job = os.path.basename(str(body.get("job") or ""))
                    d = os.path.join(state.project or "", job)
                    if not job or not os.path.isdir(d):
                        raise ValueError("no such experiment: %s" % job)
                    if path.endswith("/stop"):
                        return self._send(200, _s4.stop_process(d))
                    return self._send(200, _s4.start_process(d, body.get("opts") or {}))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/dosy/run":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if state.mode != "phase" or not dosy.is_dosy(state.expdir):
                        raise ValueError("this experiment is not a DOSY series")
                    res = dosy.run(state.expdir, dict(body))
                    try:
                        res["saved"] = dosy.save(state.expdir, {k: v for k, v in body.items()}, res)          # the settings and the results stay with the job
                    except OSError as e:
                        res["saved"] = None
                        res["save_error"] = str(e)
                    return self._send(200, res)
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/stack1d":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse or not state.project:
                        raise PermissionError("the 1D stack needs a local project folder")
                    return self._send(200, dict(spectra=stack_1d(state.project, body.get("jobs") or [], merged(body.get("params")), bool(body.get("auto")))))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/job_mark":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse or not state.project:
                        raise PermissionError("marks need a local project folder")
                    d = os.path.join(state.project, os.path.basename(str(body["name"])))
                    if not is_bruker(d):
                        raise ValueError(f"{body['name']} is not an experiment")
                    return self._send(200, dict(name=body["name"], mark=paths.write_mark(d, body.get("mark"))))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/calibration":
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if state.mode != "phase" or state.is3d or state.spec is None or state.spec.data.ndim != 3:
                        raise ValueError("Select a 2D experiment or a series first")
                    return self._send(200, dict(calibration=state.set_calibration2d(body.get("calibration"))))
                except Exception as e:
                    return self._send(400, dict(error=str(e)))
            if path == "/api/3d/calibration":
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if not state.is3d:
                        raise ValueError("Select a 3D experiment first")
                    if state.job3d.get("state") in ("running", "stopping"):
                        raise ValueError("Stop processing before changing calibration")
                    value = calibration.normalize(body.get("calibration"))
                    previous = state.calibration3d
                    state.calibration3d = value
                    try:
                        state.save_params3d(params=body.get("params"))
                    except Exception:
                        state.calibration3d = previous
                        raise
                    state.set_plane(state.plane)
                    return self._send(200, dict(calibration=value))
                except Exception as e:
                    return self._send(400, dict(error=str(e)))
            if path == "/api/3d/plane2d":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.is3d:
                        raise ValueError("this experiment is not a 3D")
                    return self._send(200, state.set_plane(body["which"], body.get("params")))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/3d/display":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.is3d or not state.allow_browse:
                        raise ValueError("this experiment is not a 3D")
                    thr = [float(x) for x in body.get("thr", [])][:3]
                    fn = paths.display3d_path(state.expdir)
                    os.makedirs(os.path.dirname(fn), exist_ok=True)
                    with open(fn, "w") as fh:
                        json.dump(dict(thr=thr, fac=float(body.get("fac", 1.6))), fh)
                    return self._send(200, dict(output=fn))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/3d/save_params":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.is3d:
                        raise ValueError("this experiment is not a 3D")
                    out = state.save_params3d(body.get("opts"), body.get("params"))
                    return self._send(200, dict(output=out, saved=state.saved3d))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/sample", "/api/settings"):
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if path == "/api/settings":
                        return self._send(200, dict(workers=usersettings.save_workers(body.get("workers"))))
                    if state.mode != "phase" or not state.expdir:
                        raise ValueError("no experiment is open")
                    scope = body.get("scope")
                    if scope not in ("project", "experiment"):
                        raise ValueError("scope: project or experiment")
                    folder = state.project if scope == "project" else state.expdir
                    sampleinfo.save(folder, body.get("values"), scope)
                    return self._send(200, dict(project=sampleinfo.load(state.project), experiment=sampleinfo.load(state.expdir)))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/3d/copy_params":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.is3d:
                        raise ValueError("this experiment is not a 3D")
                    return self._send(200, state.copy_params3d(body.get("job")))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/3d/autoprocess":
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if not state.is3d:
                        raise ValueError("this experiment is not a 3D")
                    state.autoprocess3d(body.get("opts"), body.get("params"))
                    return self._send(200, state.status3d())
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/3d/process", "/api/3d/save", "/api/3d/stop"):
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.is3d:
                        raise ValueError("this experiment is not a 3D")
                    if path == "/api/3d/stop":
                        return self._send(200, state.cancel3d())
                    if path == "/api/3d/save":
                        return self._send(200, dict(output=state.save3d(body.get("sm_part")), warning=getattr(state, "sm_warning", None)))
                    state.process3d(body.get("opts"), body.get("params"))
                    return self._send(200, state.status3d())
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/autoprocess":                                     # phases of both dimensions found automatically, then LP + POLY (autoprocess/)
                try:
                    from .autoprocess import twod as A2, records as AR
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if state.is3d:
                        raise ValueError("a 3D: use autoProcess of the 3D tab")
                    from .bruker import read_bruker as _rb
                    series = getattr(state, "series_kind", None)
                    if series == "planes":                                         # stacked / interleaved planes: the phases of the FIRST plane for all
                        sp_ = _rb(state.expdir, plane=0, nplanes=state.nplanes, layout=state.series_layout_)
                    elif state.ipap and series == "noe":                           # heteronuclear NOE: the reference (all positive)
                        sp_ = _rb(state.expdir, part="ref")
                    elif state.ipap:                                               # IPAP: the in-phase part (all positive); AP follows with its own offsets
                        sp_ = _rb(state.expdir, ipap="ip")
                    else:
                        sp_ = None
                    p0 = merged(body.get("params"))
                    if "display" not in (body.get("params") or {}):
                        sd = saved_display(state)
                        if sd:
                            p0["display"] = sd
                    r = A2.auto2d(state.expdir, p0, spec=sp_)
                    if not r["ok"]:
                        AR.save(state.expdir, False, r, p0)
                        return self._send(200, dict(r, record=AR.path(state.expdir, False)))
                    ph = r["phases"]
                    p = merged(dict(p0, p0=ph["p0"], p1=ph["p1"], p0_2=ph["p0_2"], p1_2=ph["p1_2"], ext=r["ext"]))
                    p["lp"] = dict(p["lp"], on=True)                                    # the final processing: LP and POLY always
                    p["poly"] = dict(p["poly"], direct=True, indirect=True)
                    p["ref"] = dict(on=True, temp=None, water_obs=None, water_ref=None)
                    state.params = p
                    if series == "planes":
                        from .pipeline import process_planes
                        res = process_planes(state.expdir, dict(p, series=dict(n=state.nplanes, layout=state.series_layout_)))
                        state.ipap_set = dict(res)
                        state.view_comp = res[0][0]
                        meta = state.set_view(res[0][1], params=p)
                    elif state.ipap and series == "noe":
                        from .pipeline import process_noe
                        rn = process_noe(state.expdir, p)
                        state.ipap_set = dict(NOE=rn["noe"], REF=rn["ref"])
                        state.view_comp = "NOE"
                        meta = state.set_view(rn["noe"], params=p)
                    elif state.ipap:
                        from .pipeline import process_ipap
                        ri = process_ipap(state.expdir, p)
                        state.ipap_set = dict(IP=ri["ip"], AP=ri["ap"], up=ri["up"], down=ri["down"])
                        state.view_comp = "IP"
                        meta = state.set_view(ri["ip"], params=p)
                    else:
                        state.ipap_set = None
                        spec_f = process(state.expdir, p)
                        meta = state.set_view(spec_f, params=p)
                        if r.get("choose"):                                    # positive and negative peaks, no rule: the person picks A or B (nothing written yet)
                            from .autoprocess import core as AK
                            hx_, hy_ = spec_f.axes[0].ppm_scale(), spec_f.axes[1].ppm_scale()
                            mp = AK.preview_map(spec_f.data, hx_, hy_)
                            state._auto_pending = dict(p=p, r=r, kind="2d")
                            neg = dict(mp, data=(-np.asarray(mp["data"])).round(2).tolist())
                            pb = dict(ph, p0=round(((ph["p0"] + 180.0 + 180.0) % 360.0) - 180.0, 1))
                            return self._send(200, dict(r, choose=True, params=p, view=meta, x_label=str(spec_f.axes[0].label), y_label=str(spec_f.axes[1].label),
                                                        options=[dict(label="A", note="the major peaks positive", phases=ph, map=mp), dict(label="B", note="flipped (A + 180 deg)", phases=pb, map=neg)]))
                    r["phased_on"] = "the first plane" if series == "planes" else "the reference" if (state.ipap and series == "noe") else "the in-phase (IP) part" if state.ipap else "the spectrum"
                    out = state.write_view("ucsf", tag="autoProcess")
                    rec = AR.save(state.expdir, False, r, p, output=out)
                    return self._send(200, dict(r, params=p, view=meta, output=out, record=rec))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/autoprocess/choose", "/api/3d/autoprocess/choose"):   # the A / B choice of the overall sign
                try:
                    from .autoprocess import records as AR
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    ch = body.get("choice")
                    if ch not in ("A", "B"):
                        raise ValueError("choice: A or B")
                    if path.endswith("/3d/autoprocess/choose"):
                        return self._send(200, state.choose3d(ch, bool(body.get("remember", True))))
                    pend = getattr(state, "_auto_pending", None)
                    if not pend or pend.get("kind") != "2d":
                        raise ValueError("no autoProcess result is waiting for a choice")
                    p, r = pend["p"], pend["r"]
                    if ch == "B":
                        state.view_spec.data = -state.view_spec.data
                        p = merged(dict(p, p0=((p["p0"] + 360.0) % 360.0) - 180.0))
                        state.params = state.view_params = p
                        r["phases"] = dict(r["phases"], p0=round(p["p0"], 1))
                    if body.get("remember", True):
                        usersettings.save_sign_choice(str(state.spec.meta.get("pulprog", "") if state.spec is not None else ""), ch)
                    r.update(choose=False, chosen=ch)
                    out = state.write_view("ucsf", tag="autoProcess")
                    rec = AR.save(state.expdir, False, r, p, output=out)
                    state._auto_pending = None
                    return self._send(200, dict(r, ok=True, params=p, output=out, record=rec))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/process":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    p = merged(body.get("params"))
                    if "display" not in (body.get("params") or {}):         # a page without a 2D view open: the saved display of the job stays, not the defaults
                        sd = saved_display(state)
                        if sd:
                            p["display"] = sd
                    auto = body.get("autosave", True)
                    state.params = p

                    def _done(meta):
                        if auto:
                            meta["autosaved"] = state.autosave2d()
                        return self._send(200, meta)
                    if state.series_kind == "planes":
                        from .pipeline import process_planes
                        res = process_planes(state.expdir, dict(p, series=dict(n=state.nplanes, layout=state.series_layout_)))
                        state.ipap_set = dict(res)
                        state.view_comp = res[0][0]
                        meta = state.set_view(res[0][1], params=p)
                        meta["delay_note"] = series_delay_note(state.expdir, state.nplanes)
                        return _done(meta)
                    if state.ipap and state.series_kind == "noe":
                        from .pipeline import process_noe
                        r = process_noe(state.expdir, p)
                        state.ipap_set = dict(NOE=r["noe"], REF=r["ref"])
                        state.view_comp = "NOE"
                        meta = state.set_view(r["noe"], params=p)
                        sat_txt = {"user": "set by you", "data": f"from the data: {100 * (r['frac'] if r['sat'] == 'odd' else 1 - r['frac']):.0f}% of {r['peaks']} strong peaks are lower in the saturated class",
                                   "prior": "not enough evidence in the data; default: the even FIDs are the reference"}[r["basis"]]
                        meta["noe_note"] = (f"saturated = {r['sat']} FIDs ({sat_txt}); median NOE / reference ratio {r['ratio']:.2f} over {r['peaks']} peaks"
                                            + ("; a ratio above 1 is unphysical for backbone amides: check the setting 'saturated FIDs'" if r["ratio"] > 1.0 else "")
                                            ) if r["ratio"] else f"saturated = {r['sat']} FIDs ({sat_txt}); too few peaks to check the NOE ratio"
                        return _done(meta)
                    if state.ipap:
                        from .pipeline import process_ipap
                        r = process_ipap(state.expdir, p)
                        state.ipap_set = dict(IP=r["ip"], AP=r["ap"], up=r["up"], down=r["down"])
                        state.view_comp = "IP"
                        return _done(state.set_view(r["ip"], params=p))
                    if state.is3d:                               # the plane being phased, not the experiment on disk
                        from .pipeline import process_spec
                        state.plane_params[state.plane] = p
                        return self._send(200, state.set_view(process_spec(state.spec, p), params=p))      # a plane of a 3D: nothing is saved by itself
                    spec = process(state.expdir, p)
                    return _done(state.set_view(spec, params=p))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/open":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    target = os.path.realpath(json.loads(self.rfile.read(n) or b"{}")["path"])
                    if not state.allow_browse:
                        raise PermissionError("opening files is disabled when serving on a non-local address")
                    if is_bruker(target):
                        state.load_experiment(target)
                        return self._send(200, dict(kind="bruker", name=state.name))
                    if target.lower().endswith(".ucsf") and os.path.isfile(target):
                        meta = state.open_ucsf(target)
                        return self._send(200, dict(kind="ucsf", name=meta["name"]))
                    raise ValueError("not a .ucsf file or a Bruker experiment folder")
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/fit":
                try:
                    from . import analysis as an
                    n = int(self.headers.get("Content-Length", 0))
                    b = json.loads(self.rfile.read(n) or b"{}")
                    num = lambda v: [np.nan if t is None else float(t) for t in v]
                    kind = b.get("kind")
                    if kind == "kd":
                        r = an.fit_kd(num(b["P"]), num(b["L"]), num(b["y"]), b.get("sigma"))
                    elif kind == "kd_shifts":
                        r = an.fit_kd_shifts(num(b["P"]), num(b["L"]), [num(y) for y in b["series"]], b.get("weights"))
                    elif kind == "kd_global":
                        r = an.fit_kd_global(num(b["P"]), num(b["L"]), [num(y) for y in b["ys"]], b.get("sigma"))
                    elif kind == "relax":
                        r = an.fit_relax(num(b["t"]), num(b["y"]), b.get("sigma"), b.get("model", "exp"), b.get("errors") or "covariance")
                    elif kind in ("batch_kd", "batch_relax"):
                        r = dict(results=an.fit_batch(kind[6:], b))
                    else:
                        raise ValueError("unknown fit kind")
                    return self._send(200, r)
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/assign/save":
                try:
                    from .assign import save_assignments
                    n = int(self.headers.get("Content-Length", 0))
                    b = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse or not state.project:
                        raise PermissionError("assignments need a local project folder")
                    dest = save_assignments(state.project, os.path.expanduser(b["spectrum"]), b["peaks"])
                    return self._send(200, dict(ok=True, output=dest, n=len(b["peaks"])))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/peaklist/parse":
                try:
                    from .peaklist import parse_peaklist
                    n = int(self.headers.get("Content-Length", 0))
                    b = json.loads(self.rfile.read(n) or b"{}")
                    peaks = parse_peaklist(str(b.get("text", "")))
                    if not peaks:
                        raise ValueError("no peaks found in this file (expected a Sparky / POKY .list or a CSV / TSV with w1 / w2 or 15N / 1H columns)")
                    return self._send(200, dict(peaks=peaks, name=str(b.get("name", ""))))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/peakshift":
                try:
                    from .ucsf import read_ucsf
                    from . import analysis as an
                    n = int(self.headers.get("Content-Length", 0))
                    b = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse:
                        raise PermissionError("needs a local server")
                    kw = {k: float(b[k]) for k in ("tol_h", "tol_n", "max_h", "max_n", "thr") if k in b}
                    if b.get("view"):                                          # the spectrum shown in the 2D view (also when it is not saved)
                        from .core import Axis, Spectrum
                        v = state.view
                        if not v:
                            raise ValueError("no spectrum in the 2D view")
                        m = v["meta"]
                        arr = np.frombuffer(v["raw"], dtype="<f4").reshape(m["rows"], m["cols"]).astype(np.float32)
                        axes = [Axis(label=a["label"], n=n, sw_hz=a["dppm"] * a["sf"] * n, obs_mhz=a["sf"], car_ppm=a["hi"] - a["dppm"] * n / 2.0, td=n,
                                     domain="freq", hi_ppm=a["hi"], dppm=a["dppm"]) for a, n in ((m["row"], m["rows"]), (m["col"], m["cols"]))]
                        spec = Spectrum(np.ascontiguousarray(arr), axes)
                    else:
                        spec = read_ucsf(os.path.realpath(os.path.expanduser(b["path"])))
                    return self._send(200, an.estimate_list_shift(spec, b["peaks"], **kw))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/ipap/lists":
                try:
                    from . import ipaplists
                    n = int(self.headers.get("Content-Length", 0))
                    b = json.loads(self.rfile.read(n) or b"{}")
                    ed = _peak_job_dir(state, b.get("job"))
                    files = ipaplists.save(ed, b.get("meta"), b.get("up"), b.get("down"))
                    return self._send(200, dict(ok=True, files=files))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/noe_guess":
                try:
                    from .ucsf import read_ucsf
                    from . import analysis as an
                    n = int(self.headers.get("Content-Length", 0))
                    b = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse:
                        raise PermissionError("needs a local server")
                    pa, pb = (os.path.realpath(os.path.expanduser(b[k])) for k in ("a", "b"))
                    return self._send(200, an.guess_noe_roles(read_ucsf(pa), read_ucsf(pb), pa, pb))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/noe":
                try:
                    from .ucsf import read_ucsf
                    from .peaklist import read_peaklist
                    from . import analysis as an
                    n = int(self.headers.get("Content-Length", 0))
                    b = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse:
                        raise PermissionError("needs a local server")
                    rp = lambda k: os.path.realpath(os.path.expanduser(b[k]))
                    peaks = b.get("peaks")
                    if peaks is None:
                        peaks = read_peaklist(rp("peaklist"))
                    rows, summary = an.noe_ratio(read_ucsf(rp("ref")), read_ucsf(rp("noe")), peaks, float(b.get("r1", 0.3)), float(b.get("r2", 0.03)))
                    return self._send(200, dict(rows=rows, summary=summary))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/process1d", "/api/save_1d"):
                try:
                    from .pipeline import process_1d
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    p = merged(body.get("params"))
                    r = process_1d(state.spec, p)
                    if path == "/api/process1d":
                        y = r.data
                        sc = float(np.abs(y).max()) or 1.0
                        return self._send(200, dict(name=state.name, label=r.x.label, ppm=[round(float(v), 5) for v in r.x.ppm_scale()],
                                                    y=[round(float(v), 6) for v in y / sc], scale=sc))
                    from .pipeline import write_1d_text
                    out = body.get("output") or paths.oned_path(state.expdir)
                    npts = write_1d_text(out, r, state.expdir)
                    write_params_txt(params_path(state.expdir), p, source=state.expdir)
                    return self._send(200, dict(ok=True, output=out, params=params_path(state.expdir), points=int(npts)))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/series":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    b = json.loads(self.rfile.read(n) or b"{}")
                    return self._send(200, state.set_series(b.get("n", 1), b.get("layout", 1)))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path.startswith("/api/projects/"):                                     # the person's projects (projects.py): create, register, open, add folders, forget, rename
                try:
                    from . import projects
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse:
                        raise PermissionError("projects can only be managed when the server runs on this computer")
                    act = path.rsplit("/", 1)[-1]
                    if act == "create":
                        e = projects.create(str(body.get("location") or ""), str(body.get("name") or ""), body.get("members") or [], body.get("settings") or None)
                        state.go_home(e["path"]); projects.touch(e["path"])
                        return self._send(200, e)
                    if act in ("register", "open"):                                  # a moved project is relinked first (projmove)
                        from . import projmove
                        pth = str(body.get("path") or "")
                        mv = projmove.auto_relink(pth) if os.path.isdir(pth) else None
                        if mv and mv.get("needs_folders"):                              # a data folder moved: the person gives its place or removes it
                            if act == "register":
                                projects.register(pth, body.get("name") or None)
                            return self._send(200, dict(needs_folders=True, check=mv))
                        if act == "register":
                            e = projects.register(pth, body.get("name") or None)
                            state.go_home(e["path"]); projects.touch(e["path"])
                            return self._send(200, dict(e, relinked=mv))
                        r = state.go_home(pth)
                        projects.touch(state.project)
                        return self._send(200, dict(r, relinked=mv))
                    if act in ("check", "relink", "remove_member", "export_survey", "export", "export_status", "import"):     # move a project
                        from . import projmove
                        pth = str(body.get("path") or state.project or "")
                        if act == "check":
                            return self._send(200, projmove.check(pth))
                        if act == "relink":
                            return self._send(200, projmove.relink(pth, {int(k): v for k, v in (body.get("folders") or {}).items()}))
                        if act == "remove_member":
                            return self._send(200, projmove.remove_member(pth, int(body.get("index") or 0)))
                        if act == "export_survey":
                            return self._send(200, projmove.survey(pth))
                        if act == "export":
                            return self._send(200, projmove.export(pth, body.get("folder") or None, bool(body.get("raw", True))))
                        if act == "export_status":
                            return self._send(200, projmove.status(str(body.get("id") or "")))
                        r = projmove.import_archive(str(body.get("archive") or ""), str(body.get("parent") or ""))
                        projects.register(r["project"])
                        return self._send(200, r)
                    if act == "add":
                        return self._send(200, projects.add_folders(state.project, body.get("members") or []))
                    if act in ("new_experiments", "ignore"):                        # new experiments in the data folders of the open project
                        from . import multiproject
                        if not state.project:
                            return self._send(200, dict(experiments=[]))
                        if act == "ignore":
                            return self._send(200, multiproject.ignore(state.project, body.get("keys") or []))
                        return self._send(200, dict(experiments=multiproject.new_experiments(state.project)))
                    if act == "forget":
                        projects.forget(str(body.get("path") or ""))
                        return self._send(200, dict(ok=True))
                    if act == "delete_survey":                                         # what deleting a project with its files would remove
                        return self._send(200, projects.delete_survey(str(body.get("path") or "")))
                    if act == "delete":                                                # delete a project: from the list only, or with its files (never raw data)
                        return self._send(200, projects.delete(str(body.get("path") or ""), str(body.get("mode") or "list"), str(body.get("confirm") or ""),
                                                               state.project if state.mode != "home" else None))
                    if act == "printjobs":                                              # the figure dialog's print jobs (format, width, height, 2D view range)
                        if not (state.project or state.expdir):
                            raise ValueError("no project is open")
                        return self._send(200, dict(jobs=projects.set_print_jobs(state.project or state.expdir, body.get("jobs") or [])))
                    if act == "settings":
                        if not state.project:
                            raise ValueError("no project is open")
                        return self._send(200, projects.set_settings(state.project, body.get("sequence"), body.get("first"), body.get("template"), body.get("template_chain")))
                    if act == "rename":
                        return self._send(200, projects.rename(str(body.get("path") or state.project), str(body.get("name") or "")))
                    raise ValueError("unknown action " + act)
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/mkdir":                   # the folder chooser: a new folder (where a project is kept)
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse:
                        raise PermissionError("folders can only be made when the server runs on this computer")
                    from . import projects
                    parent = os.path.realpath(os.path.expanduser(str(body.get("parent") or "")))
                    if not os.path.isdir(parent):
                        raise ValueError("no such folder: %s" % parent)
                    if os.path.exists(os.path.join(parent, "acqus")) or os.path.exists(os.path.join(parent, "fid")) or os.path.exists(os.path.join(parent, "ser")):
                        raise ValueError("%s is a Bruker experiment: make the folder somewhere else" % parent)
                    new = os.path.join(parent, projects.safe_name(str(body.get("name") or "")))
                    if os.path.exists(new):
                        raise ValueError("%s exists already" % new)
                    os.mkdir(new)
                    return self._send(200, dict(path=new))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/programs", "/api/poky/open"):                   # choose an external program; open the POKY export in POKY
                try:
                    from . import programs
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse:
                        raise PermissionError("programs can only be set when the server runs on this computer")
                    if path == "/api/programs":
                        return self._send(200, programs.choose(str(body.get("key") or ""), str(body.get("path") or "")))
                    if not state.project:
                        raise ValueError("no project is open")
                    out = os.path.join(state.project, "poky")
                    pfile = os.path.join(out, os.path.basename(str(body.get("file") or "")))
                    if not os.path.isfile(pfile) or os.path.dirname(os.path.realpath(pfile)) != os.path.realpath(out):
                        raise ValueError("no such file in poky/: %s" % body.get("file"))
                    return self._send(200, dict(started=programs.open_in_poky(pfile), file=pfile))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/poky/export", "/api/project/scan"):     # POKY export; what a data folder holds (the folder chooser of a project)
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if path == "/api/poky/export":
                        from . import pokyexport
                        if not state.project or not os.path.isdir(state.project):
                            raise ValueError("no project is open")
                        return self._send(200, pokyexport.export(state.project, body.get("jobs") or None, bool(body.get("proj")), body.get("name") or None))
                    if not state.allow_browse:
                        raise PermissionError("folders cannot be chosen when serving on a non-local address")
                    from . import multiproject
                    return self._send(200, multiproject.scan(str(body.get("folder") or "")))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/home":
                try:
                    if not state.allow_browse:
                        raise PermissionError("choosing the home folder is disabled when serving on a non-local address")
                    n = int(self.headers.get("Content-Length", 0))
                    return self._send(200, state.go_home(json.loads(self.rfile.read(n) or b"{}")["path"]))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path.startswith("/api/results/"):
                try:
                    from . import analyses, assign
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.project or state.mode != "phase":
                        raise ValueError("no project is open")
                    if path == "/api/results/suggest":             # the name proposed for the column: the analysis knows what the spectra are
                        name, note = analyses.suggest(body.get("analysis") or "", body.get("request") or {})
                        return self._send(200, dict(name=name, note=note))
                    if path == "/api/results/export":
                        tol = (float(body.get("tol_h") or results.TOL[0]), float(body.get("tol_n") or results.TOL[1]))
                        fmt = body.get("format") or "wide"
                        m = results.pool(state.project, tol)
                        return self._send(200, dict(text=results.to_csv(m, fmt), filename=f"{os.path.basename(state.project.rstrip('/'))}-results-{fmt}.csv"))
                    ed = _peak_job_dir(state, body.get("job"))                # the experiment whose results these are
                    t = results.load(ed)
                    if path == "/api/results/add":
                        mod = analyses.get(body.get("analysis") or "")
                        pt_, _ = peaks_for(state, ed)
                        req = body.get("request") or {}
                        for k in ("reference", "experimental", "spectrum", "up", "down"):
                            if req.get(k) and not assign.under(state.project, req[k]):
                                raise ValueError("that spectrum is not in the project")
                        src = {k: os.path.basename(str(v)) for k, v in req.items() if v and k in ("reference", "experimental", "spectrum", "up", "down")}
                        try:
                            col = results.add_column(t, body.get("name"), pt_, body.get("values") or [], analysis=mod["id"], unit=body.get("unit", ""), source=src,
                                                     model=body.get("model", ""), output=body.get("output", ""), replace=bool(body.get("replace")))
                        except results.Exists as e:
                            return self._send(200, dict(exists=True, message=str(e)))
                        results.save(ed, t)
                        return self._send(200, dict(exists=False, column=col, n=col["n"], path=results.path(ed), job=os.path.basename(ed.rstrip("/"))))
                    if path == "/api/results/delete":
                        if not results.delete_column(t, body.get("id")):
                            raise ValueError("no such result")
                        results.save(ed, t)
                        return self._send(200, dict(ok=True))
                    if path == "/api/results/rename":
                        try:
                            col = results.rename_column(t, body.get("id"), body.get("name"))
                        except results.Exists as e:
                            return self._send(200, dict(exists=True, message=str(e)))
                        results.save(ed, t)
                        return self._send(200, dict(exists=False, column=col))
                    raise ValueError("unknown request")
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/autonoe/run", "/api/autonoe/setup", "/api/autonoe/writeback"):
                from .autonoe import service as ano
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    fn = ano.run if path.endswith("run") else ano.writeback if path.endswith("writeback") else ano.save_setup
                    return self._send(200, fn(state.project, body))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/autoassign/run", "/api/autoassign/setup", "/api/autoassign/writeback", "/api/autoassign/fold", "/api/autoassign/reference", "/api/autoassign/noematch_check"):
                from .autoassign import service as aas
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    fn = aas.run if path.endswith("run") else aas.writeback if path.endswith("writeback") else aas.fold_decision if path.endswith("fold") else aas.reference_apply if path.endswith("reference") else aas.noematch_check if path.endswith("noematch_check") else aas.save_setup
                    return self._send(200, fn(state.project, body))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/rdc/fetch":
                from .rdc import service as rs
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    return self._send(200, rs.fetch(body.get("code")))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/rdc/run":
                from .rdc import service as rs
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    return self._send(200, rs.run(state.project, body))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/autopilot/start", "/api/autopilot/confirm", "/api/autopilot/resume", "/api/autopilot/stop", "/api/autopilot/writeback", "/api/autopilot/choose"):      # autoPilot
                from .autopilot import service as aps
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    what = path.rsplit("/", 1)[1]
                    if what == "start":
                        return self._send(200, aps.start(state.project, body))
                    if what == "confirm":
                        return self._send(200, aps.confirm(state.project, body.get("run"), body))
                    if what == "resume":
                        return self._send(200, aps.resume(state.project, body.get("run"), body.get("mode") or "retry"))
                    if what == "choose":                                       # the A / B sign of a held spectrum
                        return self._send(200, aps.choose_sign(state.project, body.get("run"), body.get("job"), body.get("choice")))
                    if what == "writeback":
                        return self._send(200, aps.writeback(state.project, body.get("run"), body.get("action") or ""))
                    return self._send(200, aps.stop(state.project, body.get("run")))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/rx/start", "/api/rx/stop", "/api/rx/save"):      # autoRelax (relaxauto.py)
                from . import relaxauto as RXA
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if path.endswith("stop"):
                        RXA.stop(str(body.get("id") or ""))
                        return self._send(200, dict(ok=True))
                    if not state.allow_browse or not state.project:
                        raise PermissionError("autoRelax needs a local project folder")
                    if path.endswith("save"):
                        return self._send(200, RXA.save_run(state.project, body.get("result") or {}))
                    sel = {k: (str(body[k]) if body.get(k) else None) for k in ("r1", "r2", "noe")}
                    jid = RXA.start(state.project, sel=sel, ref=str(body.get("ref") or "") or None, reprocess=bool(body.get("reprocess", False)))
                    return self._send(200, dict(id=jid))
                except Exception as e:
                    return self._send(400, dict(error="%s: %s" % (type(e).__name__, e)))
            if path in ("/api/csp/start", "/api/csp/stop"):                   # autoCSP-Kd (cspauto.py)
                from . import cspauto as CSA
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if path.endswith("stop"):
                        CSA.stop(str(body.get("id") or ""))
                        return self._send(200, dict(ok=True))
                    if not state.allow_browse or not state.project:
                        raise PermissionError("autoCSP-Kd needs a local project folder")
                    ser = [dict(job=str(x["job"]), L=float(x["L"])) for x in body.get("series") or [] if x.get("job") and x.get("L") is not None and str(x.get("L")) != ""]
                    jid = CSA.start(state.project, series=ser, P_uM=float(body.get("P") or 0), ref=str(body.get("ref") or ""), alpha=float(body.get("alpha") or CSA.ALPHA),
                                    reprocess=bool(body.get("reprocess", False)))
                    return self._send(200, dict(id=jid))
                except Exception as e:
                    return self._send(400, dict(error="%s: %s" % (type(e).__name__, e)))
            if path == "/api/mf/start":                                        # Analysis > ModelFree (mfpage.py)
                from . import mfpage as MFP
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if not state.allow_browse or not state.project:
                        raise PermissionError("ModelFree needs a local project folder")
                    jid = MFP.start(state.project, sources=list(body.get("sources") or []), runs=list(body.get("runs") or []), structure=str(body.get("structure") or ""),
                                    chain=str(body.get("chain") or ""), tensor=str(body.get("tensor") or "auto"), csa_ppm=float(body.get("csa_ppm", -172.0)),
                                    r_nh_A=float(body.get("r_nh_A", 1.02)), mc=int(body.get("mc", MFP.MF.MC_N)))
                    return self._send(200, dict(id=jid))
                except Exception as e:
                    return self._send(400, dict(error="%s: %s" % (type(e).__name__, e)))
            if path in ("/api/mf/import", "/api/mf/delete"):                  # ModelFree data: a table or a BMRB entry into the project; delete an import
                from . import mfpage as MFP
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if not state.allow_browse or not state.project:
                        raise PermissionError("ModelFree needs a local project folder")
                    if path.endswith("delete"):
                        MFP.delete_import(state.project, str(body.get("id") or ""))
                        return self._send(200, dict(ok=True))
                    if body.get("kind") == "bmrb":
                        return self._send(200, MFP.import_bmrb(state.project, entry=str(body.get("entry") or ""), text=str(body.get("text") or ""), choose=body.get("choose") or {}))
                    fld_ = body.get("field")
                    tk_ = body.get("temp_K")
                    return self._send(200, MFP.import_table(state.project, str(body.get("text") or ""), str(body.get("name") or "table"),
                                                            float(fld_) if fld_ not in (None, "") else None, float(tk_) if tk_ not in (None, "") else None))
                except Exception as e:
                    return self._send(400, dict(error="%s: %s" % (type(e).__name__, e)))
            if path in ("/api/tc/start", "/api/tc/stop", "/api/tc/sequence"):      # temperature coefficients (tempcoef.py)
                from . import tempcoef as TC
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if path.endswith("stop"):
                        TC.stop(str(body.get("id") or ""))
                        return self._send(200, dict(ok=True))
                    if not state.allow_browse or not state.project:
                        raise PermissionError("the temperature analysis needs a local project folder")
                    if path.endswith("sequence"):
                        return self._send(200, TC.save_sequence(state.project, str(body.get("run") or ""), body.get("sequence") or "", int(body.get("seq_first") or 1)))
                    alist = (str(body.get("list_name") or "list"), str(body["list_text"])) if body.get("list_text") else None
                    if not alist and body.get("list_job"):                         # the peak table of a job of the project as the list
                        from .hdx import job_list
                        alist = job_list(state.project, body["list_job"])
                    jid = TC.start(state.project, jobs_sel=[str(x) for x in body.get("jobs") or []], ref_job=str(body.get("ref") or "") or None,
                                   sources={str(k): str(v) for k, v in (body.get("sources") or {}).items()},
                                   assign_list=alist,
                                   list_mode="labels" if body.get("list_mode") == "labels" else "peaks", sequence=body.get("sequence") or None,
                                   seq_first=int(body.get("seq_first") or 1), save_spectra=bool(body.get("save_spectra", False)), calibrate=bool(body.get("calibrate", True)))
                    return self._send(200, dict(id=jid))
                except Exception as e:
                    return self._send(400, dict(error="%s: %s" % (type(e).__name__, e)))
            if path == "/api/hdx/pf":                                             # protection factors of a saved HDX run
                from . import hdx as HDX
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if not state.allow_browse or not state.project:
                        raise PermissionError("HDX needs a local project folder")
                    res = HDX.save_pf(state.project, str(body.get("run") or ""), body.get("sequence") or "", int(body.get("seq_first") or 1),
                                      float(body["ph"]) if body.get("ph") not in (None, "") else None)
                    return self._send(200, res)
                except Exception as e:
                    return self._send(400, dict(error="%s: %s" % (type(e).__name__, e)))
            if path in ("/api/hdx/start", "/api/hdx/stop"):                     # HDX (hdx.py)
                from . import hdx as HDX
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if path.endswith("stop"):
                        HDX.stop(str(body.get("id") or ""))
                        return self._send(200, dict(ok=True))
                    if not state.allow_browse or not state.project:
                        raise PermissionError("HDX needs a local project folder")
                    ref = body.get("ref", "auto")
                    jid = HDX.start(state.project, first=str(body.get("first") or ""), last=body.get("last") or None, ref=None if ref in ("none", "", None) else str(ref),
                                    timing=str(body.get("timing") or "mid"), dead_min=float(body.get("dead_min") or 0.0), save_spectra=bool(body.get("save_spectra", True)),
                                    assign_list=((str(body.get("list_name") or "list"), str(body["list_text"])) if body.get("list_text") else
                                                 (HDX.job_list(state.project, body["list_job"]) if body.get("list_job") else (str(body.get("assign_list") or "").strip() or None))),
                                    list_mode="labels" if body.get("list_mode") == "labels" else "peaks", sequence=body.get("sequence") or None,
                                    seq_first=int(body.get("seq_first") or 1), ph=float(body["ph"]) if body.get("ph") not in (None, "") else None)
                    return self._send(200, dict(id=jid))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/quality/start":
                from .quality import service as qs
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    return self._send(200, qs.start(state.project, body))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/structure/calc3d/deposit":                      # Table 1 and the deposition files of a run (docs/DEPOSITION.md)
                from .structure.calc3d import service as c3d
                from .deposit import package as dep
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    st_ = c3d.status(state.project, body.get("run")) or {}
                    if not st_.get("run"):
                        raise ValueError("there is no run")
                    r_ = dep.build(os.path.join(c3d.root(state.project), st_["run"]), min_p=float(body.get("min_p", 0.8)))
                    return self._send(200, dict(r_, run=st_["run"]))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/structure/calc3d/stereo_apply":                 # the user confirmed the stereospecific decisions of a run
                from .structure.calc3d import service as c3d
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    return self._send(200, c3d.stereo_apply(state.project, body.get("run"), bool(body.get("relabel", True))))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/xplor5c/start", "/api/xplor5c/stop"):                # method 5c
                try:
                    from .structure.xplor5c import service as x5
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if not state.project:
                        raise ValueError("no project is open")
                    return self._send(200, x5.start(state.project, body) if path.endswith("start") else x5.stop(state.project, body.get("run")))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/structure/calc3d/start", "/api/structure/calc3d/stop"):
                from .structure.calc3d import service as c3d
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    return self._send(200, c3d.start(state.project, body) if path.endswith("start") else c3d.stop(state.project, bool(body.get("force"))))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/structure/s2cs/inspect", "/api/structure/s2cs/run"):
                from .structure import s2cs_service as s2c
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if path.endswith("inspect"):
                        st = body.get("structure") or {}
                        return self._send(200, s2c.inspect(st.get("text") or "", st.get("name") or ""))
                    return self._send(200, s2c.run(state.project, body))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/structure/cnnshift/run", "/api/structure/cnnshift/talostab"):
                from .structure import service as csn
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if path.endswith("talostab"):
                        return self._send(200, csn.talos_tab(body))
                    return self._send(200, csn.start(state.project, body, allow_path=bool(state.allow_browse)))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/strippick/run", "/api/strippick/save", "/api/strippick/strip"):
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    return self._send(200, strippick_api(state, path, body))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/peaks3d/pick", "/api/peaks3d/edit", "/api/peaks3d/fit"):
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    return self._send(200, {"/api/peaks3d/pick": peaks3d_pick, "/api/peaks3d/edit": peaks3d_edit, "/api/peaks3d/fit": peaks3d_fit}[path](state, body))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/peaks/save", "/api/peaks/import", "/api/peaks/export", "/api/peaks/convert", "/api/peaks/from_analysis", "/api/peaks/label", "/api/peaks/edit", "/api/peaks/optimize", "/api/peaks/pick", "/api/peaks/fit", "/api/peaks/place", "/api/peaks/series_fit", "/api/peaks/list", "/api/peaks/heights", "/api/peaks/delete", "/api/peaks/sequence", "/api/peaks/clear"):
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    ed = _peak_job_dir(state, body.get("job"))                  # the experiment whose table this is: the open one, or the one the analysis list belongs to
                    fmts = peakio.FORMATS
                    if path == "/api/peaks/convert":                 # a file in one format to another; the table of the job is not touched
                        out, w, src = peakio.convert(body.get("text", ""), body.get("from") or None, body["to"], body.get("dims") or (_peak_dims(state) if ed else None), body.get("name", ""))
                        base = os.path.splitext(os.path.basename(body.get("name") or "peaks"))[0] or "peaks"
                        return self._send(200, dict(text=out, filename=base + fmts[body["to"]]["ext"], warnings=w, source_format=src))
                    if state.mode != "phase" or not ed or not is_bruker(ed):
                        raise ValueError("open a Bruker experiment first")
                    job = os.path.basename(ed.rstrip("/"))
                    if path == "/api/peaks/save":
                        t = body["table"]
                        bad = peaktable.validate(t)
                        if bad:
                            raise ValueError("; ".join(bad[:3]))
                        return self._send(200, dict(path=peaktable.save(ed, t), table=t))
                    if path == "/api/peaks/edit":               # height, volume, line width (Hz) and notes of one peak, as typed
                        t, _ = peaks_for(state, ed)
                        q = peaktable.edit_peak(t, body["id"], body.get("fields") or {})
                        peaktable.save(ed, t)
                        return self._send(200, dict(peak=q))
                    if path == "/api/peaks/heights":            # height, volume and / or line widths read from this experiment's processed 2D at the peak positions, on request
                        from .ucsf import read_ucsf
                        from . import analysis
                        what = [w for w in (body.get("what") or ["height"]) if w in ("height", "volume", "lw")]
                        if not what:
                            raise ValueError("what: height, volume or lw")
                        t, _ = peaks_for(state, ed)
                        up = _peak_spectrum(state, ed, body.get("spectrum"))
                        if not up:
                            raise ValueError("no processed 2D spectrum for job %s (process it first, or select its spectra in the Data analysis page)" % os.path.basename(ed.rstrip("/")))
                        axes = [d.get("axis") for d in t["dims"]]
                        sel = set(body["ids"]) if body.get("ids") is not None else None          # only the peaks that are ticked
                        todo = [q for q in t["peaks"] if sel is None or q["id"] in sel]
                        res = analysis.read_peak_heights(read_ucsf(up), [[x["ppm"] for x in q["pos"]] for q in todo], axes, with_lw="lw" in what or "volume" in what,
                                                         with_volume="volume" in what)
                        over = bool(body.get("overwrite"))
                        got, kept, outside, edge, nolw = {w: 0 for w in what}, {w: 0 for w in what}, [], [], []
                        for q, r in zip(todo, res):
                            if r["height"] is None:
                                outside.append(q["id"])
                                continue
                            if "height" in what:
                                if q.get("height") is not None and not over:
                                    kept["height"] += 1
                                else:
                                    q["height"], q["height_err"], q["height_source"] = r["height"], r["height_err"], "spectrum " + os.path.basename(up)
                                    got["height"] += 1
                            if "volume" in what and r.get("volume") is not None:
                                if q.get("volume") is not None and not over:
                                    kept["volume"] += 1
                                else:
                                    q["volume"], q["volume_err"] = r["volume"], None
                                    got["volume"] += 1
                            if "lw" in what:
                                if r["lw_hz"] and any(w is not None for w in r["lw_hz"]):
                                    for i, w in enumerate(r["lw_hz"]):
                                        if w is None:
                                            continue
                                        if q["pos"][i].get("lw_hz") is not None and not over:
                                            kept["lw"] += 1
                                        else:
                                            q["pos"][i]["lw_hz"] = w
                                            got["lw"] += 1
                                else:
                                    nolw.append(q["id"])
                            if r["edge"]:
                                edge.append(q["id"])
                        peaktable.save(ed, t)
                        return self._send(200, dict(table=t, read=got, kept=kept, outside=outside, edge=edge, nolw=nolw, file=os.path.basename(up)))
                    if path == "/api/peaks/pick":               # automatic peak picking of this experiment's processed 2D (picking.py); the new peaks are added to the table
                        from .ucsf import read_ucsf
                        from . import picking
                        t, _ = peaks_for(state, ed)
                        up = _peak_spectrum(state, ed, body.get("spectrum"))
                        if not up:
                            raise ValueError("no processed 2D spectrum for job %s (process it first, or select its spectra in the Data analysis page)" % os.path.basename(ed.rstrip("/")))
                        spec = read_ucsf(up)
                        if spec.data.ndim != 2:
                            raise ValueError("automatic picking is for 2D spectra")
                        labs = [a.label for a in spec.axes]
                        names = [d.get("axis") for d in t["dims"]]
                        if len(names) != 2 or any(n not in labs for n in names):
                            raise ValueError("the table has the dimensions %s, the spectrum %s" % (", ".join(map(str, names)), ", ".join(labs)))
                        order = [labs.index(n) for n in names]
                        if body.get("suggest"):                          # the contrast by sign decoys (autopick.py) when the strong peaks have one sign, else the page's own rule
                            from . import autopick as AP
                            cand = AP.candidates(spec.data, spec.axes)
                            lvl = body.get("level") if body.get("level") in AP.PICK_LEVELS else "standard"     # strict / standard / weak
                            sd = AP.sign_decoy(cand["height"], cand["con"], AP.PICK_LEVELS[lvl]["few"])
                            return self._send(200, dict(suggest=dict(method="sign decoys", mult=AP.MULT, contrast=round(sd["contrast"], 1), fdr=sd["fdr"], n=sd["n"], sign=sd["sign"]) if sd else None))
                        res = picking.pick(spec.data, spec.axes, mult=float(body.get("mult", 6)), contrast=float(body.get("contrast", 10)),
                                           sign=int(body.get("sign", 0)), drop=float(body.get("drop", 0.8)))
                        tol = [{"1H": 0.02, "15N": 0.2, "13C": 0.2}.get(n, 0.1) for n in names]
                        new = [peaktable.new_peak(0, [pk["pos"][i] for i in order], height=pk["height"], pos_source="picked",
                                                  origin=dict(kind="auto", snr=round(pk["snr"], 1), contrast=round(pk["contrast"], 1))) for pk in res["peaks"]]
                        if body.get("dry"):                                  # only look (the pairing of peaks that moved a lot; the preview of the settings): nothing is saved
                            if body.get("all"):                                  # every candidate down to 3 x noise with its signal-to-noise and contrast, the page applies the thresholds itself
                                res = picking.pick(spec.data, spec.axes, mult=3.0, contrast=0.0, sign=int(body.get("sign", 0)), drop=float(body.get("drop", 0.8)), max_peaks=6000)
                                return self._send(200, dict(peaks=[[pk["pos"][i] for i in order] for pk in res["peaks"]], snr=[round(pk["snr"], 2) for pk in res["peaks"]],
                                                            contrast=[round(pk["contrast"], 2) for pk in res["peaks"]], sigma=res["noise"]["sigma"], sigma_global=res["noise"]["sigma_global"]))
                            return self._send(200, dict(peaks=[[pk["pos"][i] for i in order] for pk in res["peaks"]], found=len(new), sigma=res["noise"]["sigma"]))
                        before = len(t["peaks"])
                        added = peaktable.merge(t, new, "add", origin=None, tol=tol)
                        peaktable.save(ed, t)
                        return self._send(200, dict(table=t, found=len(new), added=added, had=before, sigma=res["noise"]["sigma"], sigma_global=res["noise"]["sigma_global"],
                                                    mult=res["mult"], file=os.path.basename(up)))
                    if path == "/api/peaks/fit":                # joint line shape fit of the peaks (fitting.py): height, volume with errors, line widths; overlapped peaks together
                        import time as _time
                        from .ucsf import read_ucsf
                        from . import fitting, picking
                        t, _ = peaks_for(state, ed)
                        up = _peak_spectrum(state, ed, body.get("spectrum"))
                        if not up:
                            raise ValueError("no processed 2D spectrum for job %s (process it first, or select its spectra in the Data analysis page)" % os.path.basename(ed.rstrip("/")))
                        spec = read_ucsf(up)
                        if spec.data.ndim != 2:
                            raise ValueError("fitting is for 2D spectra")
                        labs = [a.label for a in spec.axes]
                        names = [d.get("axis") for d in t["dims"]]
                        if len(names) != 2 or any(n not in labs for n in names):
                            raise ValueError("the table has the dimensions %s, the spectrum %s" % (", ".join(map(str, names)), ", ".join(labs)))
                        order = [labs.index(n) for n in names]               # table dimension i = spectrum axis order[i]
                        tab_of = {order[i]: i for i in range(2)}             # spectrum axis -> table dimension
                        model = body.get("model", "gaussian")
                        lw = body.get("lw", "free")
                        if model not in fitting.MODELS or lw not in ("free", "group", "fixed"):
                            raise ValueError("model gaussian | lorentzian | pvoigt; lw free | group | fixed")
                        peaks = t["peaks"]
                        if not peaks:
                            raise ValueError("there are no peaks to fit")
                        ax = spec.axes
                        pts = [tuple((ax[k].hi_ppm - pk["pos"][tab_of[k]]["ppm"]) / ax[k].dppm for k in range(2)) for pk in peaks]
                        sel = set(body["ids"]) if body.get("ids") is not None else {pk["id"] for pk in peaks}
                        if not sel:
                            raise ValueError("no peaks to fit: tick the peaks first")
                        t0 = _time.time()
                        state.busy = dict(what="Fitting the line shapes of %d 2D peaks (overlapped peaks are fitted together; a group of more than 100 peaks for the heights only)" % len(pts), t0=t0)
                        try:                                                 # the page shows the seconds so far (/api/busy)
                            sigma = picking.noise_estimate(spec.data)["sigma"]
                            res = fitting.fit(spec.data, pts, noise=sigma, model=model, lw=lw, fixed_pos=bool(body.get("fixed_pos")), errors="mc" if body.get("mc") else "cov",
                                              nmc=int(body.get("mc") or 0))
                        finally:
                            state.busy = None
                        done, bad = 0, []
                        for pk, r in zip(peaks, res):
                            if pk["id"] not in sel:
                                continue
                            if not r.get("ok"):
                                bad.append(pk["id"])
                                continue
                            ppm = [None, None]
                            for k in range(2):
                                i = tab_of[k]
                                ppm[i] = float(ax[k].hi_ppm - r["pos"][k] * ax[k].dppm)
                                pe = r["pos_err"][k]
                                pk["pos"][i]["err"] = None if pe is None else float(pe * ax[k].dppm)
                                pk["pos"][i]["lw_hz"] = float(r["widths"][k] * ax[k].dppm * ax[k].obs_mhz)
                                if body.get("move"):
                                    pk["pos"][i]["ppm"] = ppm[i]
                            if body.get("move"):
                                pk["pos_source"] = "optimized"
                            pk["height"], pk["height_err"] = r["height"], r["height_err"]
                            pk["volume"], pk["volume_err"] = r["volume"], r["volume_err"]
                            pk["fit"] = dict(model=model, lw=lw, group=r["group"], group_size=r["group_size"], heights_only=bool(r.get("heights_only")), rms=round(r["rms"], 2), misfit=round(r["misfit"], 4), at_bound=r["at_bound"],
                                             centre_ppm=ppm, widths_pts=[round(r["widths"][tab_of_k], 3) for tab_of_k in (order[0], order[1])], noise=sigma, spectrum=os.path.basename(up))
                            done += 1
                        peaktable.save(ed, t)
                        mis = [r["misfit"] for pk, r in zip(peaks, res) if pk["id"] in sel and r.get("ok")]
                        return self._send(200, dict(table=t, fitted=done, failed=bad, groups=len({r["group"] for r in res if r.get("ok")}), largest=max([r["group_size"] for r in res if r.get("ok")] or [0]),
                                                    mean_misfit=float(np.mean(mis)) if mis else None, max_misfit=float(np.max(mis)) if mis else None, seconds=round(_time.time() - t0, 1), file=os.path.basename(up), model=model, lw=lw,
                                                    heights_only=sum(1 for pk, r in zip(peaks, res) if pk["id"] in sel and r.get("ok") and r.get("heights_only"))))
                    if path == "/api/peaks/place":              # a peak put (or moved) where the person clicked (the picking page): ``pos`` = {axis: ppm}; ``id`` moves that peak
                        t, _ = peaks_for(state, ed)
                        ppm = [float(body["pos"][d.get("axis")]) for d in t["dims"]]
                        if body.get("id") is not None:
                            q = next((x for x in t["peaks"] if x["id"] == body["id"]), None)
                            if q is None:
                                raise ValueError("no such peak")
                            for i, v in enumerate(ppm):
                                q["pos"][i].update(ppm=v, err=None)
                            q["pos_source"] = "manual"
                            q["height"] = q["height_err"] = q["volume"] = q["volume_err"] = q["fit"] = None          # they belong to the old place
                            pid = q["id"]
                        else:
                            peaktable.merge(t, [peaktable.new_peak(0, ppm, pos_source="manual", origin=dict(kind="manual"))], "add")
                            pid = t["peaks"][-1]["id"]
                        t["updated"] = peaktable.now()
                        peaktable.save(ed, t)
                        return self._send(200, dict(table=t, id=pid))
                    if path == "/api/peaks/series_fit":         # the peaks of the list in every spectrum of a series: the reference fitted, the others by heights (or moved a little); nothing is saved
                        import time as _time
                        from .ucsf import read_ucsf
                        from . import fitting, picking
                        t, _ = peaks_for(state, ed)
                        if not t["peaks"]:
                            raise ValueError("there are no peaks in the list: pick them first")
                        spec_paths = [_peak_spectrum(state, ed, p) for p in (body.get("spectra") or [])]
                        if len(spec_paths) < 2 or any(p is None for p in spec_paths):
                            raise ValueError("a series needs two spectra or more")
                        specs = [read_ucsf(p) for p in spec_paths]
                        labs = [a.label for a in specs[0].axes]
                        if any(sp.data.shape != specs[0].data.shape or [a.label for a in sp.axes] != labs or sp.data.ndim != 2 for sp in specs):
                            raise ValueError("the spectra of a series must be 2D and of the same size (the same processing)")
                        names = [d.get("axis") for d in t["dims"]]
                        if len(names) != 2 or any(n not in labs for n in names):
                            raise ValueError("the table has the dimensions %s, the spectra %s" % (", ".join(map(str, names)), ", ".join(labs)))
                        order = [labs.index(n) for n in names]
                        tab_of = {order[i]: i for i in range(2)}
                        ax = specs[0].axes
                        pts = [tuple((ax[k].hi_ppm - pk["pos"][tab_of[k]]["ppm"]) / ax[k].dppm for k in range(2)) for pk in t["peaks"]]
                        datas = [sp.data for sp in specs]
                        noises = [picking.noise_estimate(d)["sigma"] for d in datas]
                        ref = body.get("ref", "auto")
                        if ref == "auto":                                                   # the spectrum with the strongest peaks (a relaxation series: the shortest delay)
                            def strength(d):
                                return sum(abs(d[min(max(int(round(y)), 0), d.shape[0] - 1), min(max(int(round(x)), 0), d.shape[1] - 1)]) for y, x in pts)
                            ref = int(np.argmax([strength(d) for d in datas]))
                        mode = body.get("mode", "fixed")
                        if mode not in ("fixed", "shift"):
                            raise ValueError("mode: fixed | shift")
                        t0 = _time.time()
                        res = fitting.fit_series(datas, pts, noises, ref=int(ref), model=body.get("model", "gaussian"), mode=mode, lw=body.get("lw", "free"))
                        out = []
                        for i, pk in enumerate(t["peaks"]):
                            items = []
                            for k in range(len(datas)):
                                r = res[k][i]
                                if not r.get("ok"):
                                    items.append(None)
                                    continue
                                ppm = [float(ax[kk].hi_ppm - r["pos"][kk] * ax[kk].dppm) for kk in range(2)]
                                ih = labs.index("1H") if "1H" in labs else 0
                                items.append(dict(h=r["height"], err=r["height_err"], vol=r["volume"], vol_err=r["volume_err"], snr=r.get("snr"), x=ppm[ih], y=ppm[1 - ih]))
                            out.append(dict(id=pk["id"], items=items))
                        return self._send(200, dict(spectra=[os.path.basename(p) for p in spec_paths], ref=int(ref), mode=mode, noise=noises, peaks=out, seconds=round(_time.time() - t0, 1),
                                                    mean_misfit=float(np.mean([r["misfit"] for r in res[int(ref)] if r.get("ok")] or [np.nan])),
                                                    max_misfit=float(np.max([r["misfit"] for r in res[int(ref)] if r.get("ok")] or [np.nan]))))
                    if path == "/api/peaks/optimize":           # the centre of every peak from a lineshape fit around its maximum in this experiment's processed 2D
                        from .ucsf import read_ucsf
                        from . import analysis
                        t, _ = peaks_for(state, ed)
                        up = _peak_spectrum(state, ed, body.get("spectrum"))
                        if not up:
                            raise ValueError("no processed 2D spectrum for job %s (process it first, or select its spectra in the Data analysis page)" % os.path.basename(ed.rstrip("/")))
                        axes = [d.get("axis") for d in t["dims"]]
                        sel = set(body["ids"]) if body.get("ids") is not None else None          # only the peaks that are ticked
                        todo = [q for q in t["peaks"] if sel is None or q["id"] in sel]
                        res = analysis.refine_peak_positions(read_ucsf(up), [[x["ppm"] for x in q["pos"]] for q in todo], axes)
                        moved, failed = [], []
                        for q, r in zip(todo, res):
                            if not r["ok"]:
                                failed.append(dict(id=q["id"], why=r["why"]))
                                continue
                            for i, v in enumerate(r["pos"]):
                                q["pos"][i]["ppm"] = v
                            q["pos_source"] = "optimized"
                            moved.append(r["moved"])
                        peaktable.save(ed, t)
                        mv = np.abs(np.array(moved)) if moved else np.zeros((0, len(axes)))
                        return self._send(200, dict(table=t, moved=len(moved), failed=failed, axes=axes, median=[float(np.median(mv[:, i])) if len(mv) else None for i in range(mv.shape[1])],
                                                    maximum=[float(mv[:, i].max()) if len(mv) else None for i in range(mv.shape[1])], file=os.path.basename(up)))
                    if path == "/api/peaks/list":               # the list of the 2D view / Analysis becomes the peak list: one list, peaks.json
                        from .ucsf import read_ucsf
                        from . import analysis
                        t, _ = peaks_for(state, ed)
                        before = {q["id"] for q in t["peaks"]}
                        ids = peaktable.apply_list(t, body.get("items") or [])
                        new = [q for q in t["peaks"] if q["id"] not in before and q.get("pos_source") != "manual"]
                        up = _peak_spectrum(state, ed, body.get("spectrum"))
                        if new and up:                                       # a peak that was just picked: its position is optimized at once (the fit of Optimize positions)
                            try:
                                res = analysis.refine_peak_positions(read_ucsf(up), [[x["ppm"] for x in q["pos"]] for q in new], [d.get("axis") for d in t["dims"]])
                                for q, r in zip(new, res):
                                    if r["ok"]:
                                        for i, v in enumerate(r["pos"]):
                                            q["pos"][i]["ppm"] = v
                                        q["pos_source"] = "optimized"
                            except Exception:
                                pass                                         # no fit: the peak stays where it was picked (marked picked)
                        peaktable.save(ed, t)
                        by = {q["id"]: q for q in t["peaks"]}
                        ih, inn = peaktable.dim_index(t, "1H"), peaktable.het_index(t)
                        return self._send(200, dict(ids=ids, n=len(t["peaks"]), pos=[[by[i]["pos"][ih]["ppm"], by[i]["pos"][inn]["ppm"]] for i in ids], src=[peaktable.pos_source(by[i]) for i in ids]))
                    if path == "/api/peaks/delete":             # remove peaks by id (there is no spectrum here to pick new ones: delete only)
                        t, _ = peaks_for(state, ed)
                        n = peaktable.delete_peaks(t, body.get("ids") or [])
                        peaktable.save(ed, t)
                        return self._send(200, dict(removed=n, table=t))
                    if path == "/api/peaks/label":              # the label of one peak as typed; the structured assignment is made from it
                        t, _ = peaks_for(state, ed)
                        q = next((x for x in t["peaks"] if x["id"] == body["id"]), None)
                        if q is None:
                            raise ValueError("no such peak")
                        q["assignment"] = peaktable.parse_assignment(body.get("label", ""))
                        peaktable.save(ed, t)
                        return self._send(200, dict(peak=q, table=t))
                    if path == "/api/peaks/sequence":           # one chain from a one-letter sequence (spaces and line breaks are ignored) and the number of its first residue
                        t, _ = peaks_for(state, ed)
                        seq = "".join(c for c in str(body.get("sequence", "")).upper() if c.isalpha())
                        bad = sorted({c for c in seq if c not in peaktable.AA3})
                        if bad:
                            raise ValueError("not one-letter amino acid codes: " + ", ".join(bad))
                        first, chain = int(body.get("first", 1)), (body.get("chain") or "A")[:1].upper()
                        t["sequence"] = [dict(chain=chain, resn=first + i, resname=peaktable.AA3[c]) for i, c in enumerate(seq)] or None
                        peaktable.save(ed, t)
                        return self._send(200, dict(table=t))
                    if path == "/api/peaks/clear":
                        t, _ = peaks_for(state, ed)
                        t["peaks"] = []
                        peaktable.save(ed, t)
                        return self._send(200, dict(table=t))
                    if path == "/api/peaks/export":
                        t = body.get("table") or peaks_for(state, ed)[0]
                        out, w = peakio.write(dict(t, experimental=sampleinfo.values(state.project, ed)), body["format"])     # the sample lines of the BMRB file only
                        return self._send(200, dict(text=out, filename=f"{job}{'-' + ed.list_name if getattr(ed, 'list_name', None) else ''}-peaks{fmts[body['format']]['ext']}", warnings=w))
                    if path == "/api/peaks/from_analysis":
                        jf = paths.job_analysis_path(ed)
                        if not os.path.isfile(jf):
                            raise ValueError("this job has no saved Analysis (use Save analysis in the Analysis tab)")
                        t = peaktable.from_analysis(json.load(open(jf)), _peak_dims(state), job, (exptype.classify(ed) or {}).get("label", ""))
                        peaktable.save(ed, t)
                        return self._send(200, dict(table=t, source="file", warnings=[]))
                    # import: read the file, put its peaks into the table of the job (replace or add), keep the sequence and shifts it brings
                    t, src = peaks_for(state, ed)
                    new, w, fmt = peakio.read(body.get("text", ""), body.get("format") or None, t["dims"], body.get("name", ""), body.get("spectrum"))
                    mode = body.get("mode", "add")
                    n = peaktable.merge(t, new["peaks"], mode, dict(kind="imported", format=fmt, file=body.get("name", ""), date=peaktable.now()), tol=[0.01, 0.1] if mode == "add" else None)
                    if new.get("sequence"):
                        t["sequence"] = new["sequence"]
                    if new.get("shifts"):
                        t["shifts"] = new["shifts"]
                    peaktable.save(ed, t)
                    w.append(f"{n} of {len(new['peaks'])} peaks taken ({fmt}, {mode})")
                    return self._send(200, dict(table=t, source="file", warnings=w, format=fmt))
                except Exception as e:
                    return self._send(400, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/analysis":
                try:
                    if not state.allow_browse or not state.project:
                        raise PermissionError("the Analysis tab needs a local project folder")
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    other = body.pop("_job", None)                  # autoRelax writes the analysis of each job it analysed (not the open one)
                    if other:
                        jd = os.path.join(state.project, os.path.basename(str(other)))
                        if not is_bruker(jd):
                            raise ValueError("no such job: %s" % other)
                        fn = paths.job_analysis_path(jd)
                    else:
                        fn = paths.job_analysis_path(state.expdir) if state.expdir and is_bruker(state.expdir) else analysis_path(state.project)      # one per job
                    os.makedirs(os.path.dirname(fn), exist_ok=True)
                    with open(fn, "w") as fh:
                        json.dump(body, fh, indent=1)
                    return self._send(200, dict(ok=True, output=fn))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/batch/start":
                try:
                    from .batch import start_batch
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse or not state.project:
                        raise PermissionError("batch processing needs a local project folder")
                    targets = [t for t in body.get("targets", []) if is_bruker(os.path.join(state.project, os.path.basename(str(t))))]
                    if not targets:
                        raise ValueError("no experiment selected")
                    jid = start_batch(state.project, targets, params_from_source(state, body), bool(body.get("overwrite")))
                    return self._send(200, dict(id=jid, total=len(targets)))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/batch/cancel":
                try:
                    from .batch import cancel_batch
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    return self._send(200, cancel_batch(str(body.get("id", ""))))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/copy_params":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not state.allow_browse or not state.project:
                        raise PermissionError("copying parameters needs a local project folder")
                    return self._send(200, copy_params(state, body))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path == "/api/save_display":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    raw = self.rfile.read(n) or b"{}"
                    disp = json.loads(raw).get("display") or {}
                    if state.mode != "phase":
                        raise ValueError("display settings are saved per experiment (open an experiment folder)")
                    job = json.loads(raw).get("job")
                    if job is not None and str(job) != os.path.basename(state.expdir.rstrip("/")):
                        return self._send(200, dict(ok=True, skipped="another experiment is open now"))     # a late request of the experiment that was left
                    out = params_path(state.expdir)
                    old = find_saved_params(state.expdir)
                    if old:
                        from .params import read_params
                        p = merged(read_params(old[0]))
                    elif state.view_params is not None:
                        p = merged(state.view_params)
                    else:
                        raise ValueError("no saved parameters yet: use Save parameters first")
                    p["display"] = merged({"display": disp})["display"]
                    write_params_txt(out, p, source=state.expdir)
                    return self._send(200, dict(ok=True, output=out))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path in ("/api/save_ucsf", "/api/save_params"):
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                    out = state.write_view("ucsf" if path == "/api/save_ucsf" else "params", body.get("output"), body.get("display"))
                    return self._send(200, dict(ok=True, output=out))
                except Exception as e:
                    return self._send(500, dict(error=f"{type(e).__name__}: {e}"))
            if path != "/api/save":
                return self._send(404, dict(error="not found"))
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                p = merged(body.get("params"))
                out = body.get("output") or os.path.join(os.getcwd(), state.name + ".ucsf")
                spec = process(state.expdir, p)
                write_ucsf(out, spec, comment=f"Pheasant NMR {__version__}")
                side = os.path.splitext(out)[0] + ".params.txt"
                write_params_txt(side, p, source=state.expdir, output=out)
                state.params = p
                return self._send(200, dict(ok=True, output=out, params_file=side,
                                            shape=list(spec.data.shape)))
            except Exception as e:
                return self._send(500, dict(error=f"{type(e).__name__}: {e}"))

    return H


def serve(expdir, port=8765, params_file=None, open_browser=True, host="127.0.0.1", ucsf=None, require_token=False):
    project = None
    if not expdir and not ucsf:                      # no folder given: the page starts on the Projects screen
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise SystemExit("no folder given: pheasant /path/to/project  (the Projects screen can only be used when the server runs on this computer)")
        print("Pheasant NMR: open the page and choose a project (or start with: pheasant /path/to/project)")
    if expdir and not is_bruker(expdir) and os.path.isdir(expdir):
        # a project folder (experiments 11, 15, ...): start on the first one, list all in the sidebar
        jobs = list_jobs(expdir)
        if not jobs:
            files = [f for f in sorted(os.listdir(expdir)) if f.lower().endswith(".ucsf")]
            if not files:
                raise SystemExit(f"{expdir}: not a Bruker experiment and it contains no experiments or .ucsf files")
            expdir, ucsf = None, os.path.join(expdir, files[0])      # a folder of .ucsf files: start in the viewer on the first one
        else:
            project = os.path.abspath(expdir)
            expdir = os.path.join(project, session.last_job(project) or jobs[0]["name"])        # the job last open in this project, else the first
    state = State(expdir, params_file, ucsf=ucsf)
    peaktable.FRAME = lambda ed: (_axis_shift(state) if state.expdir and os.path.realpath(str(ed)) == os.path.realpath(state.expdir) else None)      # the peaks of the open job follow the axes
    peaktable.ALIGN = lambda ed, axes, pts: (_on_spectrum(state, axes, pts) if state.expdir and os.path.realpath(str(ed)) == os.path.realpath(state.expdir) else None)
    if project:
        state.project = project
    state.remember_session = host in ("127.0.0.1", "localhost", "::1")
    state.remember()
    if state.remember_session and state.project:                # the project of this start goes into the person's list of projects
        try:
            from . import projects
            projects.touch(state.project)
        except Exception:
            pass
    state.allow_browse = host in ("127.0.0.1", "localhost", "::1")
    page = open(os.path.join(os.path.dirname(__file__), "phaser.html"), "rb").read()
    local = host in ("127.0.0.1", "localhost", "::1")
    state.token = secrets.token_urlsafe(24) if (require_token or not local) else None          # beyond this computer a key is always needed
    if not local:
        print("WARNING: the server listens on %s, not only on this computer: everybody who can reach it can use it (and the files of the user running it) unless they have the key below" % host)
    httpd = ThreadingHTTPServer((host, port), make_handler(state, page))
    url = f"http://{host}:{port}/" + (("?token=" + state.token) if state.token else "")
    print(f"Pheasant NMR {state.mode} for {state.name}: {url}   (Ctrl-C to stop)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
