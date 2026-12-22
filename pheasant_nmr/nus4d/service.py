"""What the tab *4D spectra* asks the server: which experiments of the project are 4D, what their parameter files say, whether they are complete, how big things get.

Read-only: nothing is written, nothing is reconstructed here (that is stage 3). Every statement about a convention that is not verified for a real 4D NUS run is returned
as a ``unverified`` entry so that the page can say so.
"""
from __future__ import annotations

import json
import math
import time
import os
from typing import Dict, List, Optional

import glob

import numpy as np

from .. import paths
from ..bruker import read_jcamp
from . import hypercomplex as H
from .schedule import read_nuslist, schedule_hash

FNMODE = {0: "undefined", 1: "QF", 2: "QSEQ", 3: "TPPI", 4: "States", 5: "States-TPPI", 6: "Echo-Antiecho"}
# keys: the nuclei of (acqu2s F3, acqu3s F2, acqu4s F1); the name reads from the first transfer (F1) to the detected pair (F3)
PRESETS = {("15N", "1H", "15N"): "NN", ("15N", "1H", "13C"): "CN", ("13C", "1H", "13C"): "CC", ("13C", "1H", "15N"): "NC"}
PRESET_TEXT = {"NN": "15N / 1H -> 15N / 1H (amide detected)", "CN": "13C / 1H -> 15N / 1H (amide detected)", "NC": "15N / 1H -> 13C / 1H (1H on carbon detected)",
               "CC": "13C / 1H -> 13C / 1H (1H on carbon detected)"}
VERIFIED_MC = ("PH", "PH", "EA")            # the mc line checked on IC68 job 13 (NN): F1 (acqu4s) PH, F2 (acqu3s) PH, F3 (acqu2s) EA
MC_FNMODE = {"PH": (4, 5), "EA": (6,), "QF": (0, 1), "TPPI": (2,), "STATES": (4,), "STATESTPPI": (5,)}


def mc_line(expdir: str, pulprog: str):
    """The quadrature of the indirect dimensions as the pulse program's mc line writes it: [(F1 kind, F2 kind, F3 kind)] with F1 = acqu4s, F2 = acqu3s, F3 = acqu2s
    (TopSpin's names for a 4D); None when the pulse program is not in the experiment (lists/pp/<name> or pulseprogram)."""
    import re
    for f in (os.path.join(expdir, "lists", "pp", pulprog), os.path.join(expdir, "pulseprogram"), os.path.join(expdir, "pulseprogram.precomp")):
        if not os.path.isfile(f):
            continue
        txt = open(f, errors="replace").read()
        m = re.search(r"mc\s+#0[^\n]*\n((?:[ \t]+F\d[A-Z]*\(.*\n?)+)", txt)
        if not m:
            continue
        kinds = dict(re.findall(r"F(\d)([A-Z]+)\(", m.group(1)))
        return tuple(kinds.get(str(k), "?") for k in (1, 2, 3)), os.path.basename(f)
    return None


def _nuc(a: dict) -> str:
    s = str(a.get("NUC1", "")).strip("<> ")
    return s


def _num(a: dict, key: str, default=0.0) -> float:
    try:
        return float(a.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def is_4d(expdir: str) -> bool:
    return os.path.isfile(os.path.join(expdir, "acqu4s")) and os.path.isfile(os.path.join(expdir, "ser"))


def list_experiments(project: str) -> List[Dict]:
    """the 4D experiments directly inside ``project``: job, pulse program, nuclei, whether complete (short)."""
    out = []
    if not project or not os.path.isdir(project):
        return out
    for name in sorted(os.listdir(project), key=paths.job_key):
        d = os.path.join(project, name)
        if name.startswith(".") or not os.path.isdir(d) or not is_4d(d):
            continue
        try:
            i = info(d)
        except Exception as e:                                              # an odd folder: shown, with the reason
            out.append(dict(job=name, error="%s: %s" % (type(e).__name__, e)))
            continue
        out.append(dict(job=name, pulprog=i["pulprog"], nuclei=[x["nucleus"] for x in i["dims"]], preset=i["preset"], complete=i["complete"], nus=i["nus"]["is_nus"],
                        summary=i["summary"]))
    return out


def _dim(a: dict, name: str) -> Dict:
    td, nustd, mode = int(_num(a, "TD")), int(_num(a, "NusTD")), int(_num(a, "FnMODE"))
    sfo = _num(a, "SFO1", 1.0)
    return dict(name=name, nucleus=_nuc(a), fnmode=mode, mode_name=FNMODE.get(mode, "FnMODE %d" % mode), td=td, nustd=nustd, sw_hz=_num(a, "SW_h"), sfo=sfo,
                carrier_ppm=(_num(a, "O1") / sfo if sfo else 0.0), complex_acquired=td // 2, complex_grid=(nustd // 2 if nustd else td // 2))


def _default_h(n):
    from .process import default_h_range
    return default_h_range(n)


def info(expdir: str) -> Dict:
    """the parameters of a 4D experiment, the schedule, the completeness and what is not verified."""
    if not is_4d(expdir):
        raise ValueError("%s is not a 4D experiment (no acqu4s)" % expdir)
    a1 = read_jcamp(os.path.join(expdir, "acqus"))
    dims = [_dim(read_jcamp(os.path.join(expdir, f)), n) for f, n in (("acqu2s", "acqu2s (F3)"), ("acqu3s", "acqu3s (F2)"), ("acqu4s", "acqu4s (F1)"))]
    direct = dict(nucleus=_nuc(a1), td=int(_num(a1, "TD")), complex_points=int(_num(a1, "TD")) // 2, sw_hz=_num(a1, "SW_h"), sfo=_num(a1, "SFO1"), carrier_ppm=_num(a1, "O1") / max(_num(a1, "SFO1", 1.0), 1e-9),
                  group_delay=float(a1.get("GRPDLY", 0) or 0))
    size = os.path.getsize(os.path.join(expdir, "ser"))
    nx = direct["td"]
    bytes_per_row = max(nx, 1) * 4
    rows = size // bytes_per_row
    grid = tuple(d["complex_grid"] for d in dims)
    total = int(np.prod(grid)) if all(grid) else 0
    sched_path = os.path.join(expdir, "nuslist")
    nus = dict(is_nus=False, amount=_num(a1, "NusAMOUNT", 100.0), seed=int(_num(a1, "NusSEED")), list=None)
    warnings: List[str] = []
    unverified: List[str] = []
    sampled = None
    idx = None
    if os.path.isfile(sched_path):
        try:
            idx = read_nuslist(sched_path, 3)
            sampled = len(idx)
            nus.update(is_nus=True, list=sched_path, n=sampled, hash=schedule_hash(idx, grid), fraction=(sampled / total if total else None),
                       max_index=[int(x) for x in idx.max(axis=0)], projections=projections(idx, grid) if total and not (idx.max(axis=0) >= np.array(grid)).any() else None)
            if total and (idx.max(axis=0) >= np.array(grid)).any():
                warnings.append("the schedule has indices outside the grid %s (complex points); maybe it counts real points (question 5 of the design)" % (grid,))
        except ValueError as e:
            warnings.append("the schedule could not be read: %s" % e)
    expected_rows = 8 * sampled if sampled else int(np.prod([d["td"] for d in dims]))
    complete = True
    reasons: List[str] = []
    if rows != expected_rows:
        complete = False
        reasons.append("ser has %d rows, %d expected (%s)" % (rows, expected_rows, "8 per sampled point" if sampled else "TD2 x TD3 x TD4 = %s" % " x ".join(str(d["td"]) for d in dims)))
    for d in dims:
        if sampled:                                                          # NUS: TopSpin keeps TD = 1 in acqu3s / acqu4s (all rows count in acqu2s); the grid is NusTD
            if (d["nustd"] or 0) < 2:
                complete = False
                reasons.append("%s has NusTD = %d: it is not an evolution dimension of a 4D" % (d["name"], d["nustd"] or 0))
        elif d["td"] < 2:
            complete = False
            reasons.append("%s has TD = %d: it is not an evolution dimension of a 4D" % (d["name"], d["td"]))
        elif d["nustd"] and d["td"] < d["nustd"] and not sampled:
            complete = False
            reasons.append("%s was recorded with TD = %d but its NusTD is %d: only the first points of that dimension exist" % (d["name"], d["td"], d["nustd"]))
    if not sampled and nus["amount"] and nus["amount"] < 100:
        complete = False
        reasons.append("NusAMOUNT is %g %% but there is no nuslist" % nus["amount"])
    for r in reasons:
        warnings.append("INCOMPLETE: " + r)
    modes = [d["fnmode"] for d in dims]
    for i, (d, m) in enumerate(zip(dims, modes)):
        if m not in H.SUPPORTED_MODES:
            warnings.append("%s: FnMODE %d (%s) is not supported" % (d["name"], m, d["mode_name"]))
        elif m == H.ECHO_ANTIECHO and i != 0:
            warnings.append("%s: echo-antiecho is only accepted in the first indirect dimension (convention not verified elsewhere)" % d["name"])
    preset = PRESETS.get(tuple(d["nucleus"] for d in dims))
    unverified += ["the time of the first point of each indirect dimension (t = 0 or half a dwell); the indirect phases are zero (the indirect line shapes of IC68 jobs 13, 15, 16 "
                   "are absorptive: negative lobes <= 7 % of the peak)"]
    mc = mc_line(expdir, str(a1.get("PULPROG", "")).strip("<>"))
    mc_info = None
    if mc:
        kinds, src = mc
        fn = {1: modes[2], 2: modes[1], 3: modes[0]}                        # F1 = acqu4s, F2 = acqu3s, F3 = acqu2s
        agree = all(m_ in MC_FNMODE.get(k_, ()) for k_, m_ in zip(kinds, (fn[1], fn[2], fn[3])))
        mc_info = dict(kinds=list(kinds), source=src, agrees_with_fnmode=agree, verified_pattern=tuple(kinds) == VERIFIED_MC)
        if not agree:
            warnings.append("the mc line of the pulse program (%s) does not agree with FnMODE of acqu4s / acqu3s / acqu2s (%s): check the quadrature" % (
                " ".join("F%d%s" % (i + 1, k_) for i, k_ in enumerate(kinds)), " / ".join(str(fn[i]) for i in (1, 2, 3))))
    if not (mc_info and mc_info["agrees_with_fnmode"] and mc_info["verified_pattern"]):
        unverified += ["the quadrature order and the sign rules of this pulse program (the mc line %s the one checked on IC68 job 13, F1PH F2PH F3EA)" % (
            "differs from" if mc_info else "is not in the experiment, so it cannot be compared with")]
    preset = PRESETS.get(tuple(d["nucleus"] for d in dims))
    summary = "%s, %s, grid %s complex points%s" % (a1.get("PULPROG", "?").strip("<>"), PRESET_TEXT.get(preset, "/".join(d["nucleus"] for d in dims)), " x ".join(str(g) for g in grid),
                                                  ", %.0f %% NUS (%d points)" % (100 * sampled / total, sampled) if sampled and total else (", uniform" if complete else ""))
    return dict(job=os.path.basename(expdir.rstrip("/")), pulprog=str(a1.get("PULPROG", "")).strip("<>"), direct=direct, dims=dims, grid=list(grid), total_points=total, nus=nus, ser_bytes=size,
                ser_rows=rows, expected_rows=expected_rows, complete=complete, incomplete_reasons=reasons, preset=preset, warnings=warnings, unverified=unverified, summary=summary,
                quad_order=list(H.QUAD_ORDER), modes=modes, default_h_range=_default_h(dims[0]["nucleus"]), mc=mc_info)


def estimate(inf: Dict, zf: float = 2.0, batch: int = 64, nx_crop: Optional[int] = None, out_grid: Optional[List[int]] = None, ext=None) -> Dict:
    """sizes and memory (no times: they are measured in stage 3): the working set of a batch of 1H points and the processed cube. ``zf``: the frequency grid as a multiple of the time grid."""
    grid = inf["grid"]
    if not all(grid):
        return dict(ok=False, note="the grid is not known")
    if ext:                                                                 # the time domain made longer for IST (``process`` option ext): a larger grid and cube
        grid = [g * max(1, int(e)) for g, e in zip(grid, ext)]

    def smooth(n):
        n = int(math.ceil(n))
        while True:
            m = n
            for p in (2, 3, 5):
                while m % p == 0:
                    m //= p
            if m == 1:
                return n
            n += 1
    N = [smooth(zf * g) for g in grid]
    vox = int(np.prod(N))
    ns = inf["nus"].get("n") or int(np.prod(grid))
    per_point = (3 * vox * 8 + 4 * int(np.prod(grid)) * 8)                                # X, Y, FFT workspace (complex64) + the four time-domain blocks
    nx = nx_crop or inf["direct"]["complex_points"]
    from .process import _next_pow2
    og = out_grid or [_next_pow2(int(zf) * g) for g in grid]                # the frequency grid of the output, as ``process`` makes it
    cube = nx * int(np.prod(og)) * 4
    return dict(ok=True, frequency_grid=N, voxels=vox, sampled_points=ns, rows=8 * ns, raw_ser_mb=round(8 * ns * inf["direct"]["td"] * 4 / 1e6, 1), per_1h_point_mb=round(per_point / 1e6, 2),
                batch=batch, batch_gb=round(batch * per_point / 1e9, 2), cube_shape=[nx] + og, cube_gb=round(cube / 1e9, 2), cube_gb_float16=round(cube / 2e9, 2))


def projections(index: np.ndarray, grid) -> Dict:
    """the three 2D projections of a schedule (counts of sampled points over the plane of two indirect dimensions): for the pictures of the page."""
    index = np.asarray(index)
    out = {}
    for name, (a, b) in (("t2_t3", (0, 1)), ("t2_t4", (0, 2)), ("t3_t4", (1, 2))):
        h = np.zeros((grid[a], grid[b]), int)
        np.add.at(h, (index[:, a], index[:, b]), 1)
        out[name] = h.tolist()
    return out


def schedule_preview(grid, fraction: float, seed: int = 1) -> Dict:
    """a Poisson-gap-like schedule on ``grid`` (complex points) as the page shows it before a real nuslist exists: the points, the fraction reached, the hash, the projections."""
    from .schedule import poisson_gap
    grid = tuple(int(g) for g in grid)
    if len(grid) != 3 or min(grid) < 2 or int(np.prod(grid)) > 2_000_000:
        raise ValueError("the grid must be three sizes of at least 2 (and not more than 2 million points)")
    if not 0.01 <= fraction <= 1.0:
        raise ValueError("the fraction must be between 1 % and 100 %")
    idx = poisson_gap(grid, fraction, seed)
    return dict(grid=list(grid), n=int(len(idx)), fraction=len(idx) / float(np.prod(grid)), hash=schedule_hash(idx, grid), seed=seed, projections=projections(idx, grid))


# ---------------------------------------------------------------- processing (stage 3 / 4): one background job per experiment, in the GPU queue
import threading

_JOBS: Dict[str, Dict] = {}                 # expdir -> dict(state, message, progress, report, file, started)
_CACHE: Dict[str, tuple] = {}               # expdir -> (data, axes) of the last processed cube (for the planes)
_LOCK = threading.Lock()


def output_path(expdir: str) -> str:
    from .. import paths
    return os.path.join(paths.out_dir(expdir), "%s-PheasantNMR.ucsf" % os.path.basename(os.path.abspath(expdir)))


def start_process(expdir: str, opts: Dict) -> Dict:
    """Start the reconstruction of a 4D NUS experiment in a thread (the page polls ``process_status``). ``opts``: itr, final, h_range [hi, lo], p0, p1, device (auto / cpu / a card)."""
    expdir = os.path.abspath(expdir)
    with _LOCK:
        j = _JOBS.get(expdir)
        if j and j["state"] in ("queued", "running"):
            raise ValueError("this experiment is being reconstructed already")
        j = dict(state="queued", message="waiting to start", progress=0.0, report=None, file=None, started=time.time(), cancel=False)
        _JOBS[expdir] = j

    def run():
        from .. import gpu_queue
        from ..ucsf import write_ucsf
        from . import process as PR
        slot = None
        try:
            dev = str(opts.get("device") or "auto")
            if dev != "cpu" and gpu_queue.list_gpus():
                def waiting(info):
                    j.update(message="waiting for a GPU (%d job%s ahead)" % (info["ahead"], "" if info["ahead"] == 1 else "s"))
                slot = gpu_queue.acquire("4D IST", os.path.basename(expdir), device=dev, on_wait=waiting, cancel=lambda: j["cancel"])
                dev = "cuda:%d" % slot.index if slot.index is not None else "cpu"
            j.update(state="running", message="starting")
            o = {k: v for k, v in opts.items() if k in PR.DEFAULTS}
            o["device"] = dev

            def say(msg, frac):
                j.update(message=msg, progress=round(float(frac), 3))
            spec, rep = PR.process(expdir, o, progress=say, cancel=lambda: j["cancel"])
            j.update(message="writing the 4D UCSF file", progress=0.97)
            path = output_path(expdir)
            write_ucsf(path, spec, comment="Pheasant NMR 4D NUS IST", order=[0, 1, 2, 3])          # w1 = acqu4s (F1) ... w4 = the direct dimension (F4)
            json.dump(dict(rep, file=os.path.basename(path), opts=dict({k: v for k, v in o.items() if k != "device"}, h_range=rep.get("h_range", o.get("h_range"))), saved=time.strftime("%Y-%m-%dT%H:%M:%S")),
                      open(os.path.join(os.path.dirname(path), "PheasantNMR-4D.result.json"), "w"), indent=1)
            while len(_CACHE) >= 2:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[expdir] = (spec.data, spec.axes)
            j.update(state="done", message="done in %.0f s (IST %.0f s on %s)" % (rep["seconds"], rep["seconds_ist"], rep["device"]), progress=1.0, report=rep, file=path)
        except BaseException as e:
            j.update(state="cancelled" if j["cancel"] else "error", message=("stopped" if j["cancel"] else "%s: %s" % (type(e).__name__, e)))
        finally:
            if slot is not None:
                slot.release()
    threading.Thread(target=run, daemon=True).start()
    return process_status(expdir)


def stop_process(expdir: str) -> Dict:
    j = _JOBS.get(os.path.abspath(expdir))
    if j:
        j["cancel"] = True
    return process_status(expdir)


def process_status(expdir: str) -> Dict:
    expdir = os.path.abspath(expdir)
    j = _JOBS.get(expdir)
    if j is None:                                                          # a result of an earlier session
        f = os.path.join(os.path.dirname(output_path(expdir)), "PheasantNMR-4D.result.json")
        if os.path.isfile(f):
            try:
                r = json.load(open(f))
                return dict(state="done", message="processed %s" % r.get("saved", ""), progress=1.0, report=r, file=output_path(expdir))
            except Exception:
                pass
        return dict(state="none", message="", progress=0.0, report=None, file=None)
    return {k: v for k, v in j.items() if k != "cancel"}


def _cube(expdir: str):
    expdir = os.path.abspath(expdir)
    if expdir not in _CACHE:
        p = output_path(expdir)
        if not os.path.isfile(p):
            raise ValueError("this experiment is not reconstructed yet")
        from ..ucsf import read_ucsf
        while len(_CACHE) >= 2:                                           # a 4D cube is ~1 GB: at most two in memory (lab laptops have 8-16 GB)
            _CACHE.pop(next(iter(_CACHE)))
        s = read_ucsf(p)
        _CACHE[expdir] = (s.data, s.axes)
    else:
        _CACHE[expdir] = _CACHE.pop(expdir)                               # the most recently used goes to the end
    return _CACHE[expdir]


def view(expdir: str, pair: int, max_pts: int = 400) -> Dict:
    """A 2D projection of the 4D cube for the page: the direct dimension (F4) against one indirect dimension, the maximum over the other two. ``pair``: 0 = F3 (acqu2s),
    1 = F2 (acqu3s), 2 = F1 (acqu4s). Returns the (downsampled) array with its ppm ranges."""
    data, axes = _cube(expdir)
    k = {0: 2, 1: 1, 2: 0}[int(pair)]                                     # data axes: (acqu4s, acqu3s, acqu2s, direct)
    other = tuple(i for i in range(3) if i != k)
    proj = data.max(axis=other)                                           # (n_k, nx)
    step = max(1, int(np.ceil(proj.shape[1] / max_pts)))
    if step > 1:
        n = proj.shape[1] // step * step
        proj = proj[:, :n].reshape(proj.shape[0], -1, step).max(axis=2)
    ax_y, ax_x = axes[k], axes[3]
    return dict(z=np.round(proj, 1).tolist(), y=[ax_y.hi_ppm, ax_y.hi_ppm - ax_y.dppm * (ax_y.n - 1)], x=[ax_x.hi_ppm, ax_x.hi_ppm - ax_x.dppm * (ax_x.n - 1)],
                ylabel="%s (%s)" % (ax_y.label, ["F3 acqu2s", "F2 acqu3s", "F1 acqu4s"][int(pair)]), xlabel="%s (F4, direct)" % ax_x.label, max=float(proj.max()))


def _index(ax, ppm: float) -> int:
    return int(min(max(round((ax.hi_ppm - float(ppm)) / ax.dppm), 0), ax.n - 1))


def _ppm(ax, i) -> float:
    return float(ax.hi_ppm - ax.dppm * i)


def _local_max(a: np.ndarray, size, floor: float):
    from scipy import ndimage as ND
    m = ND.maximum_filter(a, size=size, mode="nearest")
    return np.argwhere((a == m) & (a > floor))


def detected(expdir: str) -> str:
    """the detected pair of a 4D: 'amide' (F3 = 15N) or 'CH' (F3 = 13C)"""
    from ..bruker import read_jcamp
    return "amide" if _nuc(read_jcamp(os.path.join(expdir, "acqu2s"))) == "15N" else "CH"


def _assigned(project: str):
    """the assigned atoms of the project's SpinWeave result: amides [(N, H, label)], CH groups [(C, H, label)] (p >= 0.5); empty without a result"""
    import json
    am, ch = [], []
    p = os.path.join(project, "PheasantNMR", "autoassign.json")
    if not os.path.isfile(p):
        return am, ch, None
    A = json.load(open(p))
    R = A.get("result") or {}
    for r in R.get("rows") or []:
        if r.get("N") is not None and (r.get("p") or 0) >= 0.5:
            am.append((float(r["N"]), float(r["H"]), "%s%d" % (r.get("aa", "?"), r["residue"])))
    for x in (R.get("sidechain") or {}).get("rows") or []:
        if x.get("C") is not None and x.get("H") is not None and (x.get("p") or 0) >= 0.5:
            seq = (A.get("inputs") or {}).get("sequence", "").replace("\n", "")
            first = int((A.get("inputs") or {}).get("first") or 1)
            aa = seq[x["residue"] - first] if 0 <= x["residue"] - first < len(seq) else "?"
            hn = "H" + x["carbon"][1:] + (x.get("tag") or "")
            ch.append((float(x["C"]), float(x["H"]), "%s%d %s" % (aa, x["residue"], hn)))
    for x in R.get("nh2") or []:
        if x.get("residue") and "N" in x:
            for h, nm in ((x["H1"], x["atoms"][1]), (x["H2"], x["atoms"][2])):
                am.append((float(x["N"]), float(h), "%s%d %s" % (x["aa"], x["residue"], nm)))
    return am, ch, A.get("saved")


def _labels(atoms, heavy: float, h: float, tol_x: float, tol_h: float, n: int = 3) -> List[str]:
    c = sorted(((abs(x - heavy) / tol_x) ** 2 + ((y - h) / tol_h) ** 2, lab) for x, y, lab in atoms if abs(x - heavy) <= tol_x and abs(y - h) <= tol_h)
    return [lab for _, lab in c[:n]]


def point_view(expdir: str, f3: float, f4: float, half: int = 1) -> Dict:
    """What a 4D NOESY says about one detected pair (F3 heavy atom, F4 its 1H; data axes (F1 acqu4s, F2 acqu3s, F3 acqu2s, F4 direct)): the F1-F2 plane through it (the source
    groups: their heavy atom and 1H; NOE partners and, in NN / CC, the diagonal peak), the maximum over +-``half`` points in F3 and F4 (a peak is rarely on one grid point), the 1D
    strip along F2 (the maximum over F1), and the peaks of the plane with the assigned atoms of the project that fit them (SpinWeave, p >= 0.5)."""
    data, axes = _cube(expdir)
    i3, i4 = _index(axes[2], f3), _index(axes[3], f4)
    sl = data[:, :, max(0, i3 - half):i3 + half + 1, max(0, i4 - half):i4 + half + 1]
    plane = sl.max(axis=(2, 3))                                           # (F1, F2)
    neg = sl.min(axis=(2, 3))
    plane = np.where(np.abs(neg) > np.abs(plane), neg, plane)            # keep the sign of the larger extreme (negative peaks are shown too)
    a1, a2, a3, a4 = axes
    strip = plane.max(axis=0)
    at3, at4 = _ppm(a3, i3), _ppm(a4, i4)
    project = os.path.dirname(os.path.abspath(expdir))
    am, ch, saved = _assigned(project)
    src_atoms = am if a1.label == "15N" else ch
    det_atoms = am if a3.label == "15N" else ch
    pmax = float(np.abs(plane).max()) or 1.0
    floor = max(0.03 * pmax, 4.0 * float(np.median(np.abs(plane))))
    peaks = []
    for k1, k2 in _local_max(plane, (3, 3), floor):
        x1, x2 = _ppm(a1, k1), _ppm(a2, k2)
        diag = a1.label == a3.label and abs(x1 - at3) <= 1.5 * a1.dppm and abs(x2 - at4) <= max(2 * a2.dppm, 0.04)
        peaks.append(dict(F1=round(x1, 2), F2=round(x2, 3), height=round(float(plane[k1, k2]), 1), rel=round(float(plane[k1, k2]) / pmax, 3), diagonal=bool(diag),
                          labels=_labels(src_atoms, x1, x2, max(1.5 * a1.dppm, 0.4), max(1.5 * a2.dppm, 0.04))))
    peaks.sort(key=lambda q: -q["height"])
    return dict(z=np.round(plane, 1).tolist(), strip=np.round(strip, 1).tolist(), at=dict(F3=round(at3, 3), F4=round(at4, 4)),
                x=[a2.hi_ppm, a2.hi_ppm - a2.dppm * (a2.n - 1)], y=[a1.hi_ppm, a1.hi_ppm - a1.dppm * (a1.n - 1)], xlabel="%s (F2, source 1H)" % a2.label,
                ylabel="%s (F1, source %s)" % (a1.label, a1.label), max=pmax, cube_max=float(data.max()), peaks=peaks[:40],
                root_labels=_labels(det_atoms, at3, at4, 0.3, 0.03), assigned_from=saved, f1=a1.label, f3=a3.label, job=os.path.basename(expdir.rstrip("/")))


def _hsqc_tables(project: str, kind: str):
    """(N or C, H) of the picked 2D peak tables of the project with the axes 15N / 1H (kind 'amide') or 13C / 1H (kind 'CH'): the largest table"""
    import json
    best = None
    want = "15N" if kind == "amide" else "13C"
    for jd in sorted(os.listdir(project)):
        p = os.path.join(project, jd, "PheasantNMR", "peaks.json")
        if not os.path.isfile(p):
            continue
        try:
            t = json.load(open(p))
            ax = [d.get("axis") for d in t.get("dims", [])]
            if len(ax) != 2 or set(ax) != {want, "1H"}:
                continue
            ix, ih = ax.index(want), ax.index("1H")
            P = [(float(q["pos"][ix]["ppm"]), float(q["pos"][ih]["ppm"])) for q in t["peaks"] if q.get("pos")]
            if P and (best is None or len(P) > len(best[1])):
                best = (jd, P)
        except Exception:
            continue
    return best


def _diagonal_roots(expdir: str, max_n: int = 300):
    """the diagonal peaks of an NN / CC 4D (F1 = F3, F2 = F4): the detected groups, from the 4D itself"""
    data, axes = _cube(expdir)
    a1, a2, a3, a4 = axes
    i1 = np.array([_index(a1, _ppm(a3, k)) for k in range(a3.n)])
    i2 = np.array([_index(a2, _ppm(a4, k)) for k in range(a4.n)])
    D = np.zeros((a3.n, a4.n), np.float32)
    for d1 in (-1, 0, 1):
        for d2 in (-1, 0, 1):
            j1 = np.clip(i1 + d1, 0, a1.n - 1)
            j2 = np.clip(i2 + d2, 0, a2.n - 1)
            D = np.maximum(D, data[j1[:, None], j2[None, :], np.arange(a3.n)[:, None], np.arange(a4.n)[None, :]])
    floor = max(0.01 * float(D.max()), 6.0 * float(np.median(np.abs(D))))
    pk = _local_max(D, (3, 7), floor)
    pk = sorted(pk, key=lambda k: -D[k[0], k[1]])[:max_n]
    return [(round(_ppm(a3, k3), 2), round(_ppm(a4, k4), 3), float(D[k3, k4])) for k3, k4 in pk]


def roots(project: str, job: str) -> Dict:
    """The detected groups one can open a strip of: the picked 15N- / 13C-HSQC of the project; else the diagonal of a reconstructed NN / CC 4D of the project; labelled with the
    project's SpinWeave assignment when there is one. Returns dict(kind, source, roots=[dict(f3, f4, label)])."""
    d = os.path.join(project, job)
    kind = detected(d)
    am, ch, saved = _assigned(project)
    atoms = am if kind == "amide" else ch
    t = _hsqc_tables(project, kind)
    out, source = [], ""
    if t:
        source = "the peak table of job %s (%s-HSQC)" % (t[0], "15N" if kind == "amide" else "13C")
        out = [dict(f3=round(x, 2), f4=round(h, 3)) for x, h in t[1]]
    else:
        for e in list_experiments(project):
            ej = e.get("job")
            ed = os.path.join(project, ej)
            try:
                if os.path.isfile(output_path(ed)) and detected(ed) == kind and e.get("preset") in ("NN", "CC"):
                    out = [dict(f3=x, f4=h, height=v) for x, h, v in _diagonal_roots(ed)]
                    source = "the diagonal peaks of the 4D job %s" % ej
                    break
            except Exception:
                continue
    for r in out:
        lab = _labels(atoms, r["f3"], r["f4"], 0.3 if kind == "amide" else 0.4, 0.03, 1)
        r["label"] = lab[0] if lab else ""
    out.sort(key=lambda r: (r["label"] == "", r["label"] if r["label"] else "", -r.get("height", 0), r["f3"]))
    return dict(kind=kind, source=source or "none (no HSQC peak table and no reconstructed NN / CC 4D)", roots=out, assigned_from=saved,
                experiments=[e["job"] for e in list_experiments(project) if os.path.isfile(output_path(os.path.join(project, e["job"]))) and detected(os.path.join(project, e["job"])) == kind])




# ---- peak picking of a reconstructed 4D
_PICKS: Dict[str, dict] = {}                 # expdir -> the last picking (for saving / exporting without picking again)


def noise(data: np.ndarray, n: int = 2_000_000, seed: int = 0) -> float:
    """the noise of a cube: 1.4826 x the median absolute deviation of a random sample of its points (most points of a NOESY cube are noise)"""
    rng = np.random.default_rng(seed)
    flat = data.reshape(-1)
    s = flat[rng.integers(0, flat.size, min(n, flat.size))].astype(np.float64)
    return float(1.4826 * np.median(np.abs(s - np.median(s))))


def kind_of(expdir: str) -> Optional[str]:
    """NOESY4D_CN / CC / NN from the axes of the reconstructed cube (F1 = source heavy atom, F3 = detected heavy atom)"""
    data, axes = _cube(expdir)
    return {("13C", "15N"): "NOESY4D_CN", ("13C", "13C"): "NOESY4D_CC", ("15N", "15N"): "NOESY4D_NN"}.get((axes[0].label, axes[2].label))


def pick(expdir: str, snr: Optional[float] = None, max_peaks: int = 20000, diagonal: bool = True, size=(3, 3, 3, 5)) -> Dict:
    """The peaks of a reconstructed 4D: points above ``snr`` x the noise that are the largest of their neighbourhood (``size`` grid points in F1, F2, F3, F4), positions refined by a
    parabola through the neighbours in every dimension (the 13C / 15N grid of a NUS 4D is coarse: ~1.2 ppm), the diagonal (NN / CC: F1 = F3, F2 = F4) marked or left out, and the
    assigned atoms of the project that fit the detected group (F3, F4) and the source group (F1, F2)."""
    import time as _t
    t0 = _t.time()
    data, axes = _cube(expdir)
    a1, a2, a3, a4 = axes
    if not snr:                                                          # no threshold asked of the person: the floor of the kind
        snr = PICK_FLOOR.get(kind_of(expdir) or "", 15.0)
    sig = noise(data)
    thr = snr * sig
    sh = np.array(data.shape)
    half = [s_ // 2 for s_ in size]
    plane = int(np.prod(sh[1:]))
    step = max(1, min(int(sh[0]), 50_000_000 // max(plane, 1)))           # F1 slabs of <= ~50 M points: the threshold stays what was asked (no raise when many points pass)
    pks, hvs = [], []
    for s0 in range(0, int(sh[0]), step):
        cand = np.argwhere(data[s0:s0 + step] > thr)
        if not len(cand):
            continue
        cand[:, 0] += s0
        keep = np.ones(len(cand), bool)
        v0 = data[tuple(cand.T)]
        for o in np.ndindex(*size):
            d = np.array(o) - half
            if not d.any():
                continue
            nb = np.clip(cand + d, 0, sh - 1)
            keep &= v0 >= data[tuple(nb.T)]
        pks.append(cand[keep]); hvs.append(v0[keep])
    pk = np.concatenate(pks) if pks else np.zeros((0, 4), int)
    hv = np.concatenate(hvs) if hvs else np.zeros(0)
    order = np.argsort(-hv)
    pk, hv = pk[order], hv[order]
    project = os.path.dirname(os.path.abspath(expdir))
    am, ch, saved = _assigned(project)
    src_atoms = am if a1.label == "15N" else ch
    det_atoms = am if a3.label == "15N" else ch
    same = a1.label == a3.label
    out = []
    for k, h in zip(pk, hv):
        pos = []
        for dim in range(4):                                              # parabolic refinement
            i = k[dim]
            if 0 < i < sh[dim] - 1:
                lo_ = k.copy(); lo_[dim] -= 1
                hi_ = k.copy(); hi_[dim] += 1
                ym, yp = float(data[tuple(lo_)]), float(data[tuple(hi_)])
                den = ym - 2 * float(h) + yp
                dx = 0.5 * (ym - yp) / den if den < 0 else 0.0
                dx = float(np.clip(dx, -0.5, 0.5))
            else:
                dx = 0.0
            pos.append(_ppm(axes[dim], i + dx))
        f1, f2, f3, f4 = pos
        diag = bool(same and abs(f1 - f3) <= 1.5 * a1.dppm and abs(f2 - f4) <= max(2 * a2.dppm, 0.04))
        if diag and not diagonal:
            continue
        ls = _labels(src_atoms, f1, f2, max(1.5 * a1.dppm, 0.4), max(1.5 * a2.dppm, 0.04), 1)
        ld = _labels(det_atoms, f3, f4, 0.3 if a3.label == "15N" else 0.4, 0.03, 1)
        out.append(dict(F1=round(f1, 3), F2=round(f2, 4), F3=round(f3, 3), F4=round(f4, 4), height=round(float(h), 1), snr=round(float(h) / sig, 1), diagonal=diag,
                        source=ls[0] if ls else "", detected=ld[0] if ld else ""))
        if len(out) >= max_peaks:
            break
    n_mirror = None
    if same and out:                                                      # NN / CC: a real NOE i -> j has its partner j -> i (the symmetry peak): marked
        from scipy.spatial import cKDTree
        sc = np.array([a1.dppm * 1.5, max(2 * a2.dppm, 0.04), a3.dppm * 1.5, max(2 * a4.dppm, 0.04)])
        X = np.array([[q["F1"], q["F2"], q["F3"], q["F4"]] for q in out]) / sc
        T = cKDTree(X)
        Y = np.array([[q["F3"], q["F4"], q["F1"], q["F2"]] for q in out]) / sc
        d, _ = T.query(Y, k=1)
        for q, dd in zip(out, d):
            q["mirror"] = bool(dd <= 1.0) if not q["diagonal"] else None
        n_mirror = sum(1 for q in out if q.get("mirror"))
    res = dict(job=os.path.basename(expdir.rstrip("/")), n=len(out), noise=sig, threshold=thr, snr=snr, diagonal_kept=diagonal, n_diagonal=sum(1 for q in out if q["diagonal"]),
               n_mirror=n_mirror, n_offdiag=sum(1 for q in out if not q["diagonal"]),
               axes=[dict(label=a.label, dppm=a.dppm) for a in axes], seconds=round(_t.time() - t0, 1), assigned_from=saved, peaks=out, truncated=len(out) >= max_peaks)
    _PICKS[os.path.abspath(expdir)] = res
    return res


def _atom_of(lab: str, heavy: str) -> tuple:
    """'K10' + heavy 15N -> ('K10', 'N', 'H');  'K10 HB2' + 13C -> ('K10', 'CB', 'HB2') (the names of a 4D label)"""
    if not lab:
        return None
    parts = lab.split()
    if heavy == "15N":
        return (parts[0], "N", "H") if len(parts) == 1 else (parts[0], "N" + parts[1][1:2] + parts[1][2:3], parts[1])
    h = parts[1] if len(parts) > 1 else "H"
    c = "C" + h[1:].rstrip("23xy") if len(h) > 1 else "C"
    return (parts[0], c, h)


def pick_table(expdir: str) -> dict:
    """the last picking as a Pheasant peak table (dims direct first: F4, F3, F2, F1); a peak whose two groups are both named gets the label w1-w2-w3-w4 (source heavy atom,
    source 1H, detected heavy atom, detected 1H)"""
    from .. import peaktable as pt
    r = _PICKS.get(os.path.abspath(expdir))
    if not r:
        raise ValueError("pick the peaks first")
    data, axes = _cube(expdir)
    t = pt.new_table(job=r["job"], dims=[dict(axis=axes[k].label) for k in (3, 2, 1, 0)], name=r["job"], experiment="4D NOESY")
    for i, q in enumerate(r["peaks"], 1):
        s_, d_ = _atom_of(q["source"], axes[0].label), _atom_of(q["detected"], axes[2].label)
        label = "%s%s-%s%s-%s%s-%s%s" % (s_[0], s_[1], s_[0], s_[2], d_[0], d_[1], d_[0], d_[2]) if (s_ and d_) else None
        p = pt.new_peak(i, [q["F4"], q["F3"], q["F2"], q["F1"]], height=q["height"])
        if label:
            p["assignment"] = dict(pt.empty_assignment(), label=label, source="spinweave")
        p["notes"] = "4D pick: S/N %.1f%s%s" % (q["snr"], ", diagonal" if q["diagonal"] else "", ", symmetry peak found" if q.get("mirror") else (", no symmetry peak" if q.get("mirror") is False else ""))
        p["origin"] = dict(kind="picked", method=q.get("method") or "4D local maximum")
        if q.get("p") is not None:
            p["origin"]["p"] = round(float(q["p"]), 3)                      # automatic picking: the probability that the peak is real (autoNOE weighs by it)
        t["peaks"].append(p)
    return t


def suggest_snr(expdir: str, project: str) -> Dict:
    """0.7.5: a threshold for the last picking from the data. With the project's SpinWeave result, the picks are put on the
    assignment (``noesy.offsets4d`` / ``peaks_from_table4d``) and, per S/N bin, the share whose both ends sit on assigned groups is counted: real NOEs do, noise does not. The
    suggestion is the lowest bin from which every bin has at least half the share of the strongest bin. (IC68, ext reconstruction: CN 2 % at S/N 15-20, 81 % above 200 -> S/N 100.)"""
    from ..autoassign import service as aas, writeback as wb, noesy as N
    from ..autonoe import service as ano
    r = _PICKS.get(os.path.abspath(expdir))
    if not r:
        raise ValueError("pick the peaks first")
    R = aas.load_result(project)
    if not R:
        return dict(suggest=None, note="no SpinWeave result in the project: the threshold cannot be checked against the assignment")
    t = pick_table(expdir)
    kind = ano.guess_4d(expdir, t)
    if not kind:
        return dict(suggest=None, note="not a 4D NOESY with known axes")
    I = R["inputs"]
    A = wb.Assigned(R["result"], I["sequence"], int(I["first"]), 0.5)
    off = N.offsets4d(t, kind, A)
    pk = N.peaks_from_table4d(t, kind, "x", A, {k: off[k] for k in ("Hd", "Xd", "Hs", "Xs")})
    src = N.KINDS_4D[kind][0]
    ok = np.array([bool(q["strip"]) and ((A.root_near(q["dheavy"], q["delta"]) if src == "N" else A.group_near(q["dheavy"], q["delta"])) is not None) for q in pk])
    snr = np.array([float(q["snr"]) for q in r["peaks"]])
    lo = float(snr.min()) if len(snr) else 0.0
    edges = [x for x in (15, 20, 25, 30, 40, 60, 100, 200, 500, 1000) if x >= lo] or [lo]
    edges = [lo] + [e for e in edges if e > lo] + [float("inf")]
    bins = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (snr >= a) & (snr < b)
        if m.sum():
            bins.append(dict(lo=a, hi=None if b == float("inf") else b, n=int(m.sum()), on_groups=round(float(ok[m].mean()), 3)))
    if not bins:
        return dict(suggest=None, bins=[], kind=kind)
    top = max(x["on_groups"] for x in bins[-2:])
    sug = bins[-1]["lo"]
    for k in range(len(bins)):
        if all(x["on_groups"] >= 0.5 * top for x in bins[k:]):
            sug = bins[k]["lo"]
            break
    return dict(kind=kind, bins=bins, suggest=sug, n_kept=int((snr >= sug).sum()), offsets={k: round(float(off[k]), 3) for k in ("Hd", "Xd", "Hs", "Xs")},
                note="share of the picks with both ends on groups of the SpinWeave result, per S/N; kept from the bin on which every stronger bin has at least half the share of the strongest")


PICK_FLOOR = {"NOESY4D_CN": 15.0, "NOESY4D_CC": 25.0, "NOESY4D_NN": 15.0}       # the candidates: every pick above it is checked against the 3D


def auto_pick(expdir: str, project: str) -> Dict:
    """0.7.5: the 4D picking as concluded on / 21, in one step: the candidates at ``PICK_FLOOR`` of the
    kind, the 3D NOESY of the project with the same detected group (15N-NOESY for CN / NN, 13C-NOESY for CC; the one SpinWeave used first, else the one with most peaks / a cube)
    found by itself, the cross-check (``analysis.cross_check``: both frames measured first), and the table saved by the rule of ``save_picks(confirmed_3d=True)``."""
    from . import analysis as AN
    from ..autonoe import service as ano
    from ..autoassign import service as aas
    from .. import peaktable as pt
    expdir = os.path.abspath(expdir)
    data, axes = _cube(expdir)
    kind = {("13C", "15N"): "NOESY4D_CN", ("13C", "13C"): "NOESY4D_CC", ("15N", "15N"): "NOESY4D_NN"}.get((axes[0].label, axes[2].label))
    if not kind:
        raise ValueError("not a 4D NOESY with 13C / 15N axes that can be told apart")
    want = "NOESY13C" if kind == "NOESY4D_CC" else "NOESY"
    R = aas.load_result(project)
    cands = [u["job"] for u in (R or {}).get("inputs", {}).get("lists", []) if u["kind"] == want]
    for j in ano.list_tables(project)["jobs"]:
        if j["ndim"] == 3 and (j.get("kind") == want or j.get("guess") == want) and j["job"] not in cands:
            cands.append(j["job"])
    d3 = None
    for j in cands:
        dj = aas._expdir(project, j)
        if glob.glob(os.path.join(paths.out_dir(dj), "*-3D-*.ucsf")):
            d3 = dj
            break
    if d3 is None:
        raise ValueError("no processed 3D %s in the project to check the 4D picks against (process it first)" % ("13C-NOESY" if want == "NOESY13C" else "15N-NOESY"))
    r = pick(expdir, snr=PICK_FLOOR[kind], max_peaks=40000)
    c = AN.cross_check(expdir, d3)
    sv = save_picks(expdir, confirmed_3d=True, project=project)
    return dict(kind=kind, job=os.path.basename(expdir), check3d=os.path.basename(d3), candidates=r["n"], floor=PICK_FLOOR[kind], saved=sv["n"], file=sv["saved"], backup=sv.get("backup"),
                threshold=sv.get("threshold"), own=sv.get("own"), by_snr=c["by_snr"], align=c["align"], confirmed=c["confirmed"], checked=c["n"])


KEEP_SHARE = 0.8             # the threshold of a spectrum: the lowest S/N class from which the 3D confirms at least this share of the picks in every stronger class
KEEP_SNR_3D = {"NOESY4D_CN": 50.0, "NOESY4D_CC": 60.0, "NOESY4D_NN": 25.0}     # above this S/N nearly every pick is real (CN against the 3D 15N-NOESY 99 % at >= 100,
                                                                              # 85 % at 50-100, 46 % at 20-50; CC / NN: the upper ends of the thresholds)


def _hsqc_roots(project: str) -> Dict[str, np.ndarray]:
    """the roots of the project for the 4D: 15N-HSQC (N, H) and 13C-HSQC (C, H) peaks, on the frame of the SpinWeave run when there is one (its offsets); the jobs SpinWeave
    used, else the 2D tables of those kinds"""
    from .. import peaktable as pt
    from ..autoassign import service as aas
    out: Dict[str, np.ndarray] = {}
    R = aas.load_result(project) if project else None
    jobs, offs = {}, {}
    if R:
        jobs = {u["kind"]: u["job"] for u in R["inputs"]["lists"] if u["kind"] in ("HSQC", "HSQC13C")}
        offs = {x["job"]: x.get("offsets") or {} for x in R["result"].get("spectra", [])}
    else:
        for j in aas.list_tables(project)["jobs"]:
            if j["ndim"] == 2 and j.get("kind") in ("HSQC", "HSQC13C"):
                jobs.setdefault(j["kind"], j["job"])
    for kind, job in jobs.items():
        t = pt.load(aas._expdir(project, job))
        if not t or not t.get("peaks"):
            continue
        ax = [d.get("axis") for d in t["dims"]]
        hx = ax.index("1H"); xx = 1 - hx
        o = offs.get(job, {})
        dx, dh = float(o.get("N" if kind == "HSQC" else "CALI", 0.0) or 0.0), float(o.get("H", 0.0) or 0.0)
        out["N" if kind == "HSQC" else "C"] = np.array([[float(q["pos"][xx]["ppm"]) + dx, float(q["pos"][hx]["ppm"]) + dh] for q in t["peaks"] if len(q.get("pos") or []) == 2])
    return out


def _fit2(X, H, ref, tx, th, rx=4.0, rh=0.08):
    """constant (heavy, 1H) offset putting most points (X, H) on a row of ``ref`` within (tx, th): grid, then median; (dx, dh, n)"""
    from scipy.spatial import cKDTree
    T = cKDTree(ref / [tx, th])
    best = (0.0, 0.0, -1)
    for dx in np.arange(-rx, rx + 1e-9, tx / 2):
        for dh in np.arange(-rh, rh + 1e-9, th / 2):
            n = int(np.sum(T.query(np.c_[X + dx, H + dh] / [tx, th], distance_upper_bound=1.0)[0] <= 1.0))
            if n > best[2]:
                best = (dx, dh, n)
    dx, dh = best[0], best[1]
    for _ in range(3):
        d, k = T.query(np.c_[X + dx, H + dh] / [tx, th], distance_upper_bound=1.0)
        ok = d <= 1.0
        if ok.sum() < 5:
            break
        dx += float(np.median(ref[k[ok], 0] - (X[ok] + dx))); dh += float(np.median(ref[k[ok], 1] - (H[ok] + dh)))
    return dx, dh, best[2]


def _own_evidence(expdir: str, project: str, peaks: List[dict]) -> Dict:
    """the 4D's own evidence for every pick (no 3D): the source pair on a root of the HSQC (13C-HSQC for a carbon source, 15N-HSQC for a nitrogen source; the frame measured on
    the strongest picks first), the symmetric peak (CC / NN, from ``pick``), and an artefact mark (a pick at <= 1/5 of a stronger pick on the same detected point and source 1H with
    the source heavy atom 2+ points away, or the same source heavy atom with the source 1H 2+ points away: a ridge / truncation wiggle of it). Also the chance rate: the share of
    picks whose source lands on a root after the source pairs are moved by random offsets."""
    from scipy.spatial import cKDTree
    data, axes = _cube(expdir)
    a1, a2 = axes[0], axes[1]
    src = "N" if a1.label == "15N" else "C"
    refs = _hsqc_roots(project)
    if src not in refs or not len(peaks):
        return dict(ok=False, note="no %s peak table in the project: the weaker picks cannot be checked" % ("15N-HSQC" if src == "N" else "13C-HSQC"))
    P = np.array([[q["F1"], q["F2"], q["F3"], q["F4"], q["height"]] for q in peaks])
    tx, th = 1.5 * max(float(a1.dppm), 0.16), max(1.5 * float(a2.dppm), 0.02)
    sn = np.array([q["snr"] for q in peaks]); strong = sn >= np.percentile(sn, 75) if len(sn) > 40 else np.ones(len(sn), bool)
    dx, dh, nfit = _fit2(P[strong, 0], P[strong, 1], refs[src], tx, th)
    T = cKDTree(refs[src] / [tx, th])
    on = T.query(np.c_[P[:, 0] + dx, P[:, 1] + dh] / [tx, th], distance_upper_bound=1.0)[0] <= 1.0
    rng = np.random.default_rng(1); ch = np.zeros(len(P))
    for _ in range(20):
        ch += T.query(np.c_[P[:, 0] + dx + rng.choice([-1, 1]) * rng.uniform(3, 8) * tx, P[:, 1] + dh + rng.choice([-1, 1]) * rng.uniform(4, 10) * th] / [tx, th], distance_upper_bound=1.0)[0] <= 1.0
    ch /= 20.0
    s1, s2, s3, s4 = (float(a.dppm) for a in axes)
    art = np.zeros(len(P), bool)
    order = np.argsort(-P[:, 4])
    D = cKDTree(P[:, 2:4] / [1.5 * s3, 2.5 * s4])                                         # picks on the same detected point
    for i in order:
        for j in D.query_ball_point(P[i, 2:4] / [1.5 * s3, 2.5 * s4], 1.0):
            if j == i or P[j, 4] > P[i, 4] / 5.0:
                continue
            same_h = abs(P[j, 1] - P[i, 1]) <= 1.5 * s2; same_x = abs(P[j, 0] - P[i, 0]) <= 1.5 * s1
            if (same_h and abs(P[j, 0] - P[i, 0]) >= 2 * s1) or (same_x and abs(P[j, 1] - P[i, 1]) >= 2 * s2):
                art[j] = True
    return dict(ok=True, on=on, chance=ch, artefact=art, offsets=(round(dx, 3), round(dh, 4), int(nfit)), tol=(round(tx, 3), round(th, 3)), src=src)


def save_picks(expdir: str, min_snr: Optional[float] = None, confirmed_3d: bool = False, project: Optional[str] = None) -> Dict:
    """the last picking into the peak table of the 4D experiment (``<job>/PheasantNMR/peaks.json``); a table that is there is copied to ``peaks.before-4dpick.json`` first;
    ``min_snr``: only the picks at least this strong; ``confirmed_3d`` (after ``analysis.cross_check``, the conclusion of): every pick above the threshold of THIS
    spectrum (the lowest S/N class from which the 3D confirms >= ``KEEP_SHARE`` of the picks; a fixed number does not carry over: the S/N scale depends on the reconstruction),
    plus the weaker picks by the 4D's own evidence (``_own_evidence``: source on an HSQC root, symmetric peak for CC / NN, not a ridge of a stronger pick); the 3D is not
    asked to see them (a 4D is measured for what the 3D cannot resolve)"""
    import json
    import shutil
    from .. import peaktable as pt
    t = pick_table(expdir)
    r = _PICKS.get(os.path.abspath(expdir))
    thr, own = None, None
    if confirmed_3d:
        from ..autonoe import service as ano
        guess = ano.guess_4d(expdir, t)
        if not any("in3d" in q for q in r["peaks"]):
            raise ValueError("cross-check the picks with a 3D NOESY first (Analysis with a 3D NOESY)")
        edges = (0.0, 20.0, 50.0, 100.0)                                               # the S/N classes of the cross-check
        cls = lambda v: 0 if v < 20 else 1 if v < 50 else 2 if v < 100 else 3
        tot, conf = [0] * 4, [0] * 4
        for q in r["peaks"]:
            if "in3d" in q:
                tot[cls(q["snr"])] += 1; conf[cls(q["snr"])] += bool(q["in3d"])
        share = [c_ / t_ if t_ else None for t_, c_ in zip(tot, conf)]
        if min_snr:
            thr = float(min_snr)
        else:                                                                         # the threshold of THIS spectrum (the S/N scale depends on the reconstruction: ext
            thr = edges[-1]                                                           # lowers the IST noise): the lowest class from which every stronger class is confirmed
            for k in range(4):                                                        # by the 3D at least KEEP_SHARE (job 15 without ext: 85 % at 50-100 -> 50)
                if all(x is None or x >= KEEP_SHARE for x in share[k:]) and any(x is not None for x in share[k:]):
                    thr = edges[k] if k else PICK_FLOOR.get(guess or "", 15.0)
                    break
        # below the threshold the 4D's OWN evidence decides, not the 3D: the source pair on an HSQC root,
        # the symmetric peak for CC / NN, and not a ridge / wiggle of a stronger pick
        ev = _own_evidence(expdir, project, r["peaks"]) if project else dict(ok=False, note="no project")
        sym_kind = guess in ("NOESY4D_CC", "NOESY4D_NN")
        keep, weak = set(), []
        for i, q in enumerate(r["peaks"], 1):
            if float(q["snr"]) >= thr:
                keep.add(i)
            elif ev["ok"] and ev["on"][i - 1] and not ev["artefact"][i - 1] and (q.get("mirror") is True or not sym_kind):
                keep.add(i); weak.append(i - 1)
        for i, (p_, q) in enumerate(zip(t["peaks"], r["peaks"])):
            if float(q["snr"]) < thr and (i + 1) in keep:
                p_["notes"] += ", below the threshold: source on an HSQC root%s" % (" and symmetric peak" if sym_kind else "")
        t["peaks"] = [p for p in t["peaks"] if p["id"] in keep]
        chance = float(np.mean(ev["chance"][weak])) if ev.get("ok") and weak else None
        t["note"] = ("4D picks at S/N >= %g (the threshold of this spectrum from the cross-check with the 3D NOESY) + %d weaker picks with their source on an HSQC root%s and not a ridge "
                     "of a stronger pick (the chance that such a source lands on a root by accident: %s)" % (thr, len(weak), " and their symmetric peak" if sym_kind else "",
                     ("%.0f %%" % (100 * chance)) if chance is not None else "n/a"))
        own = dict(weak_kept=len(weak), chance=None if chance is None else round(chance, 3), offsets=ev.get("offsets"), note=ev.get("note"))
    elif min_snr:
        keep = {i for i, q in enumerate(r["peaks"], 1) if float(q["snr"]) >= float(min_snr)}
        t["peaks"] = [p for p in t["peaks"] if p["id"] in keep]
        t["note"] = "4D picks at S/N >= %g" % float(min_snr)
    p = pt.peaks_path(expdir)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    backup = None
    if os.path.isfile(p):
        backup = os.path.join(os.path.dirname(p), "peaks.before-4dpick.json")
        shutil.copy2(p, backup)
    with open(p + ".tmp", "w") as fh:
        json.dump(t, fh)
    os.replace(p + ".tmp", p)
    return dict(saved=p, n=len(t["peaks"]), backup=backup, threshold=(thr if confirmed_3d else (float(min_snr) if min_snr else None)), own=own)


def export_picks(expdir: str, fmt: str = "poky"):
    from .. import peakio
    t = pick_table(expdir)
    text, w = peakio.write(t, fmt)
    return text, w


# ---- planes of a reconstructed 4D for the plane viewer
_NOISE: Dict[str, float] = {}
DIM_NAMES = ("F1", "F2", "F3", "F4")


def plane(expdir: str, xdim: int, ydim: int, pos, half: int = 0) -> Dict:
    """Any 2D plane of the cube at full resolution: ``xdim`` across, ``ydim`` up (0..3 = F1..F4; data axes F1 acqu4s, F2 acqu3s, F3 acqu2s, F4 direct), the other two dimensions
    fixed at ``pos`` (ppm, four values; the shown ones are ignored), +-``half`` grid points around them taken as the extreme (the sign of the larger one kept). Returns the plane
    (rows = y from the high ppm, columns = x from the high ppm), the ppm range of each axis, the grid ppm of the fixed dimensions and their steps, the noise of the cube."""
    data, axes = _cube(expdir)
    xdim, ydim = int(xdim), int(ydim)
    if xdim == ydim or not (0 <= xdim < 4 and 0 <= ydim < 4):
        raise ValueError("choose two different dimensions")
    fixed = [d for d in range(4) if d not in (xdim, ydim)]
    idx = {d: _index(axes[d], float(pos[d])) for d in fixed}
    sl = [slice(None)] * 4
    for d in fixed:
        sl[d] = slice(max(0, idx[d] - half), idx[d] + half + 1)
    sub = data[tuple(sl)]
    mx, mn = sub.max(axis=tuple(fixed)), sub.min(axis=tuple(fixed))
    z = np.where(np.abs(mn) > np.abs(mx), mn, mx)                         # axes left: (min(xdim, ydim), max(...))
    if ydim > xdim:
        z = z.T                                                           # rows = y
    key = os.path.abspath(expdir)
    if key not in _NOISE:
        _NOISE[key] = noise(data)
    ax, ay = axes[xdim], axes[ydim]
    return dict(z=np.round(z.astype(np.float64), 1).tolist(), x=[ax.hi_ppm, ax.hi_ppm - ax.dppm * (ax.n - 1)], y=[ay.hi_ppm, ay.hi_ppm - ay.dppm * (ay.n - 1)],
                xdim=xdim, ydim=ydim, xlabel="%s %s" % (DIM_NAMES[xdim], ax.label), ylabel="%s %s" % (DIM_NAMES[ydim], ay.label),
                fixed=[dict(dim=d, name=DIM_NAMES[d], label=axes[d].label, ppm=round(_ppm(axes[d], idx[d]), 4), index=int(idx[d]), n=int(axes[d].n), step=float(axes[d].dppm),
                            hi=float(axes[d].hi_ppm)) for d in fixed],
                labels=[a.label for a in axes], noise=_NOISE[key], max=float(np.abs(z).max()), job=os.path.basename(expdir.rstrip("/")), half=int(half))


def max_pos(expdir: str) -> List[float]:
    """the ppm (F1..F4) of the tallest point of the cube (where the plane viewer starts)"""
    data, axes = _cube(expdir)
    k = np.unravel_index(int(np.argmax(data)), data.shape)
    return [_ppm(axes[d], int(k[d])) for d in range(4)]
