"""Uniformly sampled 3D processing (HN-detected triple-resonance, e.g. HNCO), after the NMRPipe recipe

    F3 (1H):  SOL SP ZF FT PS(-di) EXT          ->  F2 (15N): LP SP ZF FT PS(-di) REV POLY
    ->  F1 (13C): LP SP ZF FT PS(-di) POLY      (and POLY on the 1H dimension)

Layout of the Bruker ``ser`` (verified on a 3D HNCO of ubiquitin, see CHANGELOG): the rows run ``row = i3 * TD2 + i2`` with the
second dimension (acqu2s, here 15N) innermost, and each indirect dimension alternates cos / sin rows (States or States-TPPI).
The whole cube is held in memory, which is fine for the sizes of a uniform 3D (about 100 MB after zero filling).

The in-memory time-domain layout is ``(n3, 2, n2, 2, nx)`` complex: [t3, cos/sin of dim 3, t2, cos/sin of dim 2, t_direct].
"""
from __future__ import annotations

import os

import numpy as np

from . import funcs as f
from .bruker import (_label, digital_filter_delay, read_jcamp, read_ser, remove_group_delay)
from .core import Axis, Spectrum
from .parallel import Arena, get, slabs

GD_SIGN = -1.0             # direction of the group-delay phase (checked on the HNCO test set)

# LP and POLY are off by default: the usual way of working is to check the three dimensions on planes and the projections first, and to turn
# LP and POLY on for the final cube (they are what makes the full run slow).
DEFAULTS3D = dict(
    gd_sign=GD_SIGN,
    sol=dict(on=True, fl=16, shape=2),
    f3=dict(sp=dict(off=0.5, end=0.98, pow=2.0, c=0.5), zf=2, p0=0.0, p1=0.0, ext=[10.2, 5.8]),
    f2=dict(lp=dict(on=False, order=8, pred=0, fb=True), sp=dict(off=0.5, end=0.98, pow=1.0, c=0.5), zf=2, p0=0.0, p1=0.0, rev="auto", poly=False),
    f1=dict(lp=dict(on=False, order=8, pred=0, fb=True), sp=dict(off=0.5, end=0.98, pow=1.0, c=0.5), zf=2, p0=0.0, p1=0.0, poly=False),
    poly_order=1,          # order of the POLY baseline correction, done as the LAST step on the finished cube: 1 (default), 2 or 4
    ref=dict(on=False, temp=None, water_obs=None, water_ref=None),     # ppm referencing from water + temperature (reference.py), as in the 2D
)


POLY_ORDERS = (1, 2, 4)            # the orders offered for the baseline correction of the finished 3D cube (default 1, first)


def merged3d(params=None) -> dict:
    import json
    p = json.loads(json.dumps(DEFAULTS3D))
    for k, v in (params or {}).items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            for kk, vv in v.items():
                if isinstance(vv, dict) and isinstance(p[k].get(kk), dict):
                    p[k][kk].update(vv)
                else:
                    p[k][kk] = vv
        else:
            p[k] = v
    if int(p.get("poly_order", 1)) not in POLY_ORDERS:
        raise ValueError("POLY order must be one of " + ", ".join(str(o) for o in POLY_ORDERS))
    p["poly_order"] = int(p.get("poly_order", 1))
    return p


def is_3d(expdir: str) -> bool:
    """A true 3D: an ``acqu3s`` with two indirect dimensions whose rows fill ``ser`` completely (TD2 x TD3 rows) and a quadrature
    FnMODE on both. A pseudo-3D stack of planes (see ``bruker.stack_info``) has a delay list and no acquisition mode in the 3rd dimension."""
    try:
        a2 = read_jcamp(os.path.join(expdir, "acqu2s"))
        a3 = read_jcamp(os.path.join(expdir, "acqu3s"))
        a1 = read_jcamp(os.path.join(expdir, "acqus"))
    except OSError:
        return False
    td2, td3 = int(a2.get("TD", 0) or 0), int(a3.get("TD", 0) or 0)
    if td2 < 2 or td3 < 2 or int(a3.get("FnMODE", 0) or 0) not in (3, 4, 5, 6) or int(a2.get("FnMODE", 0) or 0) not in (3, 4, 5, 6):
        return False
    ser = os.path.join(expdir, "ser")
    return os.path.exists(ser) and os.path.getsize(ser) >= td2 * td3 * int(a1["TD"]) * 4 // 1


def nus_info(expdir: str):
    """A non-uniformly sampled 3D: ``ser`` holds only the sampled (t1, t2) points, ``TD`` of the third dimension is 1 and ``NusTD`` gives the full grid; the
    sampled points are in the ``nuslist`` file. Returns dict(grid=(n2, n3) complex points, sampled=n, rows, td=(td2, td3), amount) or None when the
    experiment is not such a 3D. Pheasant NMR does not reconstruct these yet (``is_3d`` is False for them)."""
    try:
        a1 = read_jcamp(os.path.join(expdir, "acqus"))
        a2 = read_jcamp(os.path.join(expdir, "acqu2s"))
        a3 = read_jcamp(os.path.join(expdir, "acqu3s"))
    except OSError:
        return None
    n2, n3 = int(a2.get("NusTD", 0) or 0), int(a3.get("NusTD", 0) or 0)
    td2, td3 = int(a2.get("TD", 0) or 0), int(a3.get("TD", 0) or 0)
    if n2 < 2 or n3 < 2 or (td2 == n2 and td3 == n3):
        return None
    a4f = os.path.join(expdir, "acqu4s")
    if os.path.isfile(a4f):                                          # a 4D (a fourth dimension that evolves): the tab 4D spectra reconstructs it, not the 3D code
        a4 = read_jcamp(a4f)
        if int(a4.get("TD", 0) or 0) > 1 or int(a4.get("NusTD", 0) or 0) > 1:
            return None
    lst = os.path.join(expdir, "nuslist")
    sampled = None
    if os.path.isfile(lst):
        with open(lst, errors="replace") as fh:
            sampled = sum(1 for ln in fh if ln.strip())
    ser = os.path.join(expdir, "ser")
    rows = os.path.getsize(ser) // (int(a1.get("TD", 0) or 1) * 4) if os.path.isfile(ser) else None
    return dict(grid=(n2 // 2, n3 // 2), sampled=sampled, rows=rows, td=(td2, td3), nus_td=(n2, n3), amount=a1.get("NusAMOUNT"), nuslist=lst if sampled else None)


def _indirect_axis(acq: dict, n: int) -> Axis:
    sfo = float(acq["SFO1"])
    return Axis(label=_label(acq.get("NUC1", "")), n=n, td=n, sw_hz=float(acq["SW_h"]), obs_mhz=sfo,
                car_ppm=float(acq["O1"]) / sfo, domain="time")


def _split_quadrature(fid: np.ndarray, mode: int, axis: int) -> np.ndarray:
    """Rows along ``axis`` -> (complex points, 2, ...) with the cos / sin components in a new axis right after it."""
    fid = np.moveaxis(fid, axis, 0)
    if mode == 6:                                          # echo-antiecho: cos = A + B, sin = i (A - B)
        a, b = fid[0::2], fid[1::2]
        cos, sin = a + b, 1j * (a - b)
    else:                                                  # States / States-TPPI
        cos, sin = fid[0::2].copy(), fid[1::2].copy()
        if mode == 5:                                      # States-TPPI: every second complex point is negated
            cos[1::2] *= -1
            sin[1::2] *= -1
    out = np.stack([cos, sin], axis=1)                     # (n, 2, ...)
    return out


def read_bruker_3d(expdir: str, carrier_ppm=None, shift: str = "phase") -> Spectrum:
    """Read a uniform 3D Bruker experiment: data ``(n3, 2, n2, 2, nx)`` complex, axes ``[ax3, ax2, ax_x]``.

    ``shift`` says how the digital-filter group delay of the direct dimension is removed: ``"phase"`` (NMRPipe: the FID is kept as recorded,
    window and zero-fill see all points, and a linear phase of 360 x grpdly degrees is applied after the FT, see ``process_3d``) or
    ``"time"`` (the FID is advanced by grpdly points and the wrapped tail dropped, as the 2D path does)."""
    ser, acqus, acqu2s = read_ser(expdir)
    acqu3s = read_jcamp(os.path.join(expdir, "acqu3s"))
    td2, td3 = int(acqu2s["TD"]), int(acqu3s["TD"])
    for t2, t3 in ((td2, td3 + 1), (td2 + 1, td3)):                                # an odd TD written by TopSpin;
        if ser.shape[0] != td2 * td3 and ser.shape[0] == t2 * t3 and (t3 % 2 == 0 and t2 % 2 == 0):      # the rows recorded are the even number (complex pairs)
            td2, td3 = t2, t3
    if ser.shape[0] != td2 * td3:
        raise ValueError(f"{ser.shape[0]} rows in ser, expected TD2 x TD3 = {td2} x {td3}")
    grp = digital_filter_delay(acqus)
    fid = remove_group_delay(ser, grp) if shift == "time" else ser
    if int(acqus.get("AQSEQ", 0) or 0) == 1:                                      # acquisition order 312, the acqu3s dimension is the inner loop
        fid = fid.reshape(td2, td3, fid.shape[-1]).transpose(1, 0, 2)              # row = i2 * td3 + i3
    else:
        fid = fid.reshape(td3, td2, fid.shape[-1])                                # order 321: row = i3 * td2 + i2
    m2, m3 = int(acqu2s.get("FnMODE", 5)), int(acqu3s.get("FnMODE", 5))
    d = _split_quadrature(fid, m2, 1)                                            # (n2, 2, td3, nx)
    d = _split_quadrature(np.moveaxis(d, 2, 0).reshape(td3, -1), m3, 0)          # (n3, 2, n2*2*nx)
    n3, n2 = d.shape[0], td2 // 2 if m2 != 6 else td2 // 2
    d = d.reshape(n3, 2, n2, 2, -1)
    sfo = float(acqus["SFO1"])
    car = carrier_ppm if carrier_ppm is not None else float(acqus["O1"]) / sfo
    nx = d.shape[-1]
    ax_x = Axis(label=_label(acqus.get("NUC1", "1H")), n=nx, td=nx, sw_hz=float(acqus["SW_h"]), obs_mhz=sfo, car_ppm=car, domain="time", grpdly=grp if shift != "time" else 0.0)
    meta = dict(te=float(acqus["TE"]) if acqus.get("TE") else None, pulprog=str(acqus.get("PULPROG", "")), grpdly=grp, td2=td2, td3=td3, mode2=m2, mode3=m3, solvent=str(acqus.get("SOLVENT", "")),
                aqseq=int(acqus.get("AQSEQ", 0) or 0))
    return Spectrum(d, [_indirect_axis(acqu3s, n3), _indirect_axis(acqu2s, n2), ax_x], meta)


def _amide_peaks(proj: np.ndarray, ax_h: Axis, max_peaks: int = 300):
    """Indices (row, col) of the strongest maxima of an H-N projection (rows 15N, columns 1H) in the amide region."""
    from scipy.ndimage import maximum_filter
    noise = np.median(np.abs(proj)) / 0.6745 + 1e-30
    hlo, hhi = ax_h.ppm_to_pt(10.2), ax_h.ppm_to_pt(6.0)
    reg = np.zeros_like(proj, dtype=bool)
    reg[:, max(0, hlo):hhi + 1] = True
    mx = (proj == maximum_filter(proj, size=5)) & (proj > 8 * noise) & reg
    idx = np.argwhere(mx)
    return idx[np.argsort(proj[mx])[::-1][:max_peaks]]


def _score_15n(rows: np.ndarray, ax_n: Axis, n_rows: int):
    """Log-likelihood of the 15N shifts of peaks at ``rows`` under the amide prior, as they are and mirrored (axis order reversed)."""
    from .orient import _logp_15n
    as_is = ax_n.hi_ppm - rows * ax_n.dppm
    rev = ax_n.hi_ppm - (n_rows - 1 - rows) * ax_n.dppm
    return float(_logp_15n(as_is).sum()), float(_logp_15n(rev).sum())


def check_15n_orientation(spec: Spectrum, max_peaks: int = 300) -> dict:
    """Judge from the H-N projection of the finished cube whether the 15N axis is mirrored: the amide 15N shifts of proteins cluster
    around 120 ppm (``orient`` prior). Returns dict(mirrored=bool|None, score_as_is, score_mirrored, peaks); None with too few peaks."""
    ax_n, ax_h = spec.axes[1], spec.axes[2]
    idx = _amide_peaks(spec.data.max(axis=0), ax_h, max_peaks)
    if len(idx) < 8:
        return dict(mirrored=None, score_as_is=None, score_mirrored=None, peaks=len(idx))
    a, b = _score_15n(idx[:, 0], ax_n, spec.data.shape[1])
    return dict(mirrored=bool(b > a), score_as_is=a, score_mirrored=b, peaks=len(idx))


def decide_rev(c: np.ndarray, ax_n: Axis, ax_h: Axis) -> tuple:
    """REV for the 15N dimension is decided from the data: nothing in the acquisition files says whether it came out mirrored, and it differs
    between experiments. ``c`` is (n3, 2, nx, N2) after the 15N transform; the first 13C point (cos and sin) gives an H-N plane. Returns
    (rev, evidence dict); with too few peaks no REV and ``evidence["peaks"] < 8``."""
    plane = np.sqrt(c[0, 0] ** 2 + c[0, 1] ** 2).T                # (N2, nx)
    idx = _amide_peaks(plane, ax_h)
    if len(idx) < 8:
        return False, dict(peaks=len(idx))
    a, b = _score_15n(idx[:, 0], ax_n, plane.shape[0])
    return bool(b > a), dict(peaks=len(idx), score_as_is=a, score_reversed=b)


def plane_spectrum(spec: Spectrum, which: str) -> Spectrum:
    """A 2D hypercomplex plane of the time-domain cube for phasing with the ordinary 2D tools: ``"f2f3"`` = 1H x 15N at the first 13C point,
    ``"f1f3"`` = 1H x 13C at the first 15N point. The group delay is kept in the FID and applied as a phase after the FT (``meta["gd_phase"]``,
    see ``pipeline.direct_ft``), so the phases found here are the ones the cube needs."""
    d = spec.data                                           # (n3, 2, n2, 2, nx)
    ax3, ax2, axx = spec.axes
    if which == "f2f3":
        data, axes = d[0, 0], [ax2, axx]                    # (n2, 2, nx)
    elif which == "f1f3":
        data, axes = d[:, :, 0, 0, :], [ax3, axx]           # (n3, 2, nx)
    else:
        raise ValueError("plane must be 'f2f3' or 'f1f3'")
    return Spectrum(np.ascontiguousarray(data), [a.copy() for a in axes], dict(spec.meta, gd_phase=True))


def params_from_planes(pa: dict, pb: dict = None, rev="auto", lp=False, poly=False, poly_order=1) -> dict:
    """3D parameters from what was set on the two planes: the 1H phase and the 15N phase come from the 1H x 15N plane ``pa`` (2D parameters:
    p0, p1 direct; p0_2, p1_2 indirect), the 13C phase from the 1H x 13C plane ``pb``; ``rev`` is "auto", True or False."""
    pb = pb or {}
    out = dict(sol=dict(pa.get("sol") or {}),
               f3=dict(p0=float(pa.get("p0", 0.0)), p1=float(pa.get("p1", 0.0)), ext=list(pa["ext"]) if pa.get("ext") else None),
               f2=dict(p0=float(pa.get("p0_2", 0.0)), p1=float(pa.get("p1_2", 0.0)), rev=rev, lp=dict(on=bool(lp)), poly=bool(poly)),
               f1=dict(p0=float(pb.get("p0_2", 0.0)), p1=float(pb.get("p1_2", 0.0)), lp=dict(on=bool(lp)), poly=bool(poly)),
               poly_order=POLY_ORDERS[0] if int(poly_order) not in POLY_ORDERS else int(poly_order))
    return out


def _on_last(arr: np.ndarray, ax: Axis, fn, *a, **kw):
    """Apply a ``funcs`` function (which acts on the last axis) to an array, giving it the axis ``ax``."""
    s = fn(Spectrum(arr, [ax.copy()]), *a, **kw)
    return s.data, s.axes[-1]


# ---------------------------------------------------------------------------------------------------------------------------------
# Processing in slabs (see parallel.py). Every step of the recipe acts on independent lines, so a slab of lines gives the same numbers as the
# whole array. Three stages, each reading one array and writing the next, the zero-filled complex cube is never held as a whole:
#   stage 1 (1H):  raw (n3, 2, n2, 2, nx) complex   -> A (n3, 2, nx', n2) complex      slabs of 13C increments
#   stage 2 (15N): A                                  -> B (n3, 2, nx', N2) real         slabs of 13C increments
#   stage 3 (13C): B                                  -> out (N3, N2, nx') real float32  blocks of 1H points
# The intermediate arrays A and B are kept in single precision ("single", the default) or in double precision ("double").

def _stage1(raw, A, i0, i1, p, axx0):
    """1H dimension for the 13C increments i0:i1: SOL SP ZF FT PS(di) EXT, then the cos / sin parts of 15N are combined to complex."""
    d = np.array(get(raw)[i0:i1])
    axx = axx0.copy()
    q = p["f3"]
    if p["sol"]["on"]:
        d, axx = _on_last(d, axx, f.sol, p["sol"]["fl"], p["sol"]["shape"])
    d, axx = _on_last(d, axx, f.apod, **q["sp"])
    d, axx = _on_last(d, axx, f.zf, factor=q["zf"])
    d, axx = _on_last(d, axx, f.ft)
    d, axx = _on_last(d, axx, f.ps, q["p0"], q["p1"] + p["gd_sign"] * 360.0 * axx.grpdly, di=True)
    if q["ext"]:
        d, axx = _on_last(d, axx, f.ext, q["ext"][0], q["ext"][1])
    c = d[:, :, :, 0, :] + 1j * d[:, :, :, 1, :]            # (s, 2, n2, nx')
    c = np.moveaxis(c, 2, -1)                               # (s, 2, nx', n2)
    if A is None:
        return c, axx
    get(A)[i0:i1] = c
    return axx


def _stage2_transform(c, ax2, q):
    """15N dimension of a slab (s, 2, nx', n2) complex: LP SP ZF FT PS(di) -> real (s, 2, nx', N2)."""
    if q["lp"]["on"]:
        c, ax2 = _on_last(c, ax2, f.lp, q["lp"]["pred"], q["lp"]["order"], q["lp"]["fb"])
    c, ax2 = _on_last(c, ax2, f.apod, **q["sp"])
    c, ax2 = _on_last(c, ax2, f.zf, factor=q["zf"])
    c, ax2 = _on_last(c, ax2, f.ft)
    c, ax2 = _on_last(c, ax2, f.ps, q["p0"], q["p1"], di=True)
    return c, ax2


def _stage2_finish(c, ax2, axx, q, rev):
    """REV of the 15N dimension on a slab after ``_stage2_transform``. (The POLY baseline is not done here: the 13C dimension is still a time-domain
    dimension, and a baseline that is fitted separately to every increment does not survive the 13C transform; see ``_poly_final``.)"""
    if rev:
        c, ax2 = _on_last(c, ax2, f.rev)
    return c, ax2


def _stage2(A, B, i0, i1, p, ax2_0, axx, rev):
    c = np.array(get(A)[i0:i1])
    q = p["f2"]
    c, ax2 = _stage2_transform(c, ax2_0.copy(), q)
    c, ax2 = _stage2_finish(c, ax2, axx, q, rev)
    get(B)[i0:i1] = c
    return ax2


def _poly_final(out, axis, a, b, order):
    """POLY baseline along ``axis`` of the finished cube ``out`` (13C, 15N, 1H), for the lines whose position in the first other axis is a:b
    (the second other axis is whole): every line is a real spectrum of one dimension, as in the NMRPipe recipe (POLY -auto after the last FT, in
    every dimension)."""
    cube = get(out)
    sl = [slice(None)] * 3
    sl[1 if axis == 0 else 0] = slice(a, b)
    blk = np.asarray(cube[tuple(sl)], np.float64)
    moved = np.moveaxis(blk, axis, -1)
    flat, _ = f.poly_rows(moved.reshape(-1, moved.shape[-1]), order)
    cube[tuple(sl)] = np.moveaxis(flat.reshape(moved.shape), -1, axis).astype(cube.dtype)


def _stage3(B, out, a, b, p, ax3_0):
    """13C dimension for the 1H points a:b: LP SP ZF FT PS(di) -> real, written to ``out[:, :, a:b]`` as (N3, N2, nx')."""
    c = np.array(get(B)[:, :, a:b, :])                      # (n3, 2, blk, N2)
    z = c[:, 0] + 1j * c[:, 1]                              # (n3, blk, N2)
    z = np.moveaxis(z, 0, -1)                               # (blk, N2, n3)
    ax3 = ax3_0.copy()
    q = p["f1"]
    if q["lp"]["on"]:
        z, ax3 = _on_last(z, ax3, f.lp, q["lp"]["pred"], q["lp"]["order"], q["lp"]["fb"])
    z, ax3 = _on_last(z, ax3, f.apod, **q["sp"])
    z, ax3 = _on_last(z, ax3, f.zf, factor=q["zf"])
    z, ax3 = _on_last(z, ax3, f.ft)
    z, ax3 = _on_last(z, ax3, f.ps, q["p0"], q["p1"], di=True)
    get(out)[:, :, a:b] = np.transpose(z, (2, 1, 0))
    return ax3


def process_3d(spec: Spectrum, params=None, progress=None, stop=None, workers=None, precision="single", cancel=None) -> Spectrum:
    """Fourier-transform the three dimensions; returns a real ``Spectrum`` ``(n3, n2, nx)`` with axes [13C, 15N, 1H]
    (same order as ``pipe2ucsf``: last = direct).

    ``workers``: processes to use (None = ``parallel.default_workers()``: half of the cores; 1 = no extra processes). The work is done in slabs
    (see the comment above), so the memory use is a small multiple of the input, not of the zero-filled cube. ``precision``: "single" keeps the
    intermediate arrays in 32 bit (about 1e-7 relative, as the output file), "double" in 64 bit."""
    from .calibration import shifted, normalize, DIMS
    from .reference import apply_ref_dict
    spec = apply_ref_dict(spec, (params or {}).get("ref"))            # water + temperature referencing (15N and 13C follow the 1H zero): the same as the 2D, before the confirmed offsets
    offsets = normalize(dict(offsets=(params or {}).get("calibration")))["offsets"]
    spec = shifted(spec, [offsets[d] for d in DIMS])
    d, (ax3, ax2, axx) = spec.data, spec.axes

    def build(ar, say, stage_progress, cdt, p):
        W = ar.workers
        raw = ar.put(d) if W > 1 else ("mem", d)
        # -- stage 1, 1H: the first slab here (it gives the size and the axis), the others on the workers
        say("direct dimension (1H)")
        n3 = d.shape[0]
        sl = slabs(n3, W)
        c0, axx_out = _stage1(raw, None, sl[0][0], sl[0][1], p, axx)
        A = ar.empty((n3,) + c0.shape[1:], cdt)
        get(A)[sl[0][0]:sl[0][1]] = c0
        ar.map(_stage1, [(raw, A, i0, i1, p, axx) for i0, i1 in sl[1:]], on_done=stage_progress("direct dimension (1H)"))
        ar.free(raw)
        return A, axx_out, ax3, ax2
    return _run_3d(spec.meta, build, params, progress, stop, workers, precision, cancel=cancel)


def _run_3d(meta, build, params, progress, stop, workers, precision, extra_steps=(), cancel=None):
    """The common frame of the uniform and the NUS 3D: ``build(ar, say, stage_progress, cdt, p)`` does the 1H transform (and, for NUS, the
    reconstruction) and returns (A, axx_out, ax3, ax2): the shared array A (13C increments, cos / sin of 13C, 1H, 15N) complex, the 1H axis after the
    transform and the time-domain axes of 13C and 15N; this function then runs the 15N and the 13C stages."""
    p = merged3d(params)
    cdt, rdt = (np.complex64, np.float32) if precision == "single" else (np.complex128, np.float64)

    # progress: ``progress(message, fraction 0..1)``; the long steps (LP, POLY) report from inside, the others by step
    plan = [("direct dimension (1H)", 1.0)] + [tuple(e) for e in extra_steps]
    if p["f2"]["lp"]["on"]:
        plan.append(("15N linear prediction", 4.0))
    plan.append(("15N transform", 1.0))
    if p["f1"]["lp"]["on"]:
        plan.append(("13C linear prediction", 5.0))
    plan.append(("13C transform", 1.0))
    if p["f2"]["poly"] or p["f1"]["poly"]:
        plan.append(("baseline correction (POLY, after the last transform)", 6.0))
    plan.append(("15N orientation check", 0.2))
    total, names = sum(w for _, w in plan), [n for n, _ in plan]
    cum = [sum(w for _, w in plan[:i]) for i in range(len(plan))]

    def say(name, sub=0.0):
        if progress:
            i = names.index(name)
            progress(name, (cum[i] + plan[i][1] * min(max(sub, 0.0), 1.0)) / total)

    def stage_progress(*cands):
        """``on_done(k, n)`` for a stage made of the steps ``cands`` (those switched on): the slabs run all the steps of the stage, so the
        message walks through the steps in proportion to their weight while the slabs are finished."""
        items = [(c, plan[names.index(c)][1]) for c in cands if c in names]
        wsum = sum(w for _, w in items)

        def on_done(k, n):
            f_ = k / n
            acc = 0.0
            for nm, w in items:
                if f_ * wsum <= acc + w + 1e-12:
                    say(nm, (f_ * wsum - acc) / w)
                    return
                acc += w
            say(items[-1][0], 1.0)
        return on_done

    with Arena(workers, cancel=cancel) as ar:
        W = ar.workers
        A, axx_out, ax3, ax2 = build(ar, say, stage_progress, cdt, p)
        n3 = get(A).shape[0]
        sl = slabs(n3, W)
        # -- stage 2, 15N. REV is decided on the first 13C increment, before the other slabs are run
        q = p["f2"]
        a0 = np.array(get(A)[sl[0][0]:sl[0][1]])
        t0, ax2_out = _stage2_transform(a0, ax2.copy(), q)
        evidence = None
        if q["rev"] == "auto" and ax2.label == "15N":
            rev, evidence = decide_rev(t0, ax2_out, axx_out)
        elif q["rev"] == "auto":                       # the decision is the 15N prior of a protein (amide region); it means nothing for another nucleus in F2
            rev, evidence = False, dict(peaks=0, note=f"F2 is {ax2.label}, not 15N: no automatic decision, the axis is kept as transformed (choose REV by hand if it is mirrored)")
        else:
            rev = bool(q["rev"])
        t0, ax2_out = _stage2_finish(t0, ax2_out.copy(), axx_out, q, rev)
        B = ar.empty((n3,) + t0.shape[1:], rdt)
        get(B)[sl[0][0]:sl[0][1]] = t0
        del t0, a0
        prog2 = stage_progress("15N linear prediction", "15N transform")
        ar.map(_stage2, [(A, B, i0, i1, p, ax2, axx_out, rev) for i0, i1 in sl[1:]], on_done=prog2)
        ar.free(A)
        if stop == "f2":                                    # for stage-by-stage checks: the cube after the 1H and 15N transforms
            return Spectrum(np.array(get(B)), [ax3, ax2_out, axx_out], dict(meta))
        # -- stage 3, 13C: blocks of 1H points; the first block here
        nxp = get(B).shape[2]
        blocks = slabs(nxp, W)
        N2 = get(B).shape[-1]
        n_in = n3 + ((p["f1"]["lp"]["pred"] or n3) if p["f1"]["lp"]["on"] else 0)      # points after linear prediction
        axp = ax3.copy()
        axp.n = axp.td = n_in
        n3z = f.zf(Spectrum(np.zeros((1, n_in), dtype=complex), [axp]), factor=p["f1"]["zf"]).data.shape[-1]       # points after zero filling
        out = ar.empty((n3z, N2, nxp), rdt)
        prog1 = stage_progress("13C linear prediction", "13C transform")
        axes3 = ar.map(_stage3, [(B, out, a, b, p, ax3) for a, b in blocks], on_done=prog1)
        ax3_out = axes3[0]
        ar.free(B)
        if p["f2"]["poly"] or p["f1"]["poly"]:                  # POLY as the last step, on every line of the finished cube (1H, 15N, 13C)
            pname = "baseline correction (POLY, after the last transform)"
            order_ = int(p.get("poly_order", 1))
            passes = ([(2, n3z), (1, n3z)] if p["f2"]["poly"] else []) + ([(0, N2)] if p["f1"]["poly"] else [])
            for i, (axis_, n_) in enumerate(passes):
                ar.map(_poly_final, [(out, axis_, a, b, order_) for a, b in slabs(n_, W)],
                       on_done=lambda k, m, i=i: say(pname, (i + k / m) / len(passes)))
        res = Spectrum(np.array(get(out), dtype=np.float32), [ax3_out, ax2_out, axx_out], dict(meta))
    res.meta["rev15n"] = rev
    res.meta["rev_evidence"] = evidence
    say("15N orientation check")
    if ax2_out.label.upper() == "15N":
        res.meta["orientation"] = check_15n_orientation(res)
    if progress:
        progress("done", 1.0)
    return res
