"""Reconstruction of a Bruker 4D NUS experiment: transform the direct dimension, reconstruct the three indirect dimensions by IST (PyTorch; GPU when available) and write the 4D cube.

Conventions of the Bruker data that the reader assumes:
* ``nuslist``: three integers per line, the complex-point indices along acqu2s, acqu3s and acqu4s.
* ``ser``: 8 rows per line of the nuslist; the rows of one point run fastest over acqu2s (echo / antiecho), then acqu3s, then acqu4s (``hypercomplex.QUAD_ORDER = (0, 1, 2)``).
* FnMODE echo-antiecho for acqu2s, States-TPPI for acqu3s and acqu4s. The indirect phases are taken as zero.

Steps
  1. ``read`` the experiment (parameters, schedule, rows).
  2. Echo-antiecho / States-TPPI to cos / sin components (``hypercomplex.rows_to_components``), then the direct dimension: window, zero fill, FT, phase (automatic on the first
     sampled point unless given), real part, the 1H range kept.
  3. ``hypercomplex.to_complex_tensors``: 4 complex tensors per sampled point; IST per batch of 1H points:
        Y = X + 1/4 sum_s A_s^H (M (Z_s - A_s X)); X = Y max(0, 1 - T / |Y|); T = gamma T
     A_s: inverse FFT along acqu2s, inverse (s = +1) or forward (s = -1) FFT along acqu3s and acqu4s, cut to the acquired grid (unitary FFTs).
  4. The spectrum: the reconstructed time domain on the acquired grid, a squared sine-bell window per indirect dimension, zero filled to the frequency grid, 1/4 sum of the adjoints;
     the points are put in the order of ``funcs.ft`` (point 0 = highest ppm).
Output: ``Spectrum`` with data (acqu4s, acqu3s, acqu2s, direct) real float32 and the four axes.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Dict, Optional

import numpy as np

from . import hypercomplex as HC
from .schedule import read_nuslist

DEFAULTS = dict(itr=400, gamma=None, final=1e-4, batch=64, zf=2, h_range=None, p0=None, p1=None, device="auto", window_pow=2.0, ext=None, ref=None, poly=None)
# ref: water + temperature referencing of all four axes (reference.py, as the 2D / 3D): dict(on, temp (K; default TE of acqus), water_obs, water_ref); 15N / 13C follow the 1H zero
# through the IUPAC ratios (the 4D were on the nominal Bruker carriers, 13C about 2.6 ppm from the referenced 13C-HSQC of the project)
# poly: automatic polynomial baseline of the direct dimension after IST (funcs.poly_rows, as POLY of the 2D / 3D): dict(order) or None
# ext: (acqu2s, acqu3s, acqu4s) factors of the time domain of each indirect dimension: the grid is made ``ext`` times longer and the points beyond the measured
# grid are left to IST like any unsampled point (the NUS counterpart of linear prediction; the 3D NUS 'time domain x2' does the same); sharper peaks, a larger file


def _next_pow2(n: int) -> int:
    k = 1
    while k < n:
        k *= 2
    return k


H_RANGE = {"15N": (10.2, 5.8), "13C": (6.0, -0.5)}       # the detected 1H kept in the output: an amide (F3 = 15N) or a proton on carbon (F3 = 13C; IC68 job 16)


def default_h_range(f3_nucleus: str):
    """the 1H range of the direct dimension kept by default: the detected proton sits on the nucleus of F3 (acqu2s)"""
    n = str(f3_nucleus or "").strip("<>")
    return list(H_RANGE.get(n, H_RANGE["15N"]))


def read(expdir: str) -> Dict:
    """Parameters, schedule and rows of a 4D NUS experiment."""
    from ..bruker import read_ser, read_jcamp
    ser, a1, a2 = read_ser(expdir)
    a3 = read_jcamp(os.path.join(expdir, "acqu3s"))
    a4 = read_jcamp(os.path.join(expdir, "acqu4s"))
    nl_file = os.path.join(expdir, "nuslist")
    if not os.path.isfile(nl_file):
        raise ValueError("no nuslist: this 4D is not a NUS experiment")
    nl = read_nuslist(nl_file, 3)
    grid = tuple(int(a.get("NusTD", 0) or 0) // 2 for a in (a2, a3, a4))
    if min(grid) < 2:
        raise ValueError("NusTD of the indirect dimensions is missing or too small: %s" % (grid,))
    if (nl.max(axis=0) >= np.array(grid)).any():
        raise ValueError("the nuslist has indices outside the grid %s (NusTD / 2)" % (grid,))
    if ser.shape[0] != 8 * len(nl):
        raise ValueError("%d rows in ser for %d points of the nuslist: 8 rows per point are expected" % (ser.shape[0], len(nl)))
    modes = tuple(int(a.get("FnMODE", 5)) for a in (a2, a3, a4))
    return dict(ser=ser, nl=nl, grid=grid, modes=modes, acqus=a1, acqu=(a2, a3, a4), pulprog=str(a1.get("PULPROG", "")))


def _direct(c: np.ndarray, a1: dict, p0, p1, zf: int, h_range, window=None):
    """Direct dimension of the components ``c`` (n, 2, 2, 2, nx) complex FIDs -> real (n, 2, 2, 2, nx') and the axis; phase automatic on c[0, 0, 0, 0] when p0 is None."""
    from ..core import Axis, Spectrum
    from .. import funcs as f, threed
    sfo = float(a1["SFO1"])
    grp = threed.digital_filter_delay(a1)
    ax = Axis(label=threed._label(a1.get("NUC1", "1H")), n=c.shape[-1], td=c.shape[-1], sw_hz=float(a1["SW_h"]), obs_mhz=sfo, car_ppm=float(a1["O1"]) / sfo, domain="time", grpdly=grp)
    sp = window or dict(type="sp", off=0.5, end=0.98, pow=1.0, c=0.5)
    s = Spectrum(c.reshape(-1, c.shape[-1]), [ax])
    s = f.ft(f.zf(f.apod(s, **sp), factor=zf))
    gd = threed.GD_SIGN * 360.0 * grp
    auto = p0 is None
    if auto:
        p0, p1 = _phase_positive(s, gd, h_range)
    s = f.ps(s, p0, (p1 or 0.0) + gd, di=True)
    if h_range:
        s = f.ext(s, max(h_range), min(h_range))
    out = s.data.reshape(c.shape[:-1] + (s.data.shape[-1],)).astype(np.float32)
    return out, s.axes[-1], dict(p0=float(p0), p1=float(p1 or 0.0), auto=auto)


def _phase_positive(s, gd: float, h_range):
    """Direct phase (p0, p1) of the first sampled point (all its peaks are positive in a NOESY: the diagonal) by the least negative share of the real part inside the 1H range:
    a grid over p1 (-720..720 deg) and p0, then a finer grid. ACME (``funcs.autophase_acme``) ran into its +400 deg bound on IC68 job 13 (negative share 0.41; this rule: p1 near -400, 0.01)."""
    row = s.data[0]
    n = len(row)
    k = np.arange(n) / n
    pp = s.axes[-1].ppm_scale()
    lo, hi = (min(h_range), max(h_range)) if h_range else (6.0, 10.5)
    reg = (pp >= lo) & (pp <= hi)
    base = row * np.exp(1j * np.deg2rad(gd * k))

    def neg(p0, p1):
        r = (base * np.exp(1j * np.deg2rad(p0 + p1 * k))).real[reg]
        return -r[r < 0].sum() / (np.abs(r).sum() or 1.0)
    best = min((neg(a0, a1), a0, a1) for a1 in np.arange(-720.0, 721.0, 20.0) for a0 in np.arange(-180.0, 180.0, 4.0))
    _, b0, b1 = best
    best = min((neg(a0, a1), a0, a1) for a1 in np.arange(b1 - 20, b1 + 21, 2.0) for a0 in np.arange(b0 - 6, b0 + 7, 0.5))
    return float((best[1] + 180.0) % 360.0 - 180.0), float(best[2])


def _ops(torch, N, g):
    F, IF = torch.fft.fft, torch.fft.ifft

    def fwd(X, s3, s4):              # (B, N0, N1, N2) -> (B, g0, g1, g2)
        U = IF(X, dim=1, norm="ortho")[:, :g[0]]
        U = (IF if s3 > 0 else F)(U, dim=2, norm="ortho")[:, :, :g[1]]
        return (IF if s4 > 0 else F)(U, dim=3, norm="ortho")[:, :, :, :g[2]]

    def adj(R, s3, s4):              # (B, g0, g1, g2) -> (B, N0, N1, N2)
        S = (F if s4 > 0 else IF)(R, n=N[2], dim=3, norm="ortho")
        S = (F if s3 > 0 else IF)(S, n=N[1], dim=2, norm="ortho")
        return F(S, n=N[0], dim=1, norm="ortho")
    return fwd, adj


SIGNS = ((1, 1), (1, -1), (-1, 1), (-1, -1))          # (s3, s4) for Z[i3, i4] with index 0 = +1, 1 = -1


def ist(Z: np.ndarray, mask: np.ndarray, N, itr: int, gamma: float, window_pow: float = 2.0, device: str = "auto", cancel=None, first_half: bool = True) -> np.ndarray:
    """IST of a batch: ``Z`` (B, 2, 2, g0, g1, g2) complex on the grid (zero where not sampled), ``mask`` (g0, g1, g2) bool -> the windowed, zero-filled spectrum
    (B, N0, N1, N2) complex in FFT order (frequency index 0 = carrier, increasing)."""
    import torch
    if str(device).startswith("cuda:") and torch.cuda.is_available():
        dev = torch.device(device)                                                 # the card the GPU queue gave
    else:
        dev = torch.device("cuda" if (device in ("auto", "cuda", "gpu") and torch.cuda.is_available()) else "cpu")
    B, _, _, g0, g1, g2 = Z.shape
    g = (g0, g1, g2)
    fwd, adj = _ops(torch, N, g)
    M = torch.as_tensor(mask, device=dev)
    Zt = torch.as_tensor(np.ascontiguousarray(Z), dtype=torch.complex64, device=dev) * M
    zs = [Zt[:, (0 if s3 > 0 else 1), (0 if s4 > 0 else 1)] for s3, s4 in SIGNS]
    X = torch.zeros((B,) + tuple(N), dtype=torch.complex64, device=dev)
    A0 = sum(adj(z, s3, s4) for z, (s3, s4) in zip(zs, SIGNS)) * 0.25
    T = A0.abs().amax(dim=(1, 2, 3), keepdim=True)
    T = torch.where(T > 0, T, torch.ones_like(T))
    R = zs
    for it in range(int(itr)):
        if cancel is not None and cancel():
            raise RuntimeError("stopped")
        Y = X + 0.25 * sum(adj(r, s3, s4) for r, (s3, s4) in zip(R, SIGNS))
        a = Y.abs()
        X = Y * torch.clamp(1 - T / torch.clamp(a, min=1e-30), min=0)
        R = [(z - fwd(X, s3, s4)) * M for z, (s3, s4) in zip(zs, SIGNS)]
        T = T * gamma
    # the spectrum: reconstructed time domain on the acquired grid, window (sine bell ** window_pow, start 90 deg) per indirect dimension, zero fill to N
    w = [torch.sin(np.pi / 2 + (np.pi / 2) * torch.arange(n, device=dev) / max(n - 1, 1)).clamp(min=0) ** window_pow for n in g]
    W = w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]
    if first_half:
        W[0, :, :] *= 0.5; W[:, 0, :] *= 0.5; W[:, :, 0] *= 0.5                     # the first point counts half in every dimension (no baseline offset)
    S = 0.25 * sum(adj(fwd(X, s3, s4) * W, s3, s4) for s3, s4 in SIGNS)
    return S.cpu().numpy()


def _ft_order(S: np.ndarray, axis: int) -> np.ndarray:
    """FFT order -> the order of ``funcs.ft`` (fftshift, reversed, rolled by one: point 0 = highest ppm)."""
    return np.roll(np.flip(np.fft.fftshift(S, axes=axis), axis=axis), 1, axis=axis)


def process(expdir: str, opts: Optional[dict] = None, progress: Optional[Callable[[str, float], None]] = None, cancel=None):
    """Read, transform the direct dimension, reconstruct; returns (Spectrum, report)."""
    from ..core import Axis, Spectrum
    from .. import threed
    o = dict(DEFAULTS, **(opts or {}))
    say = progress or (lambda msg, frac: None)
    t0 = time.time()
    say("reading the experiment", 0.0)
    d = read(expdir)
    nl, grid, modes = d["nl"], d["grid"], d["modes"]
    say("echo-antiecho / States-TPPI and the direct dimension", 0.02)
    c = HC.rows_to_components(d["ser"], nl, modes)                                     # (n, 2, 2, 2, nx) complex FIDs
    del d["ser"]
    if not o.get("h_range"):                                                           # by the experiment: amide 1H for NN / CN, aliphatic 1H for CC / NC
        o["h_range"] = default_h_range(d["acqu"][0].get("NUC1", "15N"))
    cr, axx, ph = _direct(c, d["acqus"], o["p0"], o["p1"], int(o["zf"]), o["h_range"])
    del c
    z = HC.to_complex_tensors(cr)                                                       # (n, 2, 2, nx') complex
    del cr
    G, mask = HC.scatter_to_grid(z, nl, grid)                                           # (2, 2, g0, g1, g2, nx')
    del z
    ext = [max(1, int(e)) for e in (o.get("ext") or (1, 1, 1))]
    if any(e > 1 for e in ext):                                                         # a longer time domain: zeros, not sampled, for IST to fill
        pad = [(0, 0), (0, 0)] + [(0, g * (e - 1)) for g, e in zip(grid, ext)] + [(0, 0)]
        G = np.pad(G, pad)
        mask = np.pad(mask, [(0, g * (e - 1)) for g, e in zip(grid, ext)])
    grid_t = tuple(g * e for g, e in zip(grid, ext))
    N = tuple(_next_pow2(int(o["zf"]) * gk) for gk in grid_t)
    if not o.get("gamma"):                     # the threshold falls from the tallest peak to ``final`` of it over the iterations (a NOESY spans 1000:1 and more)
        o["gamma"] = float(o["final"]) ** (1.0 / int(o["itr"]))
    nx = G.shape[-1]
    out = np.zeros((N[2], N[1], N[0], nx), np.float32)                                 # (acqu4s, acqu3s, acqu2s, direct)
    B = int(o["batch"])
    t1 = time.time()
    for x0 in range(0, nx, B):
        x1 = min(nx, x0 + B)
        Zb = np.moveaxis(G[..., x0:x1], -1, 0)                                         # (B, 2, 2, g0, g1, g2)
        S = ist(Zb, mask, N, int(o["itr"]), float(o["gamma"]), float(o["window_pow"]), o["device"], cancel)
        for ax in (1, 2, 3):
            S = _ft_order(S, ax)
        out[:, :, :, x0:x1] = np.transpose(S.real, (3, 2, 1, 0)).astype(np.float32)
        say("IST: %d of %d 1H points" % (x1, nx), 0.05 + 0.9 * x1 / nx)
    axes = []
    for k, acq in zip((2, 1, 0), (d["acqu"][2], d["acqu"][1], d["acqu"][0])):
        a = threed._indirect_axis(acq, N[k])
        a.domain, a.n = "freq", N[k]
        a.dppm = a.sw_ppm / a.n
        a.hi_ppm = a.car_ppm + a.sw_ppm / 2.0
        axes.append(a)
    axes.append(axx)
    ref_rep = None
    if (o.get("ref") or {}).get("on"):                                                # water + temperature referencing (reference.py; the 4D had the nominal carriers)
        from ..reference import apply_ref_dict, settings as ref_settings
        te = float(d["acqus"]["TE"]) if d["acqus"].get("TE") else None
        probe = Spectrum(None, axes, dict(te=te))
        moved = apply_ref_dict(probe, o["ref"])
        st = ref_settings(probe, o["ref"])
        shifts = []
        for a, b in zip(axes, moved.axes):
            dlt = float(b.car_ppm - a.car_ppm)
            a.car_ppm += dlt
            a.hi_ppm += dlt
            shifts.append(round(dlt, 4))
        ref_rep = dict(on=True, temp=st["temp"] if st else te, water_ref=st["water_ref"] if st else None, water_obs=st["water_obs"] if st else None, axis_shift_ppm=shifts)
    poly_rep = None
    if o.get("poly"):                                                                 # POLY baseline of the direct dimension, after IST, slab by slab (F1)
        from ..funcs import poly_rows
        order = int((o["poly"] or {}).get("order", 2)) if isinstance(o["poly"], dict) else 2
        say("POLY baseline of the direct dimension (order %d)" % order, 0.96)
        used = []
        for i in range(out.shape[0]):
            flat, u = poly_rows(out[i].reshape(-1, nx), order)
            out[i] = flat.reshape(out.shape[1:]).astype(np.float32)
            used.append(float(np.mean(u)))
        poly_rep = dict(order=order, dimension="direct", baseline_share=round(float(np.mean(used)), 3))
    import torch
    rep = dict(ref=ref_rep, poly=poly_rep, pulprog=d["pulprog"], h_range=list(o["h_range"]), ext=ext, time_grid=list(grid_t), grid=list(grid), sampled=int(len(nl)), fraction=round(len(nl) / float(np.prod(grid)), 4), modes=list(modes), N=list(N), nx=int(nx),
               direct_phase=ph, itr=int(o["itr"]), gamma=float(o["gamma"]), device=(o["device"] if str(o["device"]).startswith("cuda:") else "cuda") if (str(o["device"]).startswith("cuda") or o["device"] in ("auto", "gpu")) and torch.cuda.is_available() else "cpu",
               seconds_ist=round(time.time() - t1, 1), seconds=round(time.time() - t0, 1), shape=list(out.shape))
    say("done", 1.0)
    return Spectrum(out, axes, dict(nus4d=rep)), rep
