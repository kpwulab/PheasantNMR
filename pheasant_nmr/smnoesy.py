"""Simultaneous 13C / 15N NOESY-HSQC (SM-NOESY; Bruker noesyhsqcgpsismsp3d, Sattler et al. J Biomol NMR 5, 97 (1995)): one cube with both heavy atoms in the same indirect dimension.

Carbon and nitrogen evolve together in t2, each with its own dwell: 13C with in10 = 1 / (2 SW(C)), 15N with in30 / 2 = 1 / (2 SW(N)). The processed cube holds the 13C spectrum on its
13C axis (carrier O2, SW(C)) and, at the same points, the 15N spectrum on a 15N axis (carrier O3, SW(N) = 1 / in30). The job keeps the whole cube (for viewing and phasing, not as an
assignment list); whenever the cube is saved, two jobs beside it are made again:

* ``<job>C``: the 13C part (13C-NOESY-HSQC), the cube cut to the aliphatic side of the detected 1H (<= H_MAX_C);
* ``<job>N``: the 15N part (15N-NOESY-HSQC), the cube cut to the amide side (>= H_MIN_N) and read on the 15N axis; its sign is turned when its strongest points are negative
  (the 15N signals can come with the opposite sign of the 13C ones).

Their raw files are links to the experiment. The cube is cut rather than zeroed, because a zeroed half changes the noise and contrast statistics. The 15N carrier is referenced like
every 15N axis (reference.XI), taking the 1H zero frequency from the 13C axis of the saved cube. A cube whose detected 1H window misses one side cannot give that part; ``refresh`` says so.
"""
import json
import os
import re
from typing import Optional

from . import paths, procutil

PARTS = {"13C": "C", "15N": "N"}
H_MIN_N = 5.5                   # ppm: the 15N part keeps the detected 1H above this (amide H 6 - 11 ppm; NH2 6.5 - 7.8)
H_MAX_C = 5.8                   # ppm: the 13C part keeps the detected 1H below this (aromatic CH are not used)


def _acqus(expdir: str) -> str:
    try:
        return open(os.path.join(expdir, "acqus"), errors="replace").read()
    except OSError:
        return ""


def _param(text: str, name: str) -> Optional[float]:
    m = re.search(r"##\$%s=\s*([-+0-9.eE]+)" % name, text)
    return float(m.group(1)) if m else None


def _array(text: str, name: str):
    m = re.search(r"##\$%s=\s*\(0\.\.\d+\)\s*\n(.*?)\n##" % name, text, re.S)
    return [float(x) for x in m.group(1).split()] if m else []


def part_of(expdir: str) -> Optional[str]:
    """"13C" / "15N" for a part made by ``refresh``, else None"""
    try:
        return json.load(open(os.path.join(paths.out_dir(expdir), "job.json"))).get("sm_part")
    except (OSError, ValueError):
        return None


def is_part(expdir: str) -> bool:
    return part_of(expdir) is not None


def is_sm(expdir: str) -> bool:
    """an SM-NOESY (simultaneous 13C / 15N evolution in one dimension), from the pulse program name and its header; its parts are not"""
    if is_part(expdir):
        return False
    t = _acqus(expdir)
    m = re.search(r"##\$PULPROG=\s*<([^>]*)>", t)
    name = (m.group(1) if m else "").lower()
    if "noesy" not in name:
        return False
    if "sism" in name:
        return True
    for fn in ("pulseprogram", "pulseprogram.precomp"):                  # newer TopSpin keeps only the precompiled copy
        try:
            head = open(os.path.join(expdir, fn), errors="replace").read(4000)
        except OSError:
            continue
        return bool(re.search(r"simultaneous evolution of C-13 and N-15", head, re.I))
    return False


def n15_axis(expdir: str, ax13):
    """the 15N axis that shares the points of the 13C axis ``ax13`` of the saved cube"""
    from .reference import XI
    t = _acqus(expdir)
    IN = _array(t, "IN")
    sfo3 = _param(t, "SFO3")
    if len(IN) <= 30 or not IN[30] or not sfo3:
        raise ValueError("no in30 / SFO3 in acqus: not an SM-NOESY with the Bruker parameters")
    sw_n = 1.0 / IN[30]
    nu0 = ax13.obs_mhz * (1.0 - ax13.car_ppm * 1e-6) / XI["13C"]              # MHz of 1H at 0 ppm, as the 13C axis was referenced
    car_n = (sfo3 - XI["15N"] * nu0) * 1e6 / sfo3
    n = ax13.n
    dppm = sw_n / sfo3 / n
    return ax13.copy(label="15N", sw_hz=sw_n, obs_mhz=sfo3, car_ppm=car_n, hi_ppm=car_n + dppm * n / 2.0, dppm=dppm)


def part_dir(expdir: str, part: str = "15N") -> str:
    base = os.path.abspath(expdir).rstrip("/")
    return os.path.join(os.path.dirname(base), os.path.basename(base) + PARTS[part])


def _cut(cube, hi: float, lo: float):
    """the cube between ``hi`` and ``lo`` ppm of the detected 1H (the last axis), or None when the window misses that side"""
    from .core import Spectrum
    import numpy as np
    h = cube.axes[-1]
    i0 = int(max(0, round((h.hi_ppm - hi) / h.dppm)))
    i1 = int(min(h.n, round((h.hi_ppm - lo) / h.dppm)))
    if i1 - i0 < 16:
        return None
    axes = list(cube.axes)
    hi_new = h.hi_ppm - i0 * h.dppm
    n = i1 - i0
    axes[-1] = h.copy(n=n, sw_hz=h.sw_hz * n / h.n, hi_ppm=hi_new, car_ppm=hi_new - h.dppm * n / 2.0)
    return Spectrum(np.ascontiguousarray(np.asarray(cube.data)[..., i0:i1]), axes)


def phase_15n(expdir: str, p: dict, ist=None, progress=None, cancel=None, workers=None) -> Optional[str]:
    """autoProcess of the 15N side alone (the two sides phased on their own peaks): the 15N rule on the amide side of the detected 1H (12 .. H_MIN_N
    ppm); the cube (still on the 13C axis) goes to ``<job>-3D15N-PheasantNMR.ucsf``, from which ``refresh`` makes the 15N part. B-32: the phases differ from those of the
    13C side by about 150 deg at the amide H, not 180 (F3 -2 / 8 against -145.5 / -22): 740 peaks on the 15N-HSQC against 653 with the sign of the 13C phasing turned.
    Returns the file, or None when autoProcess gives up."""
    import copy
    from .ucsf import write_ucsf
    from . import __version__
    from .autoprocess import cube as A3, headless as H
    say = progress or (lambda *a, **k: None)
    p15 = copy.deepcopy(p)
    p15["f3"]["ext"] = [12.0, H_MIN_N]
    r = A3.auto3d(expdir, p15, ist=ist, progress=lambda m, fr=None: say("SM-NOESY 15N side: " + str(m), fr), cancel=cancel, workers=workers, het=["15N", "1H"])
    if not r.get("ok") or r.get("choose"):
        return None
    _, cube = H.final_cube(expdir, p15, r, ist, cancel, workers, lambda m, fr=None: say("SM-NOESY 15N side: the final cube", fr))
    d = f3_residual(cube)                                                     # the F3 phase checked on the strongest peaks of the cube, corrected once
    if d is not None and abs(d) >= 3:
        r["phases"]["f3"] = (r["phases"]["f3"][0] + d, r["phases"]["f3"][1])
        _, cube = H.final_cube(expdir, p15, r, ist, cancel, workers, lambda m, fr=None: say("SM-NOESY 15N side: the final cube, F3 refined %+.0f deg" % d, fr))
    out = paths.ipap_path(expdir, "3D15N")
    write_ucsf(out, cube, comment=f"Pheasant NMR {__version__} SM-NOESY 15N side autoProcess (F3 {r['phases']['f3']}, F2 {r['phases']['f2']}, F1 {r['phases']['f1']})", order=[0, 1, 2])
    return out


def f3_residual(cube, n: int = 50) -> Optional[float]:
    """the F3 zero-order correction (deg) still needed by the strongest peaks of a cube: each F3 trace rotated (its analytic signal; the cube is real) to the angle that
    leaves the least negative area within 0.12 ppm of the maximum; the median over the peaks. Negative area only: a dispersion lobe is negative, the asymmetric positive
    foot of these 600 MHz lines is not a phase error (B-32N: -8 deg after the 15N pass)"""
    import numpy as np
    from scipy.signal import hilbert
    from . import picking
    D = np.asarray(cube.data, float)
    h = cube.axes[-1]
    pk = sorted(picking.pick(D, cube.axes, mult=10, contrast=8, sign=1, max_peaks=6 * n)["peaks"], key=lambda q: -q["height"])[:n]
    w = max(3, int(0.12 / h.dppm))
    th = np.arange(-40, 41, 1.0)
    rot = np.exp(1j * np.radians(th))[:, None]
    best = []
    for q in pk:
        i = [min(max(int(round((a.hi_ppm - p) / a.dppm)), 0), a.n - 1) for a, p in zip(cube.axes, q["pos"])]
        k = i[-1]
        if k - w < 0 or k + w >= h.n:
            continue
        an = hilbert(D[i[0], i[1], :])[k - w:k + w + 1]
        y = np.real(rot * an[None, :])
        y = y / np.maximum(y[:, w:w + 1], 1e-12)
        best.append(th[int(np.argmin(np.clip(-y, 0, None).sum(axis=1)))])
    return float(np.median(best)) if len(best) >= 10 else None


def drop_side(expdir: str, part: str) -> None:
    """a new cube of the job: the cube of one side saved before (``<job>-3D13C`` / ``-3D15N``: by hand, or the 15N pass of autoProcess) no longer matches it; the part is then
    made from the job's cube (the 15N part with its sign turned)"""
    f = paths.ipap_path(expdir, "3D13C" if part == "13C" else "3D15N")
    if os.path.isfile(f):
        os.remove(f)


def drop_15n(expdir: str) -> None:
    drop_side(expdir, "15N")


def refresh(expdir: str, parts=("13C", "15N")) -> Optional[str]:
    """(re)make the 13C and 15N parts of an SM-NOESY job from its saved 3D cube. Returns None (not an SM-NOESY, or no cube yet), "" (both made) or a warning (a part
    could not be made: the detected 1H window of the cube misses its side)"""
    import numpy as np
    from .ucsf import read_ucsf, write_ucsf
    from . import __version__
    if not is_sm(expdir):
        return None
    cube_path = paths.ipap_path(expdir, "3D")
    if not os.path.isfile(cube_path):
        return None
    cube = read_ucsf(cube_path)
    k = next((i for i, a in enumerate(cube.axes) if a.label == "13C"), None)
    if k is None:
        return None
    job = os.path.basename(os.path.abspath(expdir).rstrip("/"))
    warn = []
    for part, (hi, lo), kind in (("13C", (H_MAX_C, -5.0), "NOESY13C"), ("15N", (14.0, H_MIN_N), "NOESY")):
        if part not in parts:
            continue
        own = paths.ipap_path(expdir, "3D15N" if part == "15N" else "3D13C")
        src = "own"
        if os.path.isfile(own) and os.path.getmtime(own) >= os.path.getmtime(cube_path) - 1:     # the side phased on its own (phase_15n, or saved by hand as that part)
            sub = _cut(read_ucsf(own), hi, lo)
        else:
            sub, src = _cut(cube, hi, lo), "cube"
        if sub is None:
            warn.append("the %s part of the SM-NOESY %s cannot be made: the saved cube has no detected 1H on its side (%s %.1f ppm); process %s without cutting that side "
                        "(no extract, or one that keeps -1 to 11 ppm)" % (part, job, "below" if part == "13C" else "above", hi if part == "13C" else lo, job))
            continue
        flipped = False
        if part == "15N":
            sub.axes[k] = n15_axis(expdir, sub.axes[k])
            v = np.asarray(sub.data).ravel()
            top = v[np.argsort(np.abs(v))[-300:]]
            if (top < 0).mean() > 0.5:                                        # the 15N signals come with the opposite sign of the 13C ones in this sequence
                sub.data = -np.asarray(sub.data)
                flipped = True
        dst = part_dir(expdir, part)
        os.makedirs(dst, exist_ok=True)
        for fn in os.listdir(expdir):                                         # the raw files: links to the experiment
            if fn == paths.OUT or os.path.lexists(os.path.join(dst, fn)):
                continue
            procutil.link(os.path.realpath(os.path.join(expdir, fn)), os.path.join(dst, fn))
        out = paths.ipap_path(dst, "3D")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        write_ucsf(out, sub, comment=f"Pheasant NMR {__version__} SM-NOESY {part} part of {job}", order=list(range(len(sub.axes))))
        paths.register(dst, out, "3d", comp="3D", shape=sub.data.shape)
        od = paths.out_dir(dst)
        how = (", phased for this side" if src == "own" else "") if part == "13C" else (", phased on its own peaks" if src == "own" else ", from the cube phased on the 13C side")
        json.dump(dict(sm_part=part, parent=job, sign_turned=flipped, phased=src, note="the %s part of the SM-NOESY %s (detected 1H %s %.1f ppm%s%s); made again when %s is saved"
                       % (part, job, "<=" if part == "13C" else ">=", hi if part == "13C" else lo, how, ", sign turned" if flipped else "", job)),
                  open(os.path.join(od, "job.json"), "w"), indent=1)
        json.dump(dict(kind=kind), open(os.path.join(od, "experiment.json"), "w"), indent=1)
    p = os.path.join(paths.out_dir(expdir), "experiment.json")                # the whole cube is not an assignment list (an earlier version called it NOESY13C)
    try:
        have = json.load(open(p))
        if have.get("kind") == "NOESY13C":
            have.pop("kind")
            json.dump(have, open(p, "w"), indent=1)
    except (OSError, ValueError):
        pass
    return "; ".join(warn)
