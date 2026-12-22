"""TROSY against HSQC roots (author; "in the future, there are trosy-typed hncacb, and other triple resonance expt").

A TROSY spectrum shows the narrow multiplet component of each NH, displaced from the decoupled (HSQC) position by about J(NH)/2 in both dimensions (|J| ~ 92 Hz, so
~46 Hz: 1H 0.055 ppm and 15N 0.54 ppm at 850 MHz, 1H 0.093 and 15N 0.91 at 500 MHz). Which corner is selected depends on the pulse program and the spectrometer
setup, so the sign is not assumed: the four corners (+-dN, +-dH) are tried against the data and taken only when they clearly beat no shift.

* ``is_trosy_program`` / ``is_trosy``: a TROSY-type experiment (the name holds "trosy", a "tr" prefix of a triple-resonance program such as ``trhncacbgp2h3d``,
  ``b_trhncagp3d``, or ``noesytr`` / ``dipsitr``; or the pulse-program header names TROSY);
* ``corners``: the candidate offsets between two experiments of different type (none when both are TROSY or both are not);
* ``best_shift``: the corner (or none) that puts most roots on the peaks of a spectrum."""
from __future__ import annotations

import os
import re
from typing import List, Optional, Tuple

import numpy as np

J_NH_HZ = 92.0                     # |1J(N,H)| of a backbone amide; half of it separates the TROSY and the decoupled peak


def _norm(pulprog: str) -> str:
    low = re.sub(r"\.[a-z0-9_]+$", "", str(pulprog).strip("<> ").lower())
    return re.sub(r"^b_", "", low)


def is_trosy_program(pulprog: str, expdir: Optional[str] = None) -> bool:
    low = _norm(pulprog)
    if not low:
        return False
    if re.match(r"^(trosyar|hsqcar)", low):                             # the aromatic ring TROSY: a 13C experiment, not an amide one
        return False
    from . import pplib                                                 # the header of the job's own pulseprogram first (TROSY in the title or the description)
    lib = pplib.is_trosy(pulprog, expdir)
    if lib is not None:
        return lib
    if "trosy" in low and not re.match(r"^(trosyar|hsqcar)", low):    # the aromatic ring TROSY is a 13C experiment, not an amide one
        return True
    if re.match(r"^(noesy|dipsi|tocsy|mlev)tr", low):
        return True
    if low.startswith("tr"):
        from .exptype import program_name
        return program_name(low) is not None and program_name(low[2:]) is not None
    return False


def is_trosy(expdir: str) -> bool:
    """from the pulse program name in acqus, then the header of the pulse program kept in the experiment"""
    from .bruker import read_jcamp
    try:
        pp = str(read_jcamp(os.path.join(expdir, "acqus")).get("PULPROG", "")).strip("<> ")
    except Exception:
        return False
    if is_trosy_program(pp, expdir):
        return True
    try:
        from .exptype import header_info
        return "TROSY" in (header_info(expdir, pp).get("name") or "").upper()
    except Exception:
        return False


def _sf(expdir: str, nuc: str) -> Optional[float]:
    from .bruker import read_jcamp
    for fn in ("acqus", "acqu2s", "acqu3s", "acqu4s"):
        f = os.path.join(expdir, fn)
        if not os.path.isfile(f):
            continue
        a = read_jcamp(f)
        if str(a.get("NUC1", "")).strip("<>") == nuc:
            try:
                return float(a.get("SFO1") or a.get("BF1"))
            except (TypeError, ValueError):
                return None
    return None


def corners(root_dir: str, spec_dir: str) -> List[Tuple[float, float]]:
    """the four (dN, dH) ppm offsets to try when one of the two experiments is TROSY-type and the other is not; [] otherwise (or when the frequencies are unknown)"""
    try:
        if is_trosy(root_dir) == is_trosy(spec_dir):
            return []
    except Exception:
        return []
    fh, fn = _sf(spec_dir, "1H") or _sf(root_dir, "1H"), _sf(spec_dir, "15N") or _sf(root_dir, "15N")
    if not fh or not fn:
        return []
    dh, dn = J_NH_HZ / 2.0 / fh, J_NH_HZ / 2.0 / fn
    return [(sn * dn, sh * dh) for sn in (1, -1) for sh in (1, -1)]


def best_shift(roots: np.ndarray, pts: np.ndarray, cands: List[Tuple[float, float]], tol=(0.3, 0.02), gain: float = 1.2,
               min_n: int = 10) -> Tuple[Tuple[float, float], int, int]:
    """((dN, dH) to add to ``roots``, n with it, n without): a corner of ``cands`` is taken when it puts at least ``gain`` x as many roots on a peak of ``pts`` (after a
    small residual search, +-0.3 / +-0.02 ppm) as no shift and at least ``min_n``; else (0, 0)"""
    from .autoassign.sidechain13c import align_offset
    R = np.asarray(roots, float)
    P = np.asarray(pts, float)
    if not len(cands) or len(R) < 5 or len(P) < 5:
        return (0.0, 0.0), 0, 0
    n0 = align_offset(R, P, tol=tol, span=(0.3, 0.02), step=(0.05, 0.005))[2]
    best = ((0.0, 0.0), n0)
    for c in cands:
        n = align_offset(R + np.array(c), P, tol=tol, span=(0.3, 0.02), step=(0.05, 0.005))[2]
        if n > best[1]:
            best = (c, n)
    if best[0] != (0.0, 0.0) and best[1] >= gain * n0 and best[1] >= min_n:
        return best[0], best[1], n0
    return (0.0, 0.0), n0, n0
