"""Synthetic backbone peak lists with known calibration errors (for tests).

Not meant to look like a real protein for *assignment* - only to reproduce the
structure calibration depends on: shared roots, shared carbons between
experiments, per-experiment offsets, per-residue sample differences, dropouts
and artifact peaks.
"""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple

from .model import PeakList


def make_dataset(n_res: int = 76, seed: int = 0,
                 offsets: Optional[Dict[str, Dict[str, float]]] = None,
                 noise: Tuple[float, float, float] = (0.004, 0.04, 0.05),   # H, N, C per-peak
                 csp: Tuple[float, float, float] = (0.0, 0.0, 0.0),         # per-residue, per list (sample differences)
                 dropout: float = 0.1, artifacts: float = 1.0, proline=(19, 37, 38)):
    """Return (lists, truth).  offsets[list_kind][frame] is the ppm error added to the
    *raw* list (so the calibration should return the negative)."""
    rng = np.random.default_rng(seed)
    offsets = offsets or {}
    resid = [i for i in range(1, n_res + 1)]
    H = rng.uniform(7.0, 9.3, n_res)
    N = rng.normal(120.0, 6.0, n_res)
    CA = rng.normal(56.0, 4.5, n_res)
    CB = rng.normal(33.0, 7.0, n_res)
    CO = rng.normal(175.5, 1.8, n_res)
    has_nh = np.array([(i not in proline) and i != 1 for i in resid])

    def off(kind, fr):
        return offsets.get(kind, {}).get(fr, 0.0)

    def jit(kind, scale3):
        """Per-list per-residue sample difference (same for all peaks of the residue)."""
        return rng.normal(0, 1.0, n_res)[:, None] * np.array(scale3)

    lists: List[PeakList] = []
    specs = {
        "HSQC":     lambda i: [(N[i], H[i])],
        "HNCA":     lambda i: [(CA[i], N[i], H[i])] + ([(CA[i - 1], N[i], H[i])] if i > 0 else []),
        "HNcoCA":   lambda i: [(CA[i - 1], N[i], H[i])] if i > 0 else [],
        "HNCO":     lambda i: [(CO[i - 1], N[i], H[i])] if i > 0 else [],
        "HNcaCO":   lambda i: [(CO[i], N[i], H[i])] + ([(CO[i - 1], N[i], H[i])] if i > 0 else []),
        "CBCANH":   lambda i: [(CA[i], N[i], H[i]), (CB[i], N[i], H[i])] + (
            [(CA[i - 1], N[i], H[i]), (CB[i - 1], N[i], H[i])] if i > 0 else []),
        "CBCAcoNH": lambda i: [(CA[i - 1], N[i], H[i]), (CB[i - 1], N[i], H[i])] if i > 0 else [],
    }
    frames_of = {"HSQC": ("N", "H"), "HNCA": ("CALI", "N", "H"), "HNcoCA": ("CALI", "N", "H"),
                 "HNCO": ("CO", "N", "H"), "HNcaCO": ("CO", "N", "H"),
                 "CBCANH": ("CALI", "N", "H"), "CBCAcoNH": ("CALI", "N", "H")}
    scale_noise = {"H": noise[0], "N": noise[1], "CALI": noise[2], "CO": noise[2]}
    scale_csp = {"H": csp[0], "N": csp[1], "CALI": csp[2], "CO": csp[2]}
    for kind, f in specs.items():
        fr = frames_of[kind]
        sample_shift = {fx: rng.normal(0, 1.0, n_res) * scale_csp[fx] for fx in set(fr)}
        rows = []
        for i in range(n_res):
            if not has_nh[i]:
                continue
            for pk in f(i):
                if rng.random() < dropout:
                    continue
                row = []
                for ax, fx in enumerate(fr):
                    v = pk[ax] + sample_shift[fx][i] + rng.normal(0, scale_noise[fx]) + off(kind, fx)
                    row.append(v)
                rows.append(row)
        rows = np.array(rows)
        n_art = int(artifacts * len(rows))
        if n_art:
            art = np.zeros((n_art, len(fr)))
            for ax, fx in enumerate(fr):
                lo, hi = {"H": (6.0, 10.0), "N": (100.0, 132.0), "CALI": (35.0, 70.0),
                          "CO": (168.0, 182.0)}[fx]
                art[:, ax] = rng.uniform(lo, hi, n_art)
            # half of the artifacts are shoulders of real peaks (near a real root, random carbon)
            k = n_art // 2
            src = rng.integers(0, len(rows), k)
            for ax, fx in enumerate(fr):
                if fx in ("N", "H"):
                    art[:k, ax] = rows[src, ax] + rng.normal(0, scale_noise[fx] * 2, k)
            rows = np.vstack([rows, art])
        lists.append(PeakList(kind, kind, rows))
    truth = {"H": H, "N": N, "CA": CA, "CB": CB, "CO": CO, "has_nh": has_nh}
    return lists, truth
