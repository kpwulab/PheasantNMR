"""Placement with posterior probabilities and calibrated confidence classes.

place_conf(): best-first placement of fragments.  For every fragment the score of each feasible start
position is turned into a posterior  p(j) = softmax(-score_j / T)  over the positions still free; the
fragment with the most decisive posterior is placed first, its positions are removed, the rest are
re-scored.  Every fragment gets a position and a raw probability - nothing is thrown away here.

The raw probability is optimistic (it ignores errors in the links and in the extracted values), so it is
calibrated against synthetic runs with known truth (Calibrator, logistic regression on
logit(p_raw), log(length), fraction of 3-channel links).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

CLASSES = [("certain (>=98%)", 0.98), ("80-98%", 0.80), ("50-80%", 0.50), ("<50%", 0.10), ("failed (<10%)", 0.0)]


def place_conf(chains: Sequence[Sequence[int]], Ecs: np.ndarray, seq: str, T: float = 1.0):
    P = len(seq)
    used = np.zeros(P, bool)
    todo = [list(c) for c in chains]
    out = {}                                    # root -> dict(pos, p_raw, L, margin)
    while todo:
        best = None
        for ci, c in enumerate(todo):
            L = len(c)
            sc = np.full(P, np.inf)
            for j in range(P - L + 1):
                if used[j:j + L].any() or any(seq[j + k] == "P" for k in range(L)):
                    continue
                sc[j] = sum(Ecs[s, j + k] for k, s in enumerate(c))
            fin = np.isfinite(sc)
            if not fin.any():
                continue
            z = -(sc[fin] - sc[fin].min()) / T
            pr = np.exp(z) / np.exp(z).sum()
            order = np.argsort(sc)
            margin = (sc[order[1]] - sc[order[0]]) if fin.sum() > 1 else 99.0
            cand = (pr.max(), ci, int(order[0]), float(margin))
            if best is None or cand[0] > best[0]:
                best = cand
        if best is None:
            break
        p, ci, j, margin = best
        c = todo.pop(ci)
        for k, s in enumerate(c):
            out[s] = {"pos": j + k, "p_raw": float(p), "L": len(c), "margin": margin,
                      "e_res": float(np.mean([Ecs[x, j + kk] for kk, x in enumerate(c)]))}
        used[j:j + len(c)] = True
    return out


def features(info: Dict, link_frac: float) -> np.ndarray:
    p = np.clip(info["p_raw"], 1e-4, 1 - 1e-4)
    return np.array([1.0, np.log(p / (1 - p)), np.log(info["L"]), link_frac, float(np.clip(info["e_res"], -15, 5))])


class Calibrator:
    def __init__(self):
        self.w = None

    def fit(self, X: np.ndarray, y: np.ndarray, l2: float = 1e-2):
        def nll(w):
            z = X @ w
            return np.sum(np.logaddexp(0, z) - y * z) + l2 * np.sum(w[1:] ** 2)
        self.w = minimize(nll, np.zeros(X.shape[1]), method="BFGS").x
        return self

    def prob(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(X @ self.w)))


def classify(p: float) -> str:
    for name, lo in CLASSES:
        if p >= lo:
            return name
    return CLASSES[-1][0]
