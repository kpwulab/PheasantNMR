"""Map spin systems to sequence positions: BARASA-style simulated annealing (prototype).

energy  =  sum_j  E_cs(s_j, j)  +  sum_j  E_adj(s_j, s_{j+1})
E_cs  : -log-likelihood ratio of the spin system's shifts at residue j (own residue for i values,
        residue j-1 for the i-1 values) against a broad null model.
E_adj : -log-likelihood ratio that the i values of s equal the i-1 values of t (chain link).
A spin system left in the "cache" costs 0, so only well-fitting systems are placed.
Replace refdata.RC by S2CS / CNNShift predictions (same interface: mu, sigma per residue/channel).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .refdata import RC, SIGMA, NULL
from .spinsys import SpinSystem

CH = {"CA": 0, "CB": 1, "CO": 2}
ADJ_SIGMA = {"CA": 0.30, "CB": 0.35, "CO": 0.25}
ADJ_RANGE = {"CA": 30.0, "CB": 50.0, "CO": 15.0}
PMATCH = 0.85


def _lnN(x, mu, sg):
    return -0.5 * ((x - mu) / sg) ** 2 - np.log(sg * np.sqrt(2 * np.pi))


@dataclass
class Predictor:
    """mu[j][channel] / sigma[channel] for each residue j (0-based).  Default: random coil."""
    seq: str

    def mu(self, j: int, ch: str):
        v = RC[self.seq[j]][CH[ch]]
        return v

    def sigma(self, j: int, ch: str) -> float:
        return SIGMA[ch]


def cs_energy_matrix(sys_: Sequence[SpinSystem], pred: Predictor) -> np.ndarray:
    S, P = len(sys_), len(pred.seq)
    E = np.zeros((S, P))
    for si, ss in enumerate(sys_):
        for j in range(P):
            if pred.seq[j] == "P":
                E[si, j] = np.inf
                continue
            e = 0.0
            for ch, own, prev in (("CA", ss.CA, ss.CAp), ("CB", ss.CB, ss.CBp), ("CO", ss.CO, ss.COp)):
                for x, jj in ((own, j), (prev, j - 1)):
                    if x is None or jj < 0:
                        continue
                    mu = pred.mu(jj, ch)
                    nm, ns = NULL[ch]
                    if mu is None:                      # Gly CB: any observed CB is unlikely
                        e += 3.0
                        continue
                    e -= _lnN(x, mu, pred.sigma(jj, ch)) - _lnN(x, nm, ns)
            E[si, j] = e
    return E


def adjacency_matrix(sys_: Sequence[SpinSystem]) -> np.ndarray:
    S = len(sys_)
    A = np.zeros((S, S))
    for ch, own, prev in (("CA", "CA", "CAp"), ("CB", "CB", "CBp"), ("CO", "CO", "COp")):
        a = np.array([np.nan if getattr(s, own) is None else getattr(s, own) for s in sys_])
        b = np.array([np.nan if getattr(s, prev) is None else getattr(s, prev) for s in sys_])
        d = a[:, None] - b[None, :]
        u = 1.0 / ADJ_RANGE[ch]
        sg = ADJ_SIGMA[ch]
        p = PMATCH * np.exp(-0.5 * (d / sg) ** 2) / (sg * np.sqrt(2 * np.pi)) + (1 - PMATCH) * u
        llr = np.log(p) - np.log(u)
        llr = np.where(np.isnan(d), 0.0, llr)
        A -= llr
    np.fill_diagonal(A, 3.0)
    return A


def anneal(Ecs: np.ndarray, Eadj: np.ndarray, seq: str, steps: int = 120000, T0: float = 4.0,
           T1: float = 0.08, seed: int = 0) -> np.ndarray:
    """Returns pos_sys[j] = spin system index at position j (or -1)."""
    S, P = Ecs.shape
    rng = np.random.default_rng(seed)
    ok = np.array([c != "P" for c in seq])
    allowed = np.flatnonzero(ok)
    pos_sys = -np.ones(P, int)
    sys_pos = -np.ones(S, int)

    def cs(s, j):
        return Ecs[s, j]

    def local(js):
        """energy of positions js (cs) and of the pairs touching them."""
        e = 0.0
        seen = set()
        for j in js:
            if 0 <= j < P and pos_sys[j] >= 0:
                e += cs(pos_sys[j], j)
            for k in (j - 1, j):
                if 0 <= k < P - 1 and k not in seen:
                    seen.add(k)
                    if pos_sys[k] >= 0 and pos_sys[k + 1] >= 0:
                        e += Eadj[pos_sys[k], pos_sys[k + 1]]
        return e

    # greedy start: best single placements
    order = rng.permutation(S)
    for s in order:
        js = [j for j in allowed if pos_sys[j] < 0]
        if not js:
            break
        j = js[int(np.argmin(Ecs[s, js]))]
        if Ecs[s, j] < 0:
            pos_sys[j] = s
            sys_pos[s] = j
    ratio = (T1 / T0) ** (1.0 / steps)
    T = T0
    for _ in range(steps):
        T *= ratio
        s = int(rng.integers(S))
        o = sys_pos[s]
        r = rng.random()
        if r < 0.08 and o >= 0:                           # to cache
            touched = [o - 1, o, o + 1]
            before = local(touched)
            pos_sys[o] = -1
            d = local(touched) - before
            if d <= 0 or rng.random() < np.exp(-d / T):
                sys_pos[s] = -1
            else:
                pos_sys[o] = s
            continue
        j = int(rng.choice(allowed))
        if j == o:
            continue
        t = pos_sys[j]
        touched = sorted({j - 1, j, j + 1} | ({o - 1, o, o + 1} if o >= 0 else set()))
        before = local(touched)
        pos_sys[j] = s
        if o >= 0:
            pos_sys[o] = t
        d = local(touched) - before
        if d <= 0 or rng.random() < np.exp(-d / T):
            sys_pos[s] = j
            if t >= 0:
                sys_pos[t] = o
        else:
            pos_sys[j] = t
            if o >= 0:
                pos_sys[o] = s
    return pos_sys


def consensus(Ecs, Eadj, seq, runs: int = 10, steps: int = 120000, min_frac: float = 0.5):
    P = len(seq)
    votes = [dict() for _ in range(P)]
    for r in range(runs):
        ps = anneal(Ecs, Eadj, seq, steps=steps, seed=r)
        for j in range(P):
            if ps[j] >= 0:
                votes[j][ps[j]] = votes[j].get(ps[j], 0) + 1
    # every spin system may occupy only ONE position: resolve conflicts by vote count
    cand = sorted(((c / runs, j, s) for j in range(P) for s, c in votes[j].items() if c / runs >= min_frac),
                  reverse=True)
    res, used = {}, set()
    for frac, j, s in cand:
        if j not in res and s not in used:
            res[j] = (s, frac)
            used.add(s)
    return res            # position -> (spin system, fraction of runs)
