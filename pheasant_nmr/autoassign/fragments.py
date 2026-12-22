"""Chain-first assignment: link spin systems into fragments with the link score, then place whole
fragments on the sequence with the summed residue scores (MARS / BARASA-like fragment mapping).

A fragment is placed only if its best position beats the second best by ``min_margin`` (nats)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def build_chains(Eadj: np.ndarray, max_e: float = -2.0, min_gap: float = 1.0) -> List[List[int]]:
    """Mutual-best links with a clear margin over the runner-up; returns ordered chains."""
    S = Eadj.shape[0]
    A = Eadj.copy()
    np.fill_diagonal(A, np.inf)
    succ = {}
    for s in range(S):
        o = np.argsort(A[s])
        t, t2 = o[0], o[1]
        if A[s, t] <= max_e and A[s, t2] - A[s, t] >= min_gap:
            # t must also prefer s as its predecessor
            op = np.argsort(A[:, t])
            if op[0] == s and A[op[1], t] - A[s, t] >= min_gap:
                succ[s] = int(t)
    pred = {t: s for s, t in succ.items()}
    chains, seen = [], set()
    for s in range(S):
        if s in pred or s in seen:
            continue
        c = [s]
        seen.add(s)
        while c[-1] in succ and succ[c[-1]] not in seen:
            c.append(succ[c[-1]])
            seen.add(c[-1])
        chains.append(c)
    return chains


def place(chains: List[List[int]], Ecs: np.ndarray, seq: str, min_margin: float = 2.0,
          min_total: float = 0.0) -> Dict[int, Tuple[int, float, int]]:
    """Greedy placement by margin.  Returns spin system -> (position, margin, chain length)."""
    P = len(seq)
    cand = []
    for c in chains:
        L = len(c)
        sc = np.full(P, np.inf)
        for j in range(P - L + 1):
            if any(seq[j + k] == "P" for k in range(L)):
                continue
            sc[j] = sum(Ecs[s, j + k] for k, s in enumerate(c))
        order = np.argsort(sc)
        if not np.isfinite(sc[order[0]]):
            continue
        best = sc[order[0]]
        second = sc[order[1]] if len(order) > 1 and np.isfinite(sc[order[1]]) else best + 99.0
        cand.append((second - best, best, c, int(order[0])))
    cand.sort(key=lambda x: -x[0])
    used_pos, out = set(), {}
    for margin, best, c, j in cand:
        if margin < min_margin or best > -min_total:
            continue
        pos = range(j, j + len(c))
        if any(p in used_pos for p in pos):
            continue
        for k, s in enumerate(c):
            out[s] = (j + k, margin, len(c))
            used_pos.add(j + k)
    return out


def build_chains_global(Eadj: np.ndarray, tau: float = 0.0) -> List[List[int]]:
    """Global one-successor / one-predecessor matching (Hungarian), then keep links with E < tau.

    Exclusivity does the disambiguation that a per-pair margin cannot: if t is the best successor of
    two systems, only one of them can have it."""
    S = Eadj.shape[0]
    C = Eadj.copy()
    np.fill_diagonal(C, 1e3)
    r, c = linear_sum_assignment(C)
    succ = {int(a): int(b) for a, b in zip(r, c) if C[a, b] < tau}
    # break cycles at their weakest link
    done = set()
    for s0 in list(succ):
        if s0 in done:
            continue
        path, cur = [], s0
        while cur in succ and cur not in done and cur not in path:
            path.append(cur)
            cur = succ[cur]
        if cur in path:                                  # cycle found
            cyc = path[path.index(cur):]
            worst = max(cyc, key=lambda a: C[a, succ[a]])
            del succ[worst]
        done.update(path)
    pred = {t: s for s, t in succ.items()}
    chains, seen = [], set()
    for s in range(S):
        if s in pred or s in seen:
            continue
        ch = [s]
        seen.add(s)
        while ch[-1] in succ and succ[ch[-1]] not in seen:
            ch.append(succ[ch[-1]])
            seen.add(ch[-1])
        chains.append(ch)
    return chains
