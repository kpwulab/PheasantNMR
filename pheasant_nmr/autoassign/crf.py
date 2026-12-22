"""Chain inference along the sequence (forward-backward) with unary residue scores and pairwise link scores.

States at a position = candidate spin systems + a 'null' state (nothing placed).  Adjacent non-Pro
positions are coupled by the link energy E_adj[s, t] (soft, probabilistic: no hard 'all channels must match',
so dropout and sample differences lower the evidence instead of breaking the chain).  The posterior
marginal p(s at j) is the per-residue confidence; decoding is a one-to-one assignment (Hungarian) that
maximises the expected number of correct placements.  Uniqueness of a spin system is not enforced inside
the chain model - it is enforced by the decoding.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp


def marginals(Ecs: np.ndarray, Eadj: np.ndarray, seq: str, Q: np.ndarray, cost: float = 2.0,
              w_adj: float = 1.0, temp: float = 1.0, fixed: Dict[int, int] = None):
    roots = np.flatnonzero(Q)
    K = len(roots)
    P = len(seq)
    U = np.full((P, K + 1), 0.0)
    for j in range(P):
        if seq[j] == "P":
            U[j, :K] = 1e3                                  # a Pro position cannot hold a spin system
        else:
            e = Ecs[roots, j] + cost
            U[j, :K] = np.where(np.isfinite(e), e, 1e3)
    if fixed:                                               # decimation: a fixed root occupies exactly its position
        col = {int(r): k for k, r in enumerate(roots)}
        for r, jf in fixed.items():
            if r not in col:
                continue
            k = col[r]
            U[:, k] = 1e3
            U[jf, :] = 1e3
            U[jf, k] = 0.0
    # pairwise coupling between positions j, j+1 (both non-Pro); null couples with nothing
    A = np.zeros((K + 1, K + 1))
    A[:K, :K] = w_adj * np.clip(Eadj[np.ix_(roots, roots)], -10, 10)
    lu = -U / temp
    la = -A / temp
    coupled = [seq[j] != "P" and seq[j + 1] != "P" for j in range(P - 1)]
    alpha = np.zeros((P, K + 1)); beta = np.zeros((P, K + 1))
    alpha[0] = lu[0]
    for j in range(P - 1):
        trans = la if coupled[j] else np.zeros_like(la)
        alpha[j + 1] = logsumexp(alpha[j][:, None] + trans, axis=0) + lu[j + 1]
    beta[P - 1] = 0.0
    for j in range(P - 2, -1, -1):
        trans = la if coupled[j] else np.zeros_like(la)
        beta[j] = logsumexp(trans + (lu[j + 1] + beta[j + 1])[None, :], axis=1)
    lg = alpha + beta
    marginals.last_logZ = float(logsumexp(alpha[P - 1]))     # model evidence of this setting (nats)
    lg -= logsumexp(lg, axis=1, keepdims=True)
    return roots, np.exp(lg)                               # marg[j, k] for k in roots (+ null at index K)


def decode(roots, marg, seq: str, min_p: float = 0.0):
    """One-to-one placement maximising the sum of marginals. Returns root -> (pos, p)."""
    P, K1 = marg.shape
    K = K1 - 1
    M = marg[:, :K]
    cost = -M.T                                            # roots x positions
    big = np.concatenate([cost, np.zeros((K, K))], 1)     # dummy columns = leave the root unplaced
    r, c = linear_sum_assignment(big)
    out = {}
    for a, b in zip(r, c):
        if b < P and M[b, a] >= min_p:
            out[int(roots[a])] = (int(b), float(M[b, a]))
    return out


def decimate(Ecs, Eadj, seq, Q, cost=2.0, w_adj=1.0, tau=0.9, max_iter=8, min_p=0.0):
    """Iterate: marginals -> fix the placements with p >= tau (and remove those spin systems elsewhere) -> repeat.
    Returns root -> (pos, p) and the number of iterations used."""
    fixed: Dict[int, int] = {}
    last = {}
    for it in range(max_iter):
        roots, marg = marginals(Ecs, Eadj, seq, Q, cost, w_adj, 1.0, fixed)
        dec = decode(roots, marg, seq, 0.0)
        new = {r: v[0] for r, v in dec.items() if v[1] >= tau and r not in fixed}
        last = dec
        if not new:
            break
        fixed.update(new)
    return {r: v for r, v in last.items() if v[1] >= min_p}, it + 1


def link_posterior(Eadj: np.ndarray, T: float = 1.0, none_energy: float = 0.0, n_iter: int = 30):
    """One-to-one competition between links (Sinkhorn-like).

    P[s, t] = probability that t is the successor of s, with each spin system having at most one successor
    ('none' allowed, weight exp(-none_energy)) and each t at most one predecessor.  Evidence for a link that
    is also the best explanation for somebody else is shared out instead of counted twice - this is what
    keeps the link ranking from collapsing when peaks are missing."""
    S = Eadj.shape[0]
    W = np.exp(-(np.clip(Eadj, -12, 12) - Eadj.min()) / T)
    np.fill_diagonal(W, 0.0)
    none = np.exp(-(none_energy - Eadj.min()) / T)
    r = np.ones(S); c = np.ones(S)
    for _ in range(n_iter):
        P = r[:, None] * W * c[None, :]
        r = 1.0 / (P.sum(1) / r + none)                      # row: sum_t P + none = 1
        P = r[:, None] * W * c[None, :]
        col = P.sum(0)
        c = c / np.maximum(col, 1.0)                         # column: sum_s P <= 1
    P = r[:, None] * W * c[None, :]
    return P


def link_energy_from_posterior(P: np.ndarray, w: float = 1.0) -> np.ndarray:
    """Pairwise energy for the chain model: -log( P / uniform ), uniform = 1 / number of spin systems."""
    S = P.shape[0]
    E = -np.log(np.maximum(P * S, 1e-6))
    np.fill_diagonal(E, 6.0)
    return w * np.clip(E, -10, 10)


def consensus_runs(curv, Eadj, seq, mu, sg, ev_module, Q, scales=(0.4, 0.6, 0.8, 1.0), weights=(1.0, 2.0, 3.0), cost=2.0, extra=None, unique=True):
    """Run the chain model over a grid of (prediction width, link weight) and count how often each residue
    gets the same spin system (FLYA-style 'safe' = agreement in >= 80% of the runs).  Needs no answer.
    Returns {pos: (root, fraction of runs that agree)}."""
    votes = [dict() for _ in range(len(seq))]
    n = 0
    for sc in scales:
        Ecs = ev_module.cs_energy_mu(curv, seq, mu, sg * sc)
        if extra is not None:
            Ecs = Ecs + extra
        for w in weights:
            roots, marg = marginals(Ecs, Eadj, seq, np.ones_like(Q), cost, w)
            if unique: marg = uniquify(marg)
            for s, (j, p) in decode(roots, marg, seq).items():
                votes[j][s] = votes[j].get(s, 0) + 1
            n += 1
    out = {}
    for j, v in enumerate(votes):
        if v:
            s, c = max(v.items(), key=lambda kv: kv[1])
            out[j] = (s, c / n)
    return out


def uniquify(marg: np.ndarray, iters: int = 100) -> np.ndarray:
    """Make the position x root marginals respect 'one root sits at ONE position' (the chain model alone does not):
    alternately cap every root column at 1 (a root may stay unplaced) and renormalise every position row (incl. the
    null state in the last column) to 1.  A root that is 'certain' at two positions ends up with ~0.5 at each."""
    M = marg.copy()
    P, K1 = M.shape
    K = K1 - 1
    for _ in range(iters):
        cs = M[:, :K].sum(0)
        M[:, :K] /= np.maximum(cs, 1.0)[None, :]
        M /= np.maximum(M.sum(1, keepdims=True), 1e-12)
    return M
