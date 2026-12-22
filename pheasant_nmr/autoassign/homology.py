"""Predicted shifts for a protein that has no predictor output, by transfer from a homologue (here: S2CS of ubiquitin).

identical residue    -> homologue value, its own uncertainty x 1.5
substituted residue  -> homologue value + (random-coil(new) - random-coil(old)), uncertainty sqrt(unc^2 + sub_sigma^2)
unaligned residue    -> random coil, uncertainty 2.5
This is a stop-gap: a real S2CS run on the target (or a model of it) should replace it."""
from __future__ import annotations

import numpy as np
from .refdata import RC

IDX = {"CA": 0, "CB": 1, "CO": 2}


def align(a: str, b: str, match: float = 2.0, mism: float = -1.0, gap: float = -3.0):
    """Global alignment (Needleman-Wunsch).  Returns list of (i or None, j or None)."""
    n, m = len(a), len(b)
    S = np.zeros((n + 1, m + 1)); T = np.zeros((n + 1, m + 1), int)
    S[:, 0] = np.arange(n + 1) * gap; S[0, :] = np.arange(m + 1) * gap; T[1:, 0] = 1; T[0, 1:] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = S[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mism)
            u = S[i - 1, j] + gap; l = S[i, j - 1] + gap
            S[i, j] = max(d, u, l); T[i, j] = [d, u, l].index(S[i, j])
    i, j, out = n, m, []
    while i > 0 or j > 0:
        t = T[i, j]
        if i > 0 and j > 0 and t == 0:
            out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and (j == 0 or t == 1):
            out.append((i - 1, None)); i -= 1
        else:
            out.append((None, j - 1)); j -= 1
    return out[::-1]


def transfer(seq_new: str, seq_ref: str, sh_ref: dict, unc_ref: dict, sub_sigma: float = 2.0):
    """Returns mu (P,3) [CA, CB, CO] and sigma (P,3) for seq_new."""
    P = len(seq_new)
    mu = np.full((P, 3), np.nan); sg = np.full((P, 3), np.nan); kind = ["unaligned"] * P
    for i, j in align(seq_new, seq_ref):
        if i is None:
            continue
        a = seq_new[i]
        for ch, k in IDX.items():
            rc_new = RC[a][k]
            if j is None:
                mu[i, k] = rc_new if rc_new is not None else np.nan
                sg[i, k] = 2.5
                continue
            b = seq_ref[j]
            ref = sh_ref[ch][j]; u = np.nan_to_num(unc_ref[ch][j], nan=1.0)
            if a == b:
                mu[i, k] = ref; sg[i, k] = u * 1.5; kind[i] = "identical"
            else:
                rc_old = RC[b][k]
                if rc_new is None:                      # new residue has no CB (Gly)
                    mu[i, k] = np.nan; sg[i, k] = np.nan
                elif rc_old is None or np.isnan(ref):   # old had no CB -> random coil of the new one
                    mu[i, k] = rc_new; sg[i, k] = 2.5
                else:
                    mu[i, k] = ref + (rc_new - rc_old); sg[i, k] = float(np.hypot(u, sub_sigma))
                kind[i] = "substituted"
    return mu, sg, kind
