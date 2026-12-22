"""Sequence-guided candidate-set scoring (FLYA / BARASA idea, ppm values only).

Peak lists from automatic picking hold many more peaks than residues, so we do NOT pick a carbon
value per spin system first.  For every spin system s and every value type (CA, CB, CO of residue i and
of residue i-1) we build an *evidence curve*  E_s(v)  over the shift axis:

    E(v) = prod_e [ (1 - p_e) + p_e * sum_{x in candidates_e}  K(x - v) / rho_e ]

e = experiments that contain this value, p_e = detection probability, K = narrow measurement kernel,
rho_e = density of noise peaks (candidates per ppm) in that spectrum at this root.  This is the
likelihood ratio of "a real peak sits at v" against "only noise", for a Poisson noise model.

  residue score   log  int N(v; mu_aa, sigma_aa) E_s(v) dv        (sequence enters here)
  link score      log  int pi(v) E_s^{i}(v) E_t^{i-1}(v) dv / ( int pi E_s^{i}  int pi E_t^{i-1} )
                  = Bayes factor that s's i value and t's i-1 value are the SAME number.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .refdata import RC, NULL, SIGMA
from .spinsys import SpinSystem

TYPES = {
    "CA": ("HNCA", "CBCANH"), "CAp": ("HNCA", "HNcoCA", "CBCANH", "CBCAcoNH", "CcoNH"),
    "CB": ("CBCANH",), "CBp": ("CBCANH", "CBCAcoNH", "CcoNH"),
    "CO": ("HNcaCO",), "COp": ("HNCO", "HNcaCO"),
    "SC": ("CcoNH",),                                   # side-chain carbons of the previous residue
}
TYPES_SIGNED = {
    "CA": ("HNCA", "CBCANH_CA"), "CAp": ("HNCA", "HNcoCA", "CBCANH_CA", "CBCAcoNH_CA", "CcoNH"),
    "CB": ("CBCANH_CB",), "CBp": ("CBCANH_CB", "CBCAcoNH_CB", "CcoNH"),
    "CO": ("HNcaCO",), "COp": ("HNCO", "HNcaCO"),
    "SC": ("CcoNH",),
}
CHAN = {"CA": "CA", "CAp": "CA", "CB": "CB", "CBp": "CB", "CO": "CO", "COp": "CO", "SC": "CA"}
IDX = {"CA": 0, "CB": 1, "CO": 2}
P_DETECT = {"CcoNH": 0.75, "CBCANH_CA": 0.7, "CBCANH_CB": 0.7, "CBCAcoNH_CA": 0.8, "CBCAcoNH_CB": 0.8,
            "HNCA": 0.85, "HNcoCA": 0.85, "CBCANH": 0.7, "CBCAcoNH": 0.8, "HNCO": 0.9, "HNcaCO": 0.7}
WIDTH = {"CA": 60.0, "CB": 60.0, "CO": 14.0}      # ppm range the noise peaks are spread over
GRID = {"CA": (0.0, 80.0), "CB": (0.0, 80.0), "CO": (160.0, 190.0)}
DV = 0.1
KSIG = 0.25                                         # ppm, default measurement + calibration spread
KSIG_CH = {"CA": 0.25, "CB": 0.25, "CO": 0.25}      # per channel; set from the calibration (see set_kernel)


def set_kernel(sigma_cali: float = None, sigma_co: float = None, factor: float = 1.3, lo: float = 0.04, hi: float = 0.30):
    """Make the evidence kernel as sharp as the data allow.  The calibration measures the spread of the DIFFERENCE
    of two peaks; one peak around the latent value has 1/sqrt(2) of it.  ``factor`` adds a safety margin."""
    for ch, sg in (("CA", sigma_cali), ("CB", sigma_cali), ("CO", sigma_co)):
        if sg is not None:
            KSIG_CH[ch] = float(np.clip(factor * sg / np.sqrt(2.0), lo, hi))
AA = "ACDEFGHIKLMNPQRSTVWY"


def _grid(ch):
    lo, hi = GRID[ch]
    return np.arange(lo, hi, DV)


def curves(sys_: Sequence[SpinSystem], present: set, signed: bool = False) -> Dict[str, np.ndarray]:
    """Evidence curve per value type: array (S, G)."""
    out = {}
    for typ, exps in (TYPES_SIGNED if signed else TYPES).items():
        ch = CHAN[typ]
        g = _grid(ch)
        E = np.ones((len(sys_), len(g)))
        for e in exps:
            if not signed and e not in present:
                continue
            if signed and e.split('_')[0] not in present:
                continue
            if signed and e not in sys_[0].cands and e.split('_')[0] in sys_[0].cands:
                e = e.split('_')[0]                       # list without mixed signs (e.g. an all-positive CBCA(CO)NH)
            p = P_DETECT[e]
            for si, ss in enumerate(sys_):
                x = ss.cands.get(e, np.zeros(0))
                x = x[(x >= g[0]) & (x < g[-1])]
                if x.size == 0:
                    E[si] *= (1 - p)
                    continue
                hist = np.bincount(((x - g[0]) / DV).astype(int), minlength=len(g)).astype(float)
                dens = gaussian_filter1d(hist, KSIG_CH[ch] / DV, mode="constant") / DV      # sum_x K(x - v)
                rho = len(ss.cands[e]) / WIDTH[ch]
                E[si] *= (1 - p) + p * dens / rho
        out[typ] = E
    return out


def residue_scores(curv: Dict[str, np.ndarray], sigma=SIGMA) -> Dict[str, np.ndarray]:
    """log-evidence per spin system and amino-acid type: dict type -> (S, 20)."""
    res = {}
    for typ, E in curv.items():
        ch = CHAN[typ]
        g = _grid(ch)
        W = np.zeros((20, len(g)))
        for a, aa in enumerate(AA):
            mu = RC[aa][IDX[ch]]
            if mu is None:
                continue
            W[a] = np.exp(-0.5 * ((g - mu) / sigma[ch]) ** 2) / (sigma[ch] * np.sqrt(2 * np.pi)) * DV
        L = np.log(np.maximum(E @ W.T, 1e-12))
        for a, aa in enumerate(AA):
            if RC[aa][IDX[ch]] is None:          # Gly has no CB: no information either way
                L[:, a] = 0.0
        res[typ] = L
    return res


def cs_energy(curv, seq: str, sigma=SIGMA) -> np.ndarray:
    L = residue_scores(curv, sigma)
    S = next(iter(L.values())).shape[0]
    Ecs = np.zeros((S, len(seq)))
    for j, aa in enumerate(seq):
        if aa == "P":
            Ecs[:, j] = np.inf
            continue
        e = np.zeros(S)
        for typ in ("CA", "CB", "CO"):
            e -= L[typ][:, AA.index(aa)]
        if j > 0:
            ap = AA.index(seq[j - 1])
            for typ in ("CAp", "CBp", "COp"):
                e -= L[typ][:, ap]
        Ecs[:, j] = e
    return Ecs


def adjacency_energy(curv) -> np.ndarray:
    """E_adj[s, t] = -sum_ch  log BayesFactor( s's i value == t's i-1 value )."""
    S = next(iter(curv.values())).shape[0]
    A = np.zeros((S, S))
    for own, prev in (("CA", "CAp"), ("CB", "CBp"), ("CO", "COp")):
        ch = CHAN[own]
        g = _grid(ch)
        nm, ns = NULL[ch]
        pi = np.exp(-0.5 * ((g - nm) / ns) ** 2) / (ns * np.sqrt(2 * np.pi)) * DV
        Es, Et = curv[own], curv[prev]
        a = Es @ pi
        b = Et @ pi
        M = (Es * pi) @ Et.T
        llr = np.log(np.maximum(M, 1e-12) / np.maximum(np.outer(a, b), 1e-12))
        A -= np.clip(llr, -6.0, 8.0)
    np.fill_diagonal(A, 6.0)
    return A


def cs_energy_mu(curv, seq: str, mu: np.ndarray, sigma, weights: dict = None) -> np.ndarray:
    """Residue score with per-position predictions: mu[j] = (CA, CB, CO) predicted for residue j
    (NaN = not expected, e.g. Gly CB); sigma = prediction error (ppm), scalar or per channel.
    This is the entry point for S2CS / structure-based predictors."""
    P = len(seq)
    if np.isscalar(sigma):
        sg = np.full((P, 3), float(sigma))
    elif isinstance(sigma, dict):
        sg = np.stack([np.full(P, sigma["CA"]), np.full(P, sigma["CB"]), np.full(P, sigma["CO"])], 1)
    else:
        sg = np.asarray(sigma, float)                 # (P, 3) per-position prediction uncertainty
    S = next(iter(curv.values())).shape[0]
    L = {}
    for typ, E in curv.items():
        ch = CHAN[typ]
        g = _grid(ch)
        W = np.zeros((P, len(g)))
        for j in range(P):
            m = mu[j, IDX[ch]]
            if not np.isnan(m):
                sj = sg[j, IDX[ch]]
                W[j] = np.exp(-0.5 * ((g - m) / sj) ** 2) / (sj * np.sqrt(2 * np.pi)) * DV
        Lt = np.log(np.maximum(E @ W.T, 1e-12))
        Lt[:, np.isnan(mu[:, IDX[ch]])] = 0.0
        L[typ] = Lt
    Ecs = np.zeros((S, P))
    for j in range(P):
        if seq[j] == "P":
            Ecs[:, j] = np.inf
            continue
        e = np.zeros(S)
        w = weights or {}
        for typ in ("CA", "CB", "CO"):
            e -= w.get(typ, 1.0) * L[typ][:, j]
        if j > 0:
            for typ in ("CAp", "CBp", "COp"):
                e -= w.get(typ, 1.0) * L[typ][:, j - 1]
        Ecs[:, j] = e
    return Ecs


def nh_energy(roots: np.ndarray, sh0: dict, unc: dict, infl: float = 1.0) -> np.ndarray:
    """Amide N and H score of every root at every position (S2CS predicted N, H and their uncertainty).

    Independent of the 13C referencing.  Residue type is visible here too (Gly N is low, Thr N is low ...).
    Positions without a prediction (Pro H) carry no information."""
    S, P = len(roots), len(sh0["N"])
    E = np.zeros((S, P))
    for ch, idx in (("N", 0), ("H", 1)):
        mu = sh0[ch]
        sg = np.nan_to_num(unc[ch], nan=1.0) * infl
        ok = ~np.isnan(mu)
        nm, ns = np.nanmean(mu), np.nanstd(mu)
        x = roots[:, idx][:, None]
        ll = -0.5 * ((x - mu[None, :]) / sg[None, :]) ** 2 - np.log(sg[None, :])
        ln = -0.5 * ((x - nm) / ns) ** 2 - np.log(ns)
        e = -(ll - ln)
        e[:, ~ok] = 0.0
        E += e
    return E


def support_at(curve_row: np.ndarray, ch: str, mu: float, sigma: float) -> float:
    """Largest evidence value E(v) within +-max(sigma, 0.5 ppm) of the predicted shift."""
    g = _grid(ch)
    m = np.abs(g - mu) <= max(sigma, 0.5)
    return float(curve_row[m].max()) if m.any() else 0.0


def sc_energy(curv, seq: str, sigma: float = 1.5) -> np.ndarray:
    """Side-chain fingerprint from C(CO)NH: for position j the PREVIOUS residue seq[j-1] must show its
    aliphatic side-chain carbons (K: CG CD CE, L, I, V, T, M, R, E, Q, P ...).  Returns energies (S, P).
    Residues without extra carbons (G A S D N C H F Y W) give no information (0)."""
    from .refdata import SC_EXPECTED
    E = curv["SC"]
    S = E.shape[0]
    g = _grid("CA")
    per_aa = {}
    for a, vals in SC_EXPECTED.items():
        L = np.zeros(S)
        for m in vals:
            w = np.exp(-0.5 * ((g - m) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)) * DV
            L += np.log(np.maximum(E @ w, 1e-12))
        per_aa[a] = L
    out = np.zeros((S, len(seq)))
    for j in range(1, len(seq)):
        if seq[j] != "P" and seq[j - 1] in per_aa:
            out[:, j] = -per_aa[seq[j - 1]]
    return out
