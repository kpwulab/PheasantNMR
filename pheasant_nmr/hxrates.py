"""Intrinsic (unprotected) amide hydrogen exchange rates of a sequence, for protection factors.

Own implementation of the published parameters:
  Bai, Milne, Mayne, Englander (1993) Proteins 17, 75-86 (primary structure effects).
  Connelly, Bai, Jeng, Englander (1993) Proteins 17, 87-92 (isotope effects).
  Nguyen, Mayne, Phillips, Englander (2018) J Am Soc Mass Spectrom 29, 1936-1939 (reference rates and side-chain factors, with the modified Gly / Asp / Glu values).
  Mori, van Zijl, Shortle (1997) Proteins 28, 325-332 (Asp / Glu at high pH).

Case handled: a protonated protein put into D2O (NH -> ND). The pH meter reading in D2O is corrected to pD = reading + 0.4.
  k_int = Fa ka [D+] Fta(T) + Fb kb [OD-] Ftb(T) + Fb kw Ftw(T)
  Fa = 10^(L_acid(i) + R_acid(i-1)), Fb = 10^(L_base(i) + R_base(i-1))  (L: the residue's own side chain; R: the side chain before it)
  [D+] = 10^-pD, [OD-] = 10^(pD - pKw), pKw(D2O, 20 C) = 15.05; Ft(T) = exp(-Ea/R (1/T - 1/293)), Ea = 14, 17, 19 kcal/mol (acid, base, water).
Asp, Glu, His and the C-terminal carboxyl use the factors of the charged and neutral forms weighted by their fractions (pKa 4.48, 4.93, 7.42 at 278 K, with a small temperature
dependence). Residue 2 carries the N-terminal factor, the last residue the C-terminal one. The first residue and Pro have no amide hydrogen to follow.
Checked against the Englander laboratory spreadsheet HXrates2018_HD (tests/test_hxrates.py); the spreadsheet is not shipped.
"""
from __future__ import annotations

import math
from typing import Optional

R_CAL = 1.987                       # cal / (mol K)
PKW_D = 15.05                       # D2O, 20 C (Connelly et al. 1993)
EA = dict(acid=14000.0, base=17000.0, water=19000.0)      # cal/mol, reference temperature 293 K
# reference rates, H in D2O (Nguyen et al. 2018 Table 1), log10 (M^-1 min^-1; water: min^-1), poly-DL-alanine; oligopeptides: x 2.34, 1.35, 1.585
LOG_K = dict(acid=1.62, base=10.18, water=-1.50)
OLIGO = dict(acid=2.34, base=1.35, water=1.585)
PKA = dict(D=(4.48, 1000.0), E=(4.93, 1083.0), H=(7.42, 7500.0))     # pKa at 278 K, apparent activation energy (cal/mol)

# side-chain factors (Nguyen et al. 2018 Table 2): (acid L, acid R, base L, base R); None: no value (no amide / not defined)
SIDE = {
    "A": (0.00, 0.00, 0.00, 0.00), "R": (-0.59, -0.32, 0.08, 0.22), "N": (-0.58, -0.13, 0.49, 0.32),
    "D0": (0.90, 0.58, 0.10, -0.18), "D+": (-0.90, -0.12, 0.69, 0.60),            # Asp COO- / COOH
    "C": (-0.54, -0.46, 0.62, 0.55), "C2": (-0.74, -0.58, 0.55, 0.46),             # Cys / cystine
    "G": (-0.22, 0.22, -0.03, 0.17), "Q": (-0.47, -0.27, 0.06, 0.20),
    "E0": (-0.90, 0.31, -0.11, -0.15), "E+": (-0.60, -0.27, 0.24, 0.39),           # Glu COO- / COOH
    "H0": (None, None, -0.10, 0.14), "H+": (-0.80, -0.51, 0.80, 0.83),             # His / His+
    "I": (-0.91, -0.59, -0.73, -0.23), "L": (-0.57, -0.13, -0.58, -0.21), "K": (-0.56, -0.29, -0.04, 0.12),
    "M": (-0.64, -0.28, -0.01, 0.11), "F": (-0.52, -0.43, -0.24, 0.06), "P": (None, -0.19, None, -0.24),
    "S": (-0.44, -0.39, 0.37, 0.30), "T": (-0.79, -0.47, -0.07, 0.20), "W": (-0.40, -0.44, -0.41, -0.11),
    "Y": (-0.41, -0.37, -0.27, 0.05), "V": (-0.74, -0.30, -0.70, -0.14),
}
NTERM = (None, -1.32, None, 1.62)          # the free N-terminus (NH3+): R factors on residue 2
CTERM_ACID = dict(charged=0.96, neutral=0.05)      # COO- / COOH, L acid factor of the last residue (titrated with the Glu pKa, as in the spreadsheet)
CTERM_BASE = -1.80


def pd_from_ph(ph_read: float) -> float:
    """the glass electrode in D2O: pD = reading + 0.4"""
    return float(ph_read) + 0.4


def _pk(aa: str, T: float) -> float:
    pk, ea = PKA[aa]
    return -math.log10(10 ** (-pk) * math.exp(-ea * (1.0 / T - 1.0 / 278.0) / R_CAL))


def _titrated(prot: Optional[float], deprot: Optional[float], pk: float, pD: float) -> Optional[float]:
    """log of the fraction-weighted factor: 10^prot x f(protonated) + 10^deprot x f(deprotonated)"""
    if prot is None and deprot is None:
        return None
    a, b = 10 ** (-pk), 10 ** (-pD)
    s = 0.0
    if prot is not None:
        s += 10 ** prot * b / (a + b)
    if deprot is not None:
        s += 10 ** deprot * a / (a + b)
    return math.log10(s)


def side_factors(aa: str, pD: float, T: float) -> tuple:
    """(acid L, acid R, base L, base R) of one residue at this pD and temperature"""
    aa = aa.upper()
    if aa in PKA:
        pk = _pk(aa, T)
        P, D = SIDE[aa + "+"], SIDE[aa + "0"]
        return tuple(_titrated(P[k], D[k], pk, pD) for k in range(4))
    if aa not in SIDE:
        raise ValueError("no exchange factors for residue '%s'" % aa)
    return SIDE[aa]


def kint(sequence: str, ph_read: float, temp_K: float, mol: str = "poly", nterm_free: bool = True, cterm_free: bool = True) -> list:
    """intrinsic exchange rate (1/s) of every residue of ``sequence`` (one-letter); None for the first residue, Pro, and residues without factors.
    ``ph_read``: the pH meter reading in the D2O sample (pD = reading + 0.4)."""
    seq = "".join(ch for ch in str(sequence).upper() if ch.isalpha())
    pD, T = pd_from_ph(ph_read), float(temp_K)
    ka = 10 ** LOG_K["acid"] / 60.0 * (OLIGO["acid"] if mol == "oligo" else 1.0)
    kb = 10 ** LOG_K["base"] / 60.0 * (OLIGO["base"] if mol == "oligo" else 1.0)
    kw = 10 ** LOG_K["water"] / 60.0 * (OLIGO["water"] if mol == "oligo" else 1.0)
    ft = {k: math.exp(-EA[k] * (1.0 / T - 1.0 / 293.0) / R_CAL) for k in EA}
    D, OD = 10 ** (-pD), 10 ** (pD - PKW_D)
    fac = [side_factors(a, pD, T) if a in SIDE or a in PKA else None for a in seq]
    out = []
    for i, a in enumerate(seq):
        if i == 0 or a == "P" or fac[i] is None or fac[i - 1] is None:
            out.append(None)
            continue
        own, prev = fac[i], fac[i - 1]
        if own[0] is None and own[2] is None:
            out.append(None)
            continue
        la = (own[0] or 0.0) + (prev[1] or 0.0)
        lb = (own[2] or 0.0) + (prev[3] or 0.0)
        if i == 1 and nterm_free:
            la += NTERM[1]
            lb += NTERM[3]
        if i == len(seq) - 1 and cterm_free:
            la += _titrated(CTERM_ACID["neutral"], CTERM_ACID["charged"], _pk("E", T), pD)
            lb += CTERM_BASE
        acid = 10 ** la * ka * D * ft["acid"] if own[0] is not None else 0.0
        out.append(acid + 10 ** lb * kb * OD * ft["base"] + 10 ** lb * kw * ft["water"])
    return out


def protection(k_obs: Optional[float], k_int: Optional[float], temp_K: float) -> dict:
    """PF = k_int / k_obs and dG = RT ln PF (kcal/mol, EX2); both rates in the same unit"""
    if not k_obs or not k_int or k_obs <= 0 or k_int <= 0:
        return dict(pf=None, dG=None)
    pf = k_int / k_obs
    return dict(pf=pf, dG=R_CAL * float(temp_K) * math.log(pf) / 1000.0)
