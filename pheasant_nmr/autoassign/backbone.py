"""Backbone assignment: from the peak lists of the triple-resonance experiments to the residue of every HSQC peak, with a probability for each.

    HSQC + HNCA, HN(CO)CA, HNCO, HN(CA)CO, HNCACB (CBCANH), CBCA(CO)NH   [+ (H)N(CA)NNH ("HNN") lists as undirected link evidence]

The method:

1. The lists are calibrated against each other (``calibrate``: one constant offset for H, N, 13C aliphatic and CO of every list).
2. The HSQC peaks are the roots (peaks of one NH within the tolerance are merged); the 13C reference of the data against the shift predictor is estimated (``absref``) and used
   to score; the data keep their own reference.
3. A spin system is built for every root (CA, CB, CO of residue i and of i-1, seen in more than one spectrum; the sign of the CB peaks is used when the heights carry it).
4. The evidence of every root for every residue (shift predictor with its width, random coil by default or S2CS) and of every pair of roots for being neighbours (the i / i-1
   values that coincide) is turned into energies; chain inference along the sequence (forward-backward, ``crf``) gives the marginal probability of every root at every position;
   a one-to-one decoding gives the assignment and a consensus over runs with different widths a second, stricter confidence.
5. (H)N(CA)NNH lists add the undirected link evidence between roots.

Nothing here reads files outside what it is given. The shift predictor is an array: ``mu[j] = (CA, CB, CO)`` and ``sigma[j]`` of residue j of the sequence
(``random_coil_predictor``, or the S2CS shift predictor of Pheasant NMR for a structure).

Limits: peaks that are noise or artifacts are recognised only by their lack of consistent links; a list with no CB at all, or without the i-1 spectra, gives a weaker result
(see ``docs/SPINWEAVE.md``).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import absref, crf, evidence as ev, hnn, sidechain as sc
from .calibrate import calibrate
from .model import PeakList
from .refdata import RC, SIGMA, SS_SHIFT
from .spinsys import build, dedupe_roots, discover_roots, two_residue_roots, channel_values

# the evidence module keeps its kernel width in module variables (``ev.set_kernel``): one run at a time, and every run starts from the default kernel and puts it back. (The prototype did not:
ABS13_WARN = 1.0                         # ppm: an estimate of the 13C reference against the predictor at least this large is reported as a warning (smaller ones: a note, see LACS)
# the absolute 13C offset search of a run used the kernel the PREVIOUS run had left, so a result depended on what had been run before in the same process: 3.1 or 3.0 ppm for the CO offset.)
_LOCK = threading.Lock()


def _default_kernel() -> dict:
    return {"CA": ev.KSIG, "CB": ev.KSIG, "CO": ev.KSIG}

CLASSES = (("certain (>=98%)", 0.98), ("80-98%", 0.80), ("50-80%", 0.50), ("<50%", 0.10), ("failed (<10%)", 0.0))     # below 10 % a root is placed but the assignment is not claimed


def classify(p: float) -> str:
    return next(name for name, lo in CLASSES if p >= lo)


# ------------------------------------------------------------------------------------------------------------------------------ the shift predictor
def random_coil_predictor(seq: str, ss: Optional[str] = None):
    """``(mu, sigma)`` [len(seq), 3] of (CA, CB, CO): random coil statistics, plus the secondary-structure shifts when ``ss`` (a string of H / E / C) is given. No CB for a Gly (nan)."""
    mu = np.array([[RC[a][0], RC[a][1] if RC[a][1] is not None else np.nan, RC[a][2]] for a in seq], float)
    sg = np.tile(np.array([SIGMA["CA"], SIGMA["CB"], SIGMA["CO"]]), (len(seq), 1))
    if ss:
        for j, c in enumerate(ss):
            mu[j] = mu[j] + np.array(SS_SHIFT[c])
    return mu, sg


# ------------------------------------------------------------------------------------------------------------------------------ links between roots
def _near(a: np.ndarray, b: np.ndarray, tol: float) -> np.ndarray:
    """the values of ``a`` that have a partner in ``b``"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0)
    d = np.abs(a[:, None] - b[None, :]).min(1)
    return a[d <= tol]


def _match(x: np.ndarray, y: np.ndarray, tol: float) -> bool:
    return len(x) > 0 and len(y) > 0 and bool((np.abs(x[:, None] - y[None, :]) <= tol).any())


def channel_sets(ss, signed: bool, tol: Dict[str, float]):
    """The six sets of a spin system that decide a link s -> t: CA(i), CA(i-1), CB(i), CB(i-1), CO(i), CO(i-1) as far as two spectra agree; CA and CB of the HNCACB and CBCA(CO)NH are
    told apart by the sign of the peaks when ``signed``."""
    c = ss.cands

    def g(k):
        if k not in c and k.split("_")[0] in c:
            return c[k.split("_")[0]]                      # a list that is not split by sign
        return c.get(k, np.zeros(0))
    t = tol["CA"]
    if signed:
        ca_i = _near(g("HNCA"), g("CBCANH_CA"), t)
        p_ca = np.unique(np.round(np.concatenate([_near(g("HNcoCA"), g("CBCAcoNH_CA"), t), _near(g("HNcoCA"), g("HNCA"), t), _near(g("CBCAcoNH_CA"), g("CBCANH_CA"), t)]), 2))
        cb_i, p_cb = g("CBCANH_CB"), _near(g("CBCAcoNH_CB"), g("CBCANH_CB"), t)
    else:
        ca_i = _near(g("HNCA"), g("CBCANH"), t)
        p_ca = np.unique(np.round(np.concatenate([_near(g("HNcoCA"), g("CBCAcoNH"), t), _near(g("HNcoCA"), g("HNCA"), t), _near(g("CBCAcoNH"), g("CBCANH"), t)]), 2))
        cb_i, p_cb = g("CBCANH"), _near(g("CBCAcoNH"), g("CBCANH"), t)
    return ca_i, p_ca, cb_i, p_cb, g("HNcaCO"), _near(g("HNCO"), g("HNcaCO"), tol["CO"])


def channel_counts(S, tol: Dict[str, float]) -> np.ndarray:
    """cnt[a, b] = how many of the three channels (CA, CB, CO) say that b follows a"""
    n = len(S)
    cnt = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a != b:
                cnt[a, b] = _match(S[a][0], S[b][1], tol["CA"]) + _match(S[a][2], S[b][3], tol["CB"]) + _match(S[a][4], S[b][5], tol["CO"])
    return cnt


def root_quality(S, cnt: np.ndarray) -> np.ndarray:
    """own evidence + the best link in + the best link out: the junk-root filter"""
    base = np.array([sum(len(x) > 0 for x in (s[0], s[1], s[3], s[5])) for s in S])
    return base + cnt.max(1) + cnt.max(0)


# ------------------------------------------------------------------------------------------------------------------------------ the result
@dataclass
class BackboneResult:
    seq: str
    roots: np.ndarray                      # [n_roots, 2] (N, H) of the HSQC roots
    calibration: str                       # the report of the calibration
    offsets: Dict[str, float]              # the 13C offsets of the data against the predictor (ppm that would be added to the lists); used to score only, the data are not moved
    decision: Dict[int, tuple]             # root -> (position in seq (0-based), probability)
    consensus: Dict[int, tuple]            # position -> (root, fraction of the runs that agree)
    marginals: np.ndarray                  # [n_roots, len(seq)] marginal probabilities after the one-to-one step
    warnings: List[str] = field(default_factory=list)
    quality: Optional[np.ndarray] = None   # the junk-root filter value of every root
    prior_check: List[dict] = field(default_factory=list)   # the known assignments that were given (fixed or considered) and what the result says about each: agree / conflict / not placed
    spectra_offsets: Dict[str, Dict[str, float]] = field(default_factory=dict)   # list name -> {frame: offset (ppm) added to that axis}: the offsets of every spectrum (calibration against the others; no absolute 13C offset)
    shifts: Dict[int, dict] = field(default_factory=dict)   # position (0-based) -> {N, H, CA, CB, CO}: the shifts of the assigned root (as measured, after the calibration between the spectra; no absolute offset applied)
    twins: Dict[int, int] = field(default_factory=dict)     # root -> the other copy of an amide position that holds two residues (both ways)

    def rows(self, first_number: int = 1) -> List[dict]:
        """One row for every residue: number, letter, N, H of its root, probability, class, consensus fraction, and CA, CB, CO with ``pa`` = the probability behind each shift (the probability of the root
        that gave it: the root of the residue itself, or the root of the NEXT residue for a value seen as i-1). A **proline has no HN and no root, but gets its CA, CB and CO from the next residue**."""
        pos = {j: (s, p) for s, (j, p) in self.decision.items()}
        pof = {s: p for s, (j, p) in self.decision.items()}
        out = []
        for j, aa in enumerate(self.seq):
            row = dict(residue=j + first_number, aa=aa, root=None, N=None, H=None, p=None, cls="proline (no HN)" if aa == "P" else "not assigned", consensus=None, CA=None, CB=None, CO=None, pa={})
            if aa != "P" and j in pos:
                s, p = pos[j]
                row.update(root=int(s), N=float(self.roots[s, 0]), H=float(self.roots[s, 1]), p=float(p), cls=classify(p))
                row["pa"].update(N=float(p), H=float(p))
            sh = self.shifts.get(j, {})
            if sh.get("stats"):                                          # mean / SD / n over all observations; the reported value stays the strip value
                row["stats"] = {a: dict(mean=round(v["mean"], 4), sd=round(v["sd"], 4), n=v["n"], src=v["src"]) for a, v in sh["stats"].items()}
            alts = {k: [round(x, 3) for x in v] for k, v in (sh.get("alts") or {}).items() if len(v) > 1}
            if alts:                                                     # the candidates of equal support (recheck.py uses them for a residue CNNShift finds atypical)
                row["alts"] = alts
            for k in ("CA", "CB", "CO"):
                if sh.get(k) is not None:
                    row[k] = float(sh[k])
                    src = sh.get("src", {}).get(k)
                    if src in pof:                                       # one experiment alone: low confidence
                        row["pa"][k] = float(pof[src]) * (LOW_SUPPORT_W if (sh.get("n") or {}).get(k, 2) < 2 else 1.0)
                    if (sh.get("n") or {}).get(k) is not None:
                        row.setdefault("support", {})[k] = dict(n=sh["n"][k], lists=sh["tags"][k])
            if j in self.consensus:
                row["consensus"] = float(self.consensus[j][1])
            out.append(row)
        return out

    def summary(self) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for r in self.rows():
            c[r["cls"]] = c.get(r["cls"], 0) + 1
        return c


# ------------------------------------------------------------------------------------------------------------------------------ the run
def hnn_links(hnn_lists: Sequence[PeakList], roots: np.ndarray, how: str = "mean") -> Optional[np.ndarray]:
    """The link evidence of the (H)N(CA)NNH lists between roots, [n, n]; the lists are combined by their ``mean`` (or ``max``)."""
    Ls = [hnn.link_llr(pl, roots, p_detect=0.85 if "12.5" in pl.name else 0.7)[0] for pl in hnn_lists]
    if not Ls:
        return None
    if len(Ls) == 1:
        return Ls[0]
    return np.mean(Ls, 0) if how == "mean" else np.maximum.reduce(Ls)


def run_backbone(lists: Sequence[PeakList], seq: str, mu: Optional[np.ndarray] = None, sigma: Optional[np.ndarray] = None, hnn_lists: Sequence[PeakList] = (),
                 sidechain_lists: Sequence[PeakList] = (), *, signed: bool = True, min_quality: int = 4, w_hnn: float = 1.0, merge_tol: float = 0.15, kernel_factor: float = 1.5,
                 absolute_13c: bool = True, unique: bool = True, unfold_hnn: bool = False, w_proton: float = 0.5, use_noe: bool = False, w_noe: float = 1.0,
                 fixed_xy: Sequence[tuple] = (), soft_xy: Sequence[tuple] = (), soft_bonus: float = 5.0) -> BackboneResult:
    """Assign the HSQC peaks of ``lists`` (a PeakList of kind HSQC and the 3D lists; ``hnn_lists`` the HNCANNH ones) to the residues of ``seq``.

    mu, sigma     the predicted (CA, CB, CO) and their width for every residue, [len(seq), 3]; default: random coil.
    signed        the CB peaks of the HNCACB / CBCA(CO)NH are of the opposite sign to the CA peaks (True: use it where the heights carry both signs).
    min_quality   a root needs this much evidence (own peaks + its best link in and out) to count; it is the filter against noise and side-chain roots.
    sidechain_lists  more evidence for the backbone from side-chain experiments (kinds ``CcoNH`` = C(CO)NH: the carbons of the side chain of i-1; ``TOCSY`` = 15N-TOCSY-HSQC, ``HBHAcoNH``,
                  ``HcoNH`` = H(CCO)NH: the aliphatic protons of i and i-1; ``NOESY`` = 15N-NOESY-HSQC, only with ``use_noe``). On the test data they raise the number of certain residues clearly;
                  the NOESY adds nothing there. ``w_proton`` and ``w_noe`` are the weights of the proton and NOE evidence.
    soft_xy       the same kind of assignments, but as strong evidence only: the energy of that residue at that root is lowered by ``soft_bonus`` (about a factor e^5 in likelihood), so the data can still
                  overrule a wrong one; ``BackboneResult.prior_check`` says for each whether the result agrees.
    fixed_xy      assignments that are known (kept from earlier work): (15N, 1H, position in ``seq``) of HSQC peaks; the root nearest to each is fixed to that residue (the rest is assigned around them).
    unfold_hnn    the (H)N(CA)NNH lists are folded in the origin-N dimension in some experiments: estimate the folding and unfold them, and add the amides that the HNN confirms but the HSQC lacks as
                  roots (``hnn.estimate_fold`` / ``unfold`` / ``discover_roots``).
    """
    if mu is None or sigma is None:
        mu, sigma = random_coil_predictor(seq)
    by_kind = {pl.kind: pl for pl in lists}
    if "HSQC" not in by_kind:
        raise ValueError("an HSQC peak list is needed (its peaks are the roots)")
    warnings: List[str] = []
    for k in ("HNCA", "CBCANH", "HNCO"):
        if k not in by_kind:
            warnings.append("no %s list: the assignment is weaker" % k)
    with _LOCK:
        ev.KSIG_CH.update(_default_kernel())
        try:
            return _run_locked(lists, seq, mu, sigma, hnn_lists, sidechain_lists, by_kind, warnings, signed, min_quality, w_hnn, merge_tol, kernel_factor, absolute_13c, unique, unfold_hnn,
                               w_proton, use_noe, w_noe, fixed_xy, soft_xy, soft_bonus)
        finally:
            ev.KSIG_CH.update(_default_kernel())


def _run_locked(lists, seq, mu, sigma, hnn_lists, sidechain_lists, by_kind, warnings, signed, min_quality, w_hnn, merge_tol, kernel_factor, absolute_13c, unique, unfold_hnn, w_proton, use_noe, w_noe, fixed_xy=(), soft_xy=(), soft_bonus=5.0):
    if True:
        hsqc = by_kind["HSQC"]
        roots, mult = dedupe_roots(hsqc.xyz.copy())
        hn = list(hnn_lists)
        # the HNN lists are calibrated together with the HSQC and the 3D lists, the 3D lists among themselves
        cal_all = calibrate(list(lists) + hn) if hn else None
        hc = [l for l in cal_all.apply(hn)] if cal_all else []
        if hc and unfold_hnn:
            fold, _ = hnn.estimate_fold(hc, roots)
            hc = [hnn.unfold(p, roots, fold) for p in hc]
            new, _ = hnn.discover_roots(hc, roots)
            if len(new):
                roots = np.vstack([roots, new])
                warnings.append("%d amide(s) added as roots that the HNN lists confirm and the HSQC lacks" % len(new))
        tri = [l for l in lists if l.kind != "HSQC"]
        if tri:                                                      # amides that the triple-resonance spectra resolve and the 2D HSQC picked as one peak (or lacks)
            new3 = discover_roots(calibrate(list(lists)).apply(tri), roots)
            if len(new3):
                roots = np.vstack([roots, new3])
                warnings.append("%d amide(s) added as roots that at least three triple-resonance spectra show and the HSQC lacks (often two amides that the HSQC picked as one peak): %s" % (
                    len(new3), ", ".join("15N %.2f / 1H %.3f" % (n_, h_) for n_, h_ in new3)))
        twins: Dict[int, int] = {}                                   # root -> its copy and back: one amide position that holds two residues
        if tri:                                                      # two residues exactly on one amide position (no 3D separates them): the root is taken twice
            sy0 = build(calibrate(list(lists)).apply(list(lists)), roots, cb_sign=(-1 if signed else None), merge_tol=merge_tol)
            dup = two_residue_roots(sy0)
            if dup:
                n0 = len(roots)
                roots = np.vstack([roots, roots[dup]])
                for k_, d_ in enumerate(dup):
                    twins[d_], twins[n0 + k_] = n0 + k_, d_
                warnings.append("%d amide position(s) hold two residues (two CA(i-1) values, each confirmed by a second spectrum): the root is used twice: %s" % (
                    len(dup), ", ".join("15N %.2f / 1H %.3f" % tuple(roots[d_]) for d_ in dup)))
        spec_off: Dict[str, Dict[str, float]] = {}

        def keep(cal_, ls_):
            for l_ in ls_:
                spec_off.setdefault(l_.name, {}).update({f_: float(cal_.offset(l_.name, f_)) for f_ in l_.frames})
        if cal_all is not None:
            keep(cal_all, hn)
        scl = {l.kind: l for l in sidechain_lists}
        cco = [scl["CcoNH"]] if "CcoNH" in scl else []
        E_H = A_H = nn = an = None
        if any(k in scl for k in ("TOCSY", "HBHAcoNH", "HcoNH", "NOESY")):
            cal_sc = calibrate(list(lists) + list(sidechain_lists))
            cs_ = {l.kind: l for l in cal_sc.apply([l for l in sidechain_lists if l.kind != "CcoNH"])}
            if "TOCSY" in cs_ and "HBHAcoNH" in cs_:      # the aliphatic 1H axes have no list of their own to vote with: the offset of the amide H of the list is applied to them
                cs_["TOCSY"].xyz[:, 0] += cal_sc.offset("TOCSY", "H") - cal_sc.offset("HBHAcoNH", "H")
            if "NOESY" in cs_:
                cs_["NOESY"].xyz[:, 0] += cal_sc.offset("NOESY", "H")
            keep(cal_sc, [l for l in sidechain_lists if l.kind != "CcoNH"])
            col = sc.collect(cs_, roots)
            if any(k in cs_ for k in ("TOCSY", "HBHAcoNH", "HcoNH")):
                E_H, A_H = sc.proton_energy(col, seq), sc.proton_link(col)
            if use_noe and "NOESY" in cs_:
                nn, an = sc.noe_link(col, None, roots)
        cal = calibrate(list(lists) + cco)
        cl = cal.apply(list(lists) + cco)
        keep(cal, list(lists) + cco)
        est: Dict[str, float] = {}
        if absolute_13c:
            # (the 13C baseline must not drift with the predictor): the offset of the data against the predictor is estimated (absref) and the
            # assignment is made with the data moved by it, exactly as before (the spin systems use absolute ppm ranges, e.g. Gly CA, Ser / Thr CB), but the REPORTED shifts and
            # the offsets of the spectra do not carry it: they stay on the data's own reference (before, random coil moved ICV68 CA by -0.20 and CO by +0.30 ppm in the tables).
            # A large estimate (>= 1 ppm) is a referencing error the person is told about.
            present = {f for l in cl for f in l.frames}
            for fr in ("CALI", "CO"):
                if fr not in present:                                     # no list of this kind (for example no HNCO / HN(CA)CO): nothing to measure (the search
                    continue                                              # gave its edge, -5 ppm, and a false referencing warning)
                d, _, _ = absref.best_offset(cl, roots, seq, mu, sigma, fr, -5.0, 5.0, 0.5, signed_cb=(-1 if signed else None))
                est[fr] = float(d)
                for l in cl:
                    for ax, f in enumerate(l.frames):
                        if f == fr:
                            l.xyz[:, ax] += d
            big_ = {fr: d for fr, d in est.items() if abs(d) >= ABS13_WARN}
            if big_:
                warnings.append("13C reference: the measured %s sit %s ppm from the expected shifts: a referencing error of this size usually means spectra processed without the water / DSS referencing. "
                                "The shifts are reported as measured (not moved); the assignment compared them with the expected shifts with this offset taken into account. Check the processing (13C reference) and run again."
                                % (" and ".join({"CALI": "CA / CB", "CO": "CO"}[k] for k in big_), " / ".join("%+.2f" % (-v) for v in big_.values())))
        ev.set_kernel(cal.sigma.get("CALI"), cal.sigma.get("CO"), factor=kernel_factor)
        tol = dict(CA=float(np.clip(2.5 * cal.sigma.get("CALI", 0.12), 0.15, 0.6)), CB=float(np.clip(2.5 * cal.sigma.get("CALI", 0.12), 0.15, 0.6)),
                   CO=float(np.clip(2.5 * cal.sigma.get("CO", 0.04), 0.08, 0.4)))
        sy = build(cl, roots, cb_sign=(-1 if signed else None), merge_tol=merge_tol)
        S = [channel_sets(s, signed, tol) for s in sy]
        cnt = channel_counts(S, tol)
        quality = root_quality(S, cnt)
        Q = quality >= min_quality
        curv = ev.curves(sy, {l.kind for l in cl}, signed)
        Eadj = ev.adjacency_energy(curv)
        L = hnn_links(hc, roots) if hc else None
        if L is not None:
            Eadj = Eadj - w_hnn * L
        if A_H is not None:
            Eadj = Eadj + A_H
        if nn is not None:
            Eadj = Eadj + w_noe * (nn + an)
        extra = None
        if cco:
            extra = 1.0 * ev.sc_energy(curv, seq)
        if E_H is not None:
            extra = w_proton * E_H if extra is None else extra + w_proton * E_H
        # the free amine of the
        # first residue is usually not seen, and SpinWeave placed a peak there with high confidence in R4 (both pH), XYZ and ubiquitin. The search runs without
        # residue 1; afterwards it may take one of the roots left over (_first_residue_later). A known assignment given for residue 1 keeps it in the search.
        first_open = len(seq) > 1 and seq[0] != "P" and not any(p_ is not None and int(p_) == 0 for _n, _h, p_ in list(fixed_xy) + list(soft_xy))
        no_first = None
        if first_open:
            no_first = np.zeros((len(roots), len(seq)))
            no_first[:, 0] = 1e3
        cons = crf.consensus_runs(curv, Eadj, seq, mu, sigma, ev, Q, extra=_plus(extra, no_first))
        Ecs = ev.cs_energy_mu(curv, seq, mu, sigma * 0.6) + (extra if extra is not None else 0.0)
        fixed: Dict[int, int] = {}
        for n_, h_, pos_ in fixed_xy:                                    # assignments that are known: the root nearest to the peak is fixed to its residue
            d_ = ((roots[:, 0] - n_) / 0.3) ** 2 + ((roots[:, 1] - h_) / 0.03) ** 2
            k_ = int(np.argmin(d_))
            if d_[k_] <= 4.0 and 0 <= pos_ < len(seq) and seq[pos_] != "P" and k_ not in fixed and pos_ not in fixed.values():
                fixed[k_] = int(pos_)
            else:
                warnings.append("a known assignment (15N %.2f, 1H %.3f, residue %d) could not be used: no root there, a proline, or the residue is taken twice" % (n_, h_, (pos_ + 1) if pos_ is not None else -1))
        if fixed_xy:
            warnings.append("%d known assignment(s) kept as they are (the rest is assigned around them)" % len(fixed))
        given: list = []                                                  # [(root, position, mode)] of every known assignment that found a root, for the check after the decision
        for n_, h_, pos_ in soft_xy:
            d_ = ((roots[:, 0] - n_) / 0.3) ** 2 + ((roots[:, 1] - h_) / 0.03) ** 2
            k_ = int(np.argmin(d_))
            if d_[k_] <= 4.0 and 0 <= pos_ < len(seq) and seq[pos_] != "P":
                Ecs = Ecs.copy()
                Ecs[k_, pos_] -= soft_bonus
                given.append((k_, int(pos_), "considered"))
            else:
                warnings.append("a known assignment (15N %.2f, 1H %.3f, residue %d) could not be used: no root there or a proline" % (n_, h_, (pos_ + 1) if pos_ is not None else -1))
        given += [(k_, p_, "fixed") for k_, p_ in fixed.items()]
        assert Ecs.shape == (len(roots), len(seq)), Ecs.shape
        rts, marg = crf.marginals(_plus(Ecs, no_first), Eadj, seq, np.ones_like(Q), 2.0, 2.0, fixed=fixed or None)
        if unique:
            marg = crf.uniquify(marg)
        dec = crf.decode(rts, marg, seq)
        if first_open:
            dec, marg = _first_residue_later(Ecs, Eadj, seq, Q, dec, marg)
    prior_check = []
    for k_, pos_, how in given:                                       # does the result agree with what the person gave?
        placed = dec.get(k_)
        prior_check.append(dict(root=int(k_), N=float(roots[k_, 0]), H=float(roots[k_, 1]), given=int(pos_), found=None if placed is None else int(placed[0]), p=None if placed is None else float(placed[1]),
                                p_given=float(marg[pos_, k_]), how=how,
                                status="agree" if placed is not None and placed[0] == pos_ else "conflict" if placed is not None else "not placed"))
    shifts = _combined_shifts(dec, sy, roots, tol, seq)                   # every atom from all its observations (own strip + the i-1 peaks of the next residue)
    if twins:
        _twin_shifts(shifts, dec, sy, twins, mu)
    _shift_stats(shifts, dec, cl, roots, tol)                        # mean, SD and n of every atom over all its observations
    for d in shifts.values():                                        # the reported shifts on the data's own 13C reference (the offset against the predictor was for the assignment only)
        for k, fr in (("CA", "CALI"), ("CB", "CALI"), ("CO", "CO")):
            if k in d and fr in est:
                d[k] -= est[fr]
                if k in d.get("stats", {}):
                    d["stats"][k]["mean"] -= est[fr]
                if k in d.get("alts", {}):
                    d["alts"][k] = [x - est[fr] for x in d["alts"][k]]
    return BackboneResult(seq=seq, roots=roots, calibration=cal.report(), offsets=est, decision=dict(dec), consensus=dict(cons), marginals=marg, warnings=warnings, quality=quality, shifts=shifts, spectra_offsets=spec_off, prior_check=prior_check,
                          twins=dict(twins))


# the reported CA, CB, CO of a residue (author
# ):
# the candidates of the residue's own strip and the i-1 peaks of the NEXT residue's strip are pooled; each candidate counts the experiments (own or i-1) that have a
# peak at it; the most supported one is taken, also when one experiment alone has it (then ``LOW_SUPPORT_W`` x the probability in ``pa``). Ties: an experiment that
# sees CA only (HNCA, HNcoCA) first, then the smaller spread. The signed CBCANH counts its CA-sign peaks for CA, its CB-sign peaks for CB. R4-pH3 E51: own HNCA
# 55.73 + HNcoCA / HNCA (i-1) of D52 = 3 experiments against 1 for its CB 30.75 (the CBCANH peak there has the CB sign).
LOW_SUPPORT_W = 0.6
CA_ONLY = ("HNCA", "HNcoCA")
I1_ONLY = ("HNcoCA (i-1)", "CBCAcoNH (i-1)", "HNCO (i-1)")              # the experiments of the next strip that see residue i-1 only


FIRST_MIN_P = 0.5      # the probability a left-over root needs to be given to residue 1 after the search


def _plus(a, b):
    """a + b where either may be None"""
    if b is None:
        return a
    return b if a is None else a + b


def _first_residue_later(Ecs, Eadj, seq, Q, dec, marg):
    """Residue 1 after the search: every placed root stays where it is (fixed); the chain model is run once more with residue 1
    open, so only the roots left over (not placed, or parked with p < FIRST_MIN_P) can go there, scored by their own shifts against residue 1 and by the link to residue 2. The best one is taken when
    its probability reaches FIRST_MIN_P; otherwise residue 1 stays empty. Returns (decision, marginals with row 0 from this run)."""
    fixed = {int(s): int(j) for s, (j, p) in dec.items() if p >= FIRST_MIN_P}       # the decoding also parks the roots it could not place (p ~ 0): those count as left over
    rts, m2 = crf.marginals(Ecs, Eadj, seq, np.ones_like(Q), 2.0, 2.0, fixed=fixed or None)
    K = len(rts)
    if K == 0:
        return dec, marg
    k = int(np.argmax(m2[0, :K]))
    marg = marg.copy()
    marg[0] = m2[0]
    s = int(rts[k])
    if m2[0, k] >= FIRST_MIN_P and s not in fixed:
        dec = dict(dec)
        dec[s] = (0, float(m2[0, k]))                                               # a root parked elsewhere with p < FIRST_MIN_P moves to residue 1
    return dec, marg


def _strip(ss, kind, sign=None):
    """the carbon values of one list at a spin system's root; ``sign`` "CA" / "CB" takes the split of a signed list when it exists"""
    if ss is None:
        return np.zeros(0)
    if sign and (kind + "_" + sign) in ss.cands:
        return np.asarray(ss.cands[kind + "_" + sign], float)
    return np.asarray(ss.cands.get(kind, np.zeros(0)), float)


def _pool(cand_sets: Dict[str, np.ndarray], support_sets: Dict[str, np.ndarray], ctol: float, exclude=()):
    """candidates (from ``cand_sets``) ranked by the number of ``support_sets`` with a peak within ``ctol``: [(value, n, tags)] best first; ``exclude``: values not taken"""
    out = []
    for arr in cand_sets.values():
        for c in arr:
            if any(abs(c - e) <= ctol for e in exclude if e is not None):
                continue
            tags, vals = [], []
            for tag, a in support_sets.items():
                if a.size:
                    k = int(np.argmin(np.abs(a - c)))
                    if abs(a[k] - c) <= ctol:
                        tags.append(tag)
                        vals.append(float(a[k]))
            if not tags:
                continue
            v = float(np.mean(vals))
            if any(abs(v - u[0]) <= ctol for u in out):
                continue
            out.append((v, len(tags), tags, float(np.mean(np.abs(np.array(vals) - v))) if len(vals) > 1 else 0.0))
    out.sort(key=lambda t: (-t[1], -any(x.split(" ")[0] in CA_ONLY for x in t[2]), t[3]))
    return [(v, n, tags) for v, n, tags, _ in out]


def _per(ss, kind, sign=None, only_signed=False, suffix="", keep=None) -> Dict[str, np.ndarray]:
    """one entry per LIST of ``kind`` at a spin system's root (several lists of one kind, e.g. an HNCACB and a BEST HNCACB, each count as an experiment):
    {list name + suffix: carbon values}; ``sign`` takes the signed split of a list when it has one (``only_signed``: nothing without it); ``keep``: a filter of the values"""
    if ss is None:
        return {}
    names = sorted({k[1] for k in getattr(ss, "per", {}) if k[0] == kind})
    if not names:                                                     # a spin system of an older build: the merged values of the kind
        v = _strip(ss, kind, sign) if not only_signed else (np.asarray(ss.cands[kind + "_" + sign], float) if (kind + "_" + sign) in ss.cands else np.zeros(0))
        return {kind + suffix: np.array([x for x in v if keep is None or keep(x)])} if len(v) else {}
    out = {}
    for nm in names:
        if sign and (kind + "_" + sign, nm) in ss.per:
            v = ss.per[(kind + "_" + sign, nm)]
        elif only_signed:
            continue
        else:
            v = ss.per[(kind, nm)]
        v = np.array([x for x in np.asarray(v, float) if keep is None or keep(x)])
        if len(v):
            out[nm + suffix] = v
    return out


def _i1(tag: str) -> bool:
    """an experiment of the next strip that sees residue i-1 only (HNcoCA, CBCA(CO)NH, HNCO), whichever of its lists"""
    return tag.endswith("(i-1)") and tag.split(" ")[0] in ("HNcoCA", "CBCAcoNH", "HNCO")


def _combined_shifts(dec: dict, sy, roots: np.ndarray, tol: dict, seq: str = "") -> Dict[int, dict]:
    """``shifts[j]`` = N, H of the residue's root and CA, CB, CO pooled over its own strip and the next residue's i-1 peaks, every list of every kind counted as one
    experiment; ``src`` (the root behind each value: the residue's own when its strip has the value), ``n`` (experiments behind each value), ``tags`` and ``alts`` (other
    candidates with at least n - 1 experiments)"""
    pos = {j: s_ for s_, (j, _p) in dec.items() if not (0 <= j < len(seq) and seq[j] == "P")}    # a proline has no HN: a root placed there (p ~ 0) gives nothing
    shifts: Dict[int, dict] = {}
    I = " (i-1)"
    for j in sorted(set(pos) | {j - 1 for j in pos if j >= 1}):
        s0, s1 = pos.get(j), pos.get(j + 1)
        own, nxt = (sy[s0] if s0 is not None else None), (sy[s1] if s1 is not None else None)
        d = shifts.setdefault(j, {"src": {}})
        if s0 is not None:
            d["N"], d["H"] = float(roots[s0, 0]), float(roots[s0, 1])
            d["src"].update(N=int(s0), H=int(s0))
        prev_own = [x for k in ("HNcoCA", "CBCAcoNH") for x in _strip(own, k)]     # the own strip's i-1 peaks (the CA / CB of the residue before)
        ctol = tol.get("CA", 0.35)
        # CA candidates: HNCA and the CA-sign CBCANH peaks of the own strip, HNcoCA (and a signed CBCA(CO)NH) of the next strip - the next strip's HNCA / CBCANH also
        # hold the next residue's own CA, so they only add support
        ca = _pool({**_per(own, "HNCA"), **_per(own, "CBCANH", "CA", True), **_per(own, "HNCACBi", "CA", True), **_per(nxt, "HNcoCA", suffix=I), **_per(nxt, "CBCAcoNH", "CA", True, I)},
                   {**_per(own, "HNCA"), **_per(own, "CBCANH", "CA"), **_per(own, "HNCACBi", "CA"), **_per(nxt, "HNcoCA", suffix=I), **_per(nxt, "CBCAcoNH", "CA", suffix=I),
                    **_per(nxt, "HNCA", suffix=I), **_per(nxt, "CBCANH", "CA", suffix=I)}, ctol)
        ca = [t for t in ca if not any(abs(t[0] - x) <= ctol for x in prev_own) or any(_i1(x) for x in t[2])]
        CA = ca[0][0] if ca else None
        # CB candidates: the CB of HNCACB (own strip: i and i-1) and of CBCA(CO)NH (next strip: this residue); without signs the CA values are kept out
        ca_own = [c for c in [CA] + list(_strip(own, "HNCA")) if c is not None]
        ca_nxt = [c for c in [CA] + list(_strip(nxt, "HNcoCA")) if c is not None]
        cb_own = {**_per(own, "CBCANH", "CB", True), **{k: v for k, v in _per(own, "CBCANH", keep=lambda x: all(abs(x - c) > ctol for c in ca_own)).items()
                                                         if not (own is not None and ("CBCANH_CB", k) in getattr(own, "per", {}))},
                  **_per(own, "HNCACBi", "CB", True), **{k: v for k, v in _per(own, "HNCACBi", keep=lambda x: all(abs(x - c) > ctol for c in ca_own)).items()
                                                         if not (own is not None and ("HNCACBi_CB", k) in getattr(own, "per", {}))}}
        cb_nxt = {**_per(nxt, "CBCAcoNH", "CB", True, I), **{k + I: v for k, v in _per(nxt, "CBCAcoNH", keep=lambda x: all(abs(x - c) > ctol for c in ca_nxt)).items()
                                                              if not (nxt is not None and ("CBCAcoNH_CB", k) in getattr(nxt, "per", {}))}}
        cb = _pool({**{k: np.array([x for x in v if 10.0 <= x <= 75.0]) for k, v in cb_own.items()}, **cb_nxt},
                   {**cb_own, **cb_nxt, **_per(nxt, "CBCANH", "CB", suffix=I)}, tol.get("CB", 0.35))
        cb = [t for t in cb if not any(abs(t[0] - x) <= ctol for x in prev_own) or any(_i1(x) for x in t[2])]
        prev_co = list(_strip(own, "HNCO"))
        co = _pool({**_per(own, "HNcaCO"), **_per(nxt, "HNCO", suffix=I)},
                   {**_per(own, "HNcaCO"), **_per(nxt, "HNCO", suffix=I), **_per(nxt, "HNcaCO", suffix=I)}, tol.get("CO", 0.35))
        co = [t for t in co if not any(abs(t[0] - x) <= tol.get("CO", 0.35) for x in prev_co) or any(_i1(x) for x in t[2])]
        prev = shifts.get(j - 1, {})
        for k, lst in (("CA", ca), ("CB", cb), ("CO", co)):
            if prev.get(k) is not None:                                   # a value of the residue before (its i-1 peak in this strip), not confirmed by an i-1-only experiment of the next strip
                lst = [t for t in lst if abs(t[0] - prev[k]) > tol.get(k, 0.35) or any(_i1(x) for x in t[2])] or []
            if not lst:
                continue
            v, n, tags = lst[0]
            d[k] = v
            d.setdefault("n", {})[k] = n
            d.setdefault("tags", {})[k] = tags
            d["src"][k] = int(s0) if (s0 is not None and any("(i-1)" not in t for t in tags)) else int(s1 if s1 is not None else s0)
            alts = [v] + [x for x, m, _ in lst[1:] if m >= max(1, n - 1)]
            if len(alts) > 1:
                d.setdefault("alts", {})[k] = alts
        if len(d) == 1 and not d["src"]:
            del shifts[j]
    return shifts


# every observation of an atom: the residue's own strip
# and the strip of the NEXT residue (the i-1 peaks), one peak per list and root (the nearest within the tolerance of the reported value, inside the strip window)
OWN = {"CA": ("HNCA", "CBCANH", "HNCACBi"), "CB": ("CBCANH", "HNCACBi"), "CO": ("HNcaCO",)}
NEXT = {"CA": ("HNcoCA", "CBCAcoNH", "HNCA", "CBCANH"), "CB": ("CBCAcoNH", "CBCANH"), "CO": ("HNCO", "HNcaCO")}
NH_KINDS = ("HNCA", "HNcoCA", "HNCO", "HNcaCO", "CBCANH", "CBCAcoNH", "CcoNH", "HcoNH", "TOCSY", "HBHAcoNH", "HBHANH", "HNCANNH", "NOESY")
STRIP_N, STRIP_H = 0.35, 0.025


def _shift_stats(shifts: Dict[int, dict], dec: dict, cl, roots: np.ndarray, tol: dict) -> None:
    """``shifts[j]["stats"][atom] = dict(mean, sd, n, src)`` (``sd`` with n - 1; 0 for one observation) from the calibrated lists ``cl``"""
    root_at = {j: s_ for s_, (j, _p) in dec.items()}
    by = {}
    for l in cl:
        by.setdefault(l.kind, []).append(l)

    def strip(l, s_):
        nh = l.nh()
        return (np.abs(nh[:, 0] - roots[s_, 0]) <= STRIP_N) & (np.abs(nh[:, 1] - roots[s_, 1]) <= STRIP_H)

    for j, d in shifts.items():
        st = {}
        s0 = root_at.get(j)
        if s0 is not None:                                           # N, H: the HSQC root and the nearest peak of every HN-based list
            for atom, ax_name, t_ in (("N", "N", STRIP_N), ("H", "H", STRIP_H)):
                vals, src = [float(roots[s0, 0 if atom == "N" else 1])], ["HSQC"]
                for kind in NH_KINDS:
                    for l in by.get(kind, []):
                        m = strip(l, s0)
                        if m.any():
                            nh = l.nh()[m]
                            k_ = int(np.argmin(((nh[:, 0] - roots[s0, 0]) / STRIP_N) ** 2 + ((nh[:, 1] - roots[s0, 1]) / STRIP_H) ** 2))
                            vals.append(float(nh[k_, 0 if atom == "N" else 1])); src.append(l.name)
                st[atom] = (vals, src)
        for atom in ("CA", "CB", "CO"):
            v0 = d.get(atom)
            if v0 is None:
                continue
            fr = "CO" if atom == "CO" else "CALI"
            vals, src = [], []
            for kinds, s_ in ((OWN[atom], root_at.get(j)), (NEXT[atom], root_at.get(j + 1))):
                if s_ is None:
                    continue
                for kind in kinds:
                    for l in by.get(kind, []):
                        if not l.has(fr):
                            continue
                        m = strip(l, s_)
                        if not m.any():
                            continue
                        c = l.xyz[m, l.axis(fr)]
                        k_ = int(np.argmin(np.abs(c - v0)))
                        if abs(c[k_] - v0) <= tol.get(atom, 0.3):
                            vals.append(float(c[k_])); src.append(l.name + ("" if s_ == root_at.get(j) else " (i-1)"))
            if vals:
                st[atom] = (vals, src)
        d["stats"] = {a: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v), src=sorted(set(sr))) for a, (v, sr) in st.items()}


def _twin_shifts(shifts: Dict[int, dict], dec: dict, sy, twins: Dict[int, int], mu) -> None:
    """The two copies of a root of two residues have the same peaks, so the single values of the spin system belong to one of them only. Each channel's values (two clusters, or one
    when the two residues share it) are split between the two residues so that they agree best with the neighbours (the i-1 value of the next residue, the own value of the residue
    before; 0.3 ppm 13C, 0.15 ppm CO) or, without a neighbour, with the prediction (1.5 ppm)."""
    pos = {j: s_ for s_, (j, _p) in dec.items()}
    IDX = {"CA": 0, "CB": 1, "CO": 2}
    done = set()
    for a, b in twins.items():
        if (b, a) in done or a not in dec or b not in dec:
            continue
        done.add((a, b))
        v = channel_values(sy[a])
        ja, jb = dec[a][0], dec[b][0]

        def target(j, k, own):
            """the value residue j should have in channel k (own: the residue's own value; else the value of residue j as seen by j+1)"""
            if own:
                nb = pos.get(j + 1)
                t_ = getattr(sy[nb], k + "p", None) if nb is not None and nb not in twins else None
            else:
                nb = pos.get(j)
                t_ = getattr(sy[nb], k, None) if nb is not None and nb not in twins else None
            if t_ is not None and np.isfinite(t_):
                return float(t_), (0.15 if k == "CO" else 0.3)
            m = mu[j, IDX[k]] if 0 <= j < len(mu) else np.nan
            return (float(m), 1.5) if np.isfinite(m) else (None, 1.0)
        for k in ("CA", "CB", "CO"):
            for own, key, jj in ((True, k, (ja, jb)), (False, k + "p", (ja - 1, jb - 1))):
                c = v[key] + (v["all_" + k] if own else [])                 # an own value can coincide with an i-1 value of the other residue: all values are candidates,
                c = sorted(set(round(x, 3) for x in c))                    # the i-1 values with a small penalty
                if not c:
                    continue
                tol_ = 0.15 if k == "CO" else 0.3
                best = None
                for x in c:
                    for y in (c if len(c) == 1 else [z for z in c if z != x]):
                        cost = 0.0
                        for val, j in ((x, jj[0]), (y, jj[1])):
                            t_, s_ = target(j, k, own)
                            cost += 0.0 if t_ is None else ((val - t_) / s_) ** 2
                            if own and any(abs(val - u) <= tol_ for u in v[k + "p"]):
                                cost += 2.0
                        if best is None or cost < best[0]:
                            best = (cost, x, y)
                for val, j, src in ((best[1], jj[0], a), (best[2], jj[1], b)):
                    if j < 0:
                        continue
                    d = shifts.setdefault(j, {})
                    d.setdefault("src", {})
                    if own or d["src"].get(k) in (a, b) or k not in d:
                        d[k] = float(val)
                        d["src"][k] = int(src)


# ------------------------------------------------------------------------------------------------------------------------------ numbers for a report
def atom_stats(rows: Sequence[dict]) -> Dict[str, dict]:
    """For every backbone atom: how many residues can have it, how many were found, and at which confidence (p of the root behind the shift): ``expected`` (N, H: not a Pro; CB: not a Gly), ``found``,
    ``certain`` (p >= 0.98), ``p80`` (>= 0.8). The shifts of a proline count for CA, CB and CO."""
    out = {}
    for at in ("N", "H", "CA", "CB", "CO"):
        exp = [r for r in rows if not (at in ("N", "H") and r["aa"] == "P") and not (at == "CB" and r["aa"] == "G")]
        got = [r for r in exp if r[at] is not None]
        pa = [r["pa"].get(at) for r in got]
        out[at] = dict(expected=len(exp), found=len(got), certain=sum(1 for v in pa if v is not None and v >= 0.98), p80=sum(1 for v in pa if v is not None and v >= 0.8))
    return out


def overall(rows: Sequence[dict]) -> dict:
    """The success numbers of a run, from its rows (``BackboneResult.rows``): the residues that can have an HN (all but Pro) and how many of them are assigned, at which confidence, and ``atoms``
    (``atom_stats``): how many N, H, CA, CB and CO were found, the shifts of the prolines included. ``mean_p`` is the mean probability over all residues that can have an HN (failed and missing ones count with their own p, 0 if none), ``mean_p_assigned`` over the assigned ones only."""
    exp = [r for r in rows if r["aa"] != "P"]
    assigned = [r for r in exp if r["p"] is not None and r["p"] >= 0.10]                    # a root placed with p < 10 % is a failed assignment, not an assignment
    n = max(len(exp), 1)
    cnt = lambda lo, hi=1.01: sum(1 for r in assigned if lo <= r["p"] < hi)              # noqa: E731
    atoms = atom_stats(rows)
    pro = [r for r in rows if r["aa"] == "P"]
    sh_found, sh_exp = sum(v["found"] for v in atoms.values()), sum(v["expected"] for v in atoms.values())
    return dict(residues=len(rows), prolines=len(rows) - len(exp), expected=len(exp), assigned=len(assigned), assigned_pct=100.0 * len(assigned) / n, not_assigned=len(exp) - len(assigned),
                success_pct=100.0 * cnt(0.8) / n,                       # the share of the residues that can have an HN that are assigned with a probability of at least 80 %
                completeness_pct=100.0 * len(assigned) / n,             # the share that has an assignment at all (probability of at least 10 %)
                shifts_pct=100.0 * sh_found / max(sh_exp, 1),           # the share of the backbone shifts (N, H, CA, CB, CO) that exist and were found (the CA, CB, CO of a Pro included)
                certain=cnt(0.98), certain_pct=100.0 * cnt(0.98) / n, p80=cnt(0.8), p80_pct=100.0 * cnt(0.8) / n, p50=cnt(0.5), p50_pct=100.0 * cnt(0.5) / n, below50=cnt(0.1, 0.5),
                failed=sum(1 for r in exp if r["p"] is not None and r["p"] < 0.10),
                mean_p=sum((r["p"] if r["p"] is not None else 0.0) for r in exp) / n if exp else None,                    # all residues that can have an HN: a failed or missing one counts with its p (0 if none)
                mean_p_assigned=(sum(r["p"] for r in assigned) / len(assigned)) if assigned else None, ca=atoms["CA"]["found"], cb=atoms["CB"]["found"], co=atoms["CO"]["found"],
                glycines=sum(1 for r in rows if r["aa"] == "G"), atoms=atoms, pro_with_shifts=sum(1 for r in pro if r["CA"] is not None or r["CB"] is not None or r["CO"] is not None))


def caveat_regions(rows: Sequence[dict], threshold: float = 0.8) -> List[dict]:
    """The stretches of the sequence to look at: consecutive residues (a Pro does not end a stretch: it has no HN and cannot be assigned from the HSQC) that are not assigned or have a probability
    below ``threshold``. -> [dict(first, last, n, min_p, kind)], ``kind`` = "not assigned" when no residue of the stretch has a root, "low confidence" otherwise."""
    out, cur = [], []
    for r in rows:
        if "score" in r:                                                    # the score of the whole residue (a proline has one: no exception)
            bad = r["score"] < threshold
        else:
            bad = r["aa"] != "P" and (r["p"] is None or r["p"] < threshold)
        if bad:
            cur.append(r)
        elif r["aa"] == "P" and cur and "score" not in r:
            continue
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    res = []
    for g in out:
        ps = [r.get("score", r["p"]) for r in g if r.get("score", r["p"]) is not None and r.get("score", r["p"]) >= 0.10]                     # a failed assignment (p < 10 %) counts as none
        res.append(dict(first=g[0]["residue"], last=g[-1]["residue"], n=len(g), min_p=min(ps) if ps else None, kind="low confidence" if ps else "not assigned"))
    return res


def report_text(rows: Sequence[dict], inputs: Optional[dict] = None, threshold: float = 0.8) -> str:
    """A text for a report: the success numbers, the stretches to look at and the residues that are not certain."""
    o, cv = overall(rows), caveat_regions(rows, threshold)
    L = ["Backbone assignment (Pheasant NMR SpinWeave)"]
    if inputs:
        L += ["expected shifts: %s" % inputs.get("predictor", ""), "lists: " + ", ".join("%s (job %s)" % (l["kind"], l["job"]) for l in inputs.get("lists", []))]
    L += ["", "SUCCESS RATE %.0f %%: residues assigned with a probability of at least 80 %% (of the %d that can have an HN)" % (o["success_pct"], o["expected"]),
          "COMPLETENESS %.0f %%: residues with an assignment (probability of at least 10 %%); backbone shifts found %.0f %%" % (o["completeness_pct"], o["shifts_pct"]), "", "%d residues, %d without a proline; %d assigned (%.0f %%), %d not assigned or failed (probability below 10 %%: %d)" % (o["residues"], o["expected"], o["assigned"], o["assigned_pct"], o["not_assigned"], o["failed"]),
          "certain (probability >= 98 %%): %d (%.0f %%); >= 80 %%: %d (%.0f %%); >= 50 %%: %d (%.0f %%); below 50 %%: %d" % (o["certain"], o["certain_pct"], o["p80"], o["p80_pct"], o["p50"], o["p50_pct"], o["below50"]),
          "mean probability over all %d residues that can have an HN (a failed or missing one counts with its own probability, 0 if none): %s; over the assigned ones only: %s" % (o["expected"], "%.2f" % o["mean_p"] if o["mean_p"] is not None else "-", "%.2f" % o["mean_p_assigned"] if o["mean_p_assigned"] is not None else "-"),
          "shifts found (of those that can exist): " + ", ".join("%s %d/%d" % (k, v["found"], v["expected"]) for k, v in o["atoms"].items()) + "; the prolines get CA, CB and CO from the next residue (%d of %d have some)" % (o["pro_with_shifts"], o["prolines"]), "",
          "To look at (not assigned, or probability < %.0f %%): %s" % (100 * threshold, "none" if not cv else "")]
    for c in cv:
        L.append("  %s (%d): %s%s" % (("residue %d" % c["first"]) if c["first"] == c["last"] else "residues %d-%d" % (c["first"], c["last"]), c["n"], c["kind"], "" if c["min_p"] is None else ", lowest probability %.2f" % c["min_p"]))
    low = [r for r in rows if r["p"] is not None and r["p"] < 0.98]
    if low:
        L += ["", "assigned but not certain: " + ", ".join("%s%d (%.2f)" % (r["aa"], r["residue"], r["p"]) for r in low)]
    return "\n".join(L) + "\n"
