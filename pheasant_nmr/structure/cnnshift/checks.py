"""The checks of the chemical shift tool.  ``analyse`` runs them all and returns one JSON-serialisable dict (see docs/STRUCTURE.md).

* secondary-structure profile (loop / helix / strand per residue) and phi/psi mode of the network ensemble (sequence + shifts only)
* referencing check: the offset of the 13C, 1H and 15N shifts (observed minus expected for the residue types), maximum likelihood
* assignment check: how typical the shifts of a residue are for its residue type (a swapped or misplaced assignment is not)
* structure check (optional): how much of the shift-based phi/psi distribution lies within 60 degrees of the phi/psi of a model

Calibrations and what they were tested on are in the bundle (``Bundle.info()``) and in docs/STRUCTURE.md.  Nothing here says "wrong" or "usable":
labels describe conflict or atypicality, with the false positive rate that was measured for them.
"""
from __future__ import annotations

import datetime
import math

import numpy as np

from . import net, readers
from .net import AA20, ATOMS, CEN, NB, circ

VERSION = "1.0"
GROUPS = {"13C": ([3, 4, 5], 0.05, 8.0, 1.0), "1H": ([0, 1], 0.01, 1.5, 0.2), "15N": ([2], 0.05, 8.0, 2.0)}   # atoms (C, CA, CB; H, HA; N), grid step, range, alarm size (ppm)
VERDICTS = ["no conflict", "possible conflict", "conflict", "strong conflict"]
LEVELS = ["not atypical", "atypical", "strongly atypical", "very strongly atypical"]
SS_LETTER = ["L", "H", "E"]
SS_NAME = {"L": "loop", "H": "helix", "E": "strand"}

_disc_cache = {}


def disc_matrix(radius):
    """[1296, 1296] 1.0 where two cells of the phi/psi grid are within ``radius`` degrees (Euclidean on the torus)"""
    key = float(radius)
    if key not in _disc_cache:
        gphi, gpsi = np.meshgrid(CEN, CEN, indexing="ij")
        gphi, gpsi = gphi.ravel(), gpsi.ravel()
        D = np.sqrt(circ(gphi[:, None], gphi[None, :]) ** 2 + circ(gpsi[:, None], gpsi[None, :]) ** 2)
        _disc_cache[key] = ((D <= radius).astype(np.float64), gphi, gpsi)
    return _disc_cache[key]


# ----------------------------------------------------------------------------------------------------------- numbering and placement
def find_offset(table, one, nums, given="auto"):
    """shift residue number = structure / sequence number - offset; 'auto' takes the offset where the residue names agree best -> (offset, agreement or None)"""
    smap = {int(n): o for n, o in zip(nums, one)}
    named = [(n, d["name"]) for n, d in table.residues.items() if d["name"]]
    if given != "auto":
        return int(given), None
    if not named:
        return 0, None
    best = None
    for off in range(-300, 301):
        hit = sum(1 for n, nm in named if smap.get(n + off) == nm)
        if best is None or hit > best[1]:
            best = (off, hit)
    return best[0], best[1] / len(named)


def place_shifts(table, nums, one, off):
    """X [L, 6] backbone shifts in the order ATOMS for the given residue numbers; residues whose type differs between file and sequence are skipped"""
    L = len(one)
    X = np.full((L, 6), np.nan)
    wrong = 0
    for i, (n, c) in enumerate(zip(nums, one)):
        d = table.residues.get(int(n) - off)
        if d is None:
            continue
        if d["name"] and c != "X" and d["name"] != c:
            wrong += 1
            continue
        for k, a in enumerate(ATOMS):
            if a in d["vals"]:
                X[i, k] = d["vals"][a]
    return X, wrong


# ----------------------------------------------------------------------------------------------------------- referencing
def estimate_offset(mu, sd, aa, X, atoms, step, rng, min_res=20):
    """maximum-likelihood offset of one atom group: (offset, low, high, residues used) or None.  Mixture over loop / helix / strand and 5% broad outliers;
    the interval is the 95% likelihood-ratio interval treating residues as independent (too narrow)."""
    need = min(2, len(atoms))
    use = [i for i in range(len(aa)) if aa[i] < 20 and np.isfinite(X[i, atoms]).sum() >= need]
    if len(use) < min_res:
        return None
    grid = np.arange(-rng, rng + 1e-9, step)
    LL = np.zeros(len(grid))
    for i in use:
        x = X[i, atoms]
        f = np.isfinite(x)
        m = mu[aa[i]][:, atoms][:, f]
        s = sd[aa[i]][:, atoms][:, f]
        r = x[f][None, None, :] - grid[:, None, None] - m[None]
        ll = (-0.5 * (r / s[None]) ** 2 - np.log(s)[None]).sum(-1)
        lo = (-0.5 * (r / (6 * s[None])) ** 2 - np.log(6 * s)[None]).sum(-1)
        LL += np.logaddexp(np.log(0.95) + np.logaddexp.reduce(ll, axis=1), np.log(0.05) + np.logaddexp.reduce(lo, axis=1))
    k = int(np.argmax(LL))
    inside = grid[LL >= LL[k] - 1.92]
    return float(grid[k]), float(inside.min()), float(inside.max()), len(use)


def referencing(bundle, aa, X, correct=()):
    """estimates the offsets and subtracts those named in ``correct`` when the estimate is an alarm (large, and its interval excludes 0) -> (X, dict or None)"""
    if not bundle.has_assign:
        return X, None
    mu, sd, _ = bundle.assign_tables()
    X2 = X.copy()
    out = {}
    for g, (atoms, step, rng, size) in GROUPS.items():
        e = estimate_offset(mu, sd, aa, X, atoms, step, rng)
        alarm = e is not None and abs(e[0]) >= size and (e[1] > 0 or e[2] < 0)
        applied = bool(alarm and g in correct)
        if applied:
            X2[:, atoms] -= e[0]
        out[g] = dict(offset=None if e is None else e[0], low=None if e is None else e[1], high=None if e is None else e[2],
                      n=0 if e is None else e[3], alarm=bool(alarm), applied=applied, alarm_size=size, validated=(g == "13C"))
    return X2, out


# ----------------------------------------------------------------------------------------------------------- assignment check
def aa_post(mu, sd, a_i, x, q):
    """(-log posterior of residue type a_i given its shifts x, most probable residue type, its posterior); mixture over the secondary structure probabilities q"""
    f = np.isfinite(x)
    ll = (-0.5 * ((x[f] - mu[:, :, f]) / sd[:, :, f]) ** 2 - np.log(sd[:, :, f])).sum(-1)
    m = ll + np.log(np.clip(q, 1e-6, 1))[None, :]
    mx = m.max(1, keepdims=True)
    per = mx[:, 0] + np.log(np.exp(m - mx).sum(1))
    top = per.max()
    logp = per - (top + np.log(np.exp(per - top).sum()))
    return float(-logp[a_i]), int(np.argmax(logp)), float(np.exp(logp.max()))


def assignment(bundle, aa, X, progress=None):
    """scores of every residue with at least 3 backbone shifts: dict(score, best, bpost, level) arrays (level -1 = not scored) or None"""
    if not bundle.has_assign:
        return None
    mu, sd, thr = bundle.assign_tables()
    L = len(aa)
    pos = net.positions(L)
    feat = net.features(aa, X, bundle.med, bundle.scale)
    score = np.full(L, np.nan)
    best = np.full(L, -1)
    bpost = np.full(L, np.nan)
    for i in range(L):
        if progress and i % 10 == 0:
            progress(i / max(1, L), "assignment check")
        if np.isfinite(X[i]).sum() < 3 or aa[i] >= 20:
            continue
        score[i], best[i], bpost[i] = aa_post(mu, sd, int(aa[i]), X[i], net.hidden_ss(bundle, aa, pos, feat, i))
    level = np.where(np.isfinite(score), (score >= thr[2]).astype(int) + (score >= thr[1]) + (score >= thr[0]), -1)
    return dict(score=score, best=best, bpost=bpost, level=level, thr=[float(x) for x in thr])


# ----------------------------------------------------------------------------------------------------------- structure check
def structure_check(bundle, Pr, c, S, nsh, use_plddt):
    DISC, _, _ = disc_matrix(bundle.radius)
    L = len(c)
    ang = np.isfinite(S["phi"]) & np.isfinite(S["psi"])
    bx = np.clip(((np.nan_to_num(S["phi"]) + 180.0) // 10).astype(int), 0, NB - 1)
    by = np.clip(((np.nan_to_num(S["psi"]) + 180.0) // 10).astype(int), 0, NB - 1)
    bi = bx * NB + by
    pB = np.full(L, np.nan)
    pB[ang] = (Pr[ang] * DISC[bi[ang]]).sum(1)
    u = np.log((1 - pB + bundle.eps) / (pB + bundle.eps))
    mu, sd, w, th = bundle.calib(use_plddt)
    if use_plddt:
        pl = np.array(S["bfac"], dtype=float)
        if np.isfinite(pl).any() and np.nanmax(pl) <= 1.5:
            pl = pl * 100.0
        F = np.stack([u, c, np.nan_to_num(pl, nan=70.0) / 100.0, u * c], 1)
    else:
        F = np.stack([u, c, u * c], 1)
    sc = w[0] + ((F - mu) / sd) @ w[1:]
    verdict = np.array([VERDICTS[0]] * L, dtype=object)
    verdict[sc >= th[0]] = VERDICTS[1]
    verdict[sc >= th[1]] = VERDICTS[2]
    verdict[sc >= th[2]] = VERDICTS[3]
    uninf = (nsh == 0) | ~ang
    verdict[uninf] = "uninformative"
    sc = np.where(uninf, np.nan, sc)
    return dict(pB=pB, u=u, score=sc, verdict=verdict, ang=ang)


# ----------------------------------------------------------------------------------------------------------- helpers for the result
def _num(x, nd=3):
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def segments(ss, nums, ok, letter, minlen=4):
    segs, cur = [], []
    for i in range(len(ss) + 1):
        if i < len(ss) and ss[i] == letter and ok[i]:
            cur.append(i)
        else:
            if len(cur) >= minlen:
                segs.append("%d-%d" % (nums[cur[0]], nums[cur[-1]]))
            cur = []
    return segs


def parse_correct(correct):
    if not correct:
        return ()
    if isinstance(correct, str):
        return tuple(x.strip() for x in correct.split(",") if x.strip())
    return tuple(correct)


# ----------------------------------------------------------------------------------------------------------- the whole analysis
def analyse(bundle, table, structure=None, sequence=None, offset="auto", use_plddt=False, correct_offsets="", force=False, progress=None, first_residue=1):
    """Run the checks.

    table      ShiftTable (readers.read ...)           structure  dict of pdbio.read_backbone (optional)
    sequence   CS-only mode: sequence string / FASTA / {number: letter}; default: the residue names of the table
    offset     'auto' or an integer: shift residue number = sequence number - offset
    use_plddt  use the B-factor column of the structure as pLDDT (AF2 / AF3 / Boltz models only)
    correct_offsets  '' or '13C' or '13C,1H,15N': subtract the estimated referencing offsets (only when they are alarms)
    """
    warnings = list(table.warnings)
    correct = parse_correct(correct_offsets)
    if use_plddt and structure is None:
        raise ValueError("pLDDT needs a structure")
    if use_plddt and not bundle.has_plddt:
        raise ValueError("this bundle has no pLDDT calibration")

    # ---- sequence and numbering
    if structure is not None:
        one, nums = list(structure["one"]), np.array(structure["nums"])
    elif sequence:
        seq = readers.parse_sequence(readers.read_text(sequence)) if not isinstance(sequence, dict) else dict(sequence)
        ks = sorted(seq)
        one = [seq[k] if seq[k] in AA20 else "X" for k in ks]
        nums = np.array(ks)
        if ks == list(range(1, len(ks) + 1)):                 # a plain sequence (letters, FASTA): numbered from first_residue
            nums = first_residue + np.arange(len(one))
    else:
        s, lo = table.sequence_string()
        if not s:
            raise ValueError("the shift list is empty")
        if sum(1 for c in s if c != "X") < 0.5 * len(s):
            raise ValueError("the shift list does not give residue names for most residues: give the sequence")
        one = [c if c in AA20 else "X" for c in s]
        nums = lo + np.arange(len(one))
    L = len(one)
    off, agree = find_offset(table, one, nums, offset) if (structure is not None or sequence) else (0, None)
    if offset != "auto":
        off = int(offset)
    if agree is not None and agree < 0.8 and not force:
        raise ValueError("the residue names of the shift list agree with the %s for only %.0f%% of its residues even at the best numbering offset (%d); "
                         "check that they belong together, or force" % ("structure" if structure is not None else "sequence", 100 * agree, off))
    aa = np.array([AA20.index(c) if c in AA20 else 20 for c in one], np.int64)
    X, wrong = place_shifts(table, nums, one, off)
    if wrong:
        warnings.append("%d residues have a different residue type in the shift list and in the %s; their shifts were not used" % (wrong, "structure" if structure is not None else "sequence"))
    nx = sum(1 for c in one if c == "X")
    if nx:
        warnings.append("%d positions have an unknown residue type (X)" % nx)

    # ---- checks
    X, ref = referencing(bundle, aa, X, correct)
    nsh = np.isfinite(X).sum(1)
    Ps, Pr = net.ensemble(bundle, aa, X)
    DISC, gphi, gpsi = disc_matrix(bundle.radius)
    mode = Pr.argmax(1)
    cconf = (Pr * DISC[mode]).sum(1)
    asg = assignment(bundle, aa, X, progress)
    stc = structure_check(bundle, Pr, cconf, structure, nsh, use_plddt) if structure is not None else None
    if progress:
        progress(1.0, "done")

    # ---- result
    ss = np.array(SS_LETTER)[Ps.argmax(1)]
    inf = nsh > 0
    rows = []
    for i in range(L):
        r = dict(resnum=int(nums[i]), resname=one[i], n_shifts=int(nsh[i]),
                 p_loop=_num(Ps[i, 0]), p_helix=_num(Ps[i, 1]), p_strand=_num(Ps[i, 2]), ss=str(ss[i]), ss_conf=_num(Ps[i].max()),
                 phi_cs=_num(gphi[mode[i]], 0), psi_cs=_num(gpsi[mode[i]], 0), cs_conf=_num(cconf[i]))
        if asg is not None:
            ok = asg["level"][i] >= 0
            r["assign"] = dict(score=_num(asg["score"][i], 2), level=int(asg["level"][i]) if ok else None, label=LEVELS[asg["level"][i]] if ok else "not scored",
                               best_type=AA20[asg["best"][i]] if ok else None, best_posterior=_num(asg["bpost"][i], 2))
        if stc is not None:
            r["structure"] = dict(phi=_num(structure["phi"][i], 1), psi=_num(structure["psi"][i], 1), plddt=_num(structure["bfac"][i], 1) if use_plddt else None,
                                  p_struct=_num(stc["pB"][i]), inconsistency=_num(stc["u"][i], 2), score=_num(stc["score"][i], 2), verdict=str(stc["verdict"][i]))
        rows.append(r)

    summary = dict(
        n_residues=L, n_with_shifts=int(inf.sum()), n_with_4plus_atoms=int((nsh >= 4).sum()),
        ss_counts={SS_NAME[k]: int(((ss == k) & inf).sum()) for k in SS_LETTER},
        segments={"helix": segments(ss, nums, inf, "H"), "strand": segments(ss, nums, inf, "E")})
    if asg is not None:
        n = int((asg["level"] >= 0).sum())
        fpr = bundle.meta.get("assign_fpr", [0.005, 0.01, 0.02])
        summary["assignment"] = dict(scored=n, flagged={LEVELS[3]: int((asg["level"] >= 3).sum()), LEVELS[2]: int((asg["level"] >= 2).sum()), LEVELS[1]: int((asg["level"] >= 1).sum())},
                                     expected_false_flags={LEVELS[3]: round(fpr[0] * n, 1), LEVELS[2]: round(fpr[1] * n, 1), LEVELS[1]: round(fpr[2] * n, 1)}, thresholds=asg["thr"])
    if stc is not None:
        summary["structure"] = dict(counts={v: int((stc["verdict"] == v).sum()) for v in VERDICTS + ["uninformative"]}, plddt_used=bool(use_plddt))
    if ref is not None and ref["13C"]["alarm"] and not ref["13C"]["applied"]:
        warnings.append("the 13C shifts look mis-referenced (offset %+.2f ppm); the results use the shifts as given; run again with the correction (13C) after checking the estimate" % ref["13C"]["offset"])

    return dict(
        format="pheasant-cnnshift", version=VERSION, created=datetime.datetime.now().isoformat(timespec="seconds"),
        bundle=bundle.info(),
        input=dict(shifts=dict(source=table.source, format=table.format, n_residues=len(table.residues), n_values=table.n_values, atoms=table.atom_counts()),
                   structure=None if structure is None else dict(chain=structure["chain"], n_residues=len(structure["nums"]))),
        options=dict(offset=offset, use_plddt=bool(use_plddt), correct_offsets=list(correct)),
        numbering=dict(offset=int(off), name_agreement=None if agree is None else round(agree, 3)),
        sequence="".join(one), referencing=ref, residues=rows, summary=summary, warnings=warnings,
        scope=["judges the local backbone (phi/psi) and the typicality of shifts for the residue type, not the global fold or domain arrangement",
               "the assignment check cannot find swaps between residues of the same type, referencing offsets or subtle errors; tested on synthetic errors only",
               "the structure check was calibrated with Boltz-2 structures against NMR ensembles of rigid residues and tested on two AF3 models; flexible regions are not validated",
               "1H and 15N referencing estimates are not validated; only 13C is corrected by default",
               "no conflict means no evidence of a conflict was found; uninformative means no shifts for the residue or no phi/psi in the structure"])
