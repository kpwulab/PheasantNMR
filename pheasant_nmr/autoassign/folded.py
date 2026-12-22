"""Folded peaks: the user is asked to confirm each one (CA / CB too) and the answer is remembered.

A peak outside the spectral window of an axis appears one window (SW) away. 15N of the HSQC: ubiquitin A46 (window 101.49-130.49 ppm, seen at 103.92, true 132.92). 13C of the
triple-resonance spectra: ICV84 jobs 23 / 24 (CBCA(CO)NH / HNCACB with 13C 14-64 ppm): Thr CB (68-72) seen at about 20 ppm. After the assignment, an assigned N / CA / CB far
from its expected shift (S2CS or typical) while the shift one window up or down fits it is listed as a candidate; nothing is changed until the person answers. A "yes" keeps the
observed value as ``<atom>_obs`` and puts the unfolded value in ``<atom>`` (shift lists, deposition; for CA / CB also the side-chain step of the next run, which starts from
them); a "no" is remembered and the candidate is not asked again. Decisions are kept in the result and re-applied by the next run (same residue and atom, same observed value
within 0.05 ppm). Keys of the decisions: "46" for 15N (as before), "46:CB" for a carbon. A 15N candidate keeps its old fields ``N_obs`` / ``N_unfolded``."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

Z_FAR, Z_FIT, MIN_GAIN, SD_MIN = 3.5, 2.5, 2.0, 1.5         # z of the observed 15N, z of the unfolded one, required improvement; floor of the 15N uncertainty (ppm)
SD_MIN_C = 1.0                                              # floor of the CA / CB uncertainty (ppm)
RANGE = dict(N=(95.0, 140.0), CA=(38.0, 70.0), CB=(12.0, 78.0))     # where an unfolded value may be


def _sw(expdir: str, nuc: str, files) -> Optional[float]:
    """the spectral width (ppm) of the first axis of ``nuc`` among the acquNs files ``files``"""
    from ..bruker import read_jcamp
    for name in files:
        f = os.path.join(expdir, name)
        if not os.path.isfile(f):
            continue
        a = read_jcamp(f)
        try:
            if str(a.get("NUC1", "")).strip("<> ").upper() == nuc.upper():
                return float(a["SW"])
        except (KeyError, ValueError, TypeError):
            continue
    return None


def sw_15n(expdir: str) -> Optional[float]:
    """the 15N spectral width (ppm) of a 2D HSQC (acqu2s SW)"""
    from ..bruker import read_jcamp
    f = os.path.join(expdir, "acqu2s")
    if not os.path.isfile(f):
        return None
    a = read_jcamp(f)
    try:
        return float(a["SW"])
    except (KeyError, ValueError, TypeError):
        return None


def sw_13c(expdir: str) -> Optional[float]:
    """the 13C spectral width (ppm) of an experiment (the indirect axis whose NUC1 is 13C; acqu2s / acqu3s / acqu4s)"""
    return _sw(expdir, "13C", ("acqu2s", "acqu3s", "acqu4s"))


def key(residue: int, atom: str = "N") -> str:
    return str(int(residue)) if atom == "N" else "%d:%s" % (int(residue), atom)


def candidates(rows: List[dict], prior: Dict[tuple, list], sw: Optional[float], min_p: float = 0.5, atom: str = "N") -> List[dict]:
    """[dict(residue, aa, atom, obs, unfolded, k, sw, expected, sd, z_obs, z_unfolded)] for the assigned atoms (``atom``: N, CA or CB) whose shift fits the expectation better one
    window away (15N: also ``N_obs`` / ``N_unfolded``)"""
    if not sw:
        return []
    out = []
    lo, hi = RANGE[atom]
    for r in rows:
        if r.get(atom) is None or r.get(atom + "_obs") is not None:
            continue
        pr = r.get("p") if atom == "N" else ((r.get("pa") or {}).get(atom, r.get("p")))
        if (pr or 0) < min_p:
            continue
        pv = prior.get((r["residue"], atom)) or []
        if not pv:
            continue
        mu, sd = float(pv[0][0]), max(float(pv[0][1]), SD_MIN if atom == "N" else SD_MIN_C)
        z0 = abs(r[atom] - mu) / sd
        best = None
        for k in (1, -1, 2, -2):
            n1 = r[atom] + k * sw
            z1 = abs(n1 - mu) / sd
            if best is None or z1 < best[0]:
                best = (z1, k, n1)
        z1, k, n1 = best
        if z0 > Z_FAR and z1 < Z_FIT and z1 < z0 - MIN_GAIN and lo < n1 < hi:
            c = dict(residue=int(r["residue"]), aa=r.get("aa"), atom=atom, obs=round(float(r[atom]), 3), unfolded=round(float(n1), 3), k=int(k), sw=round(float(sw), 3),
                     expected=round(mu, 2), sd=round(sd, 2), z_obs=round(z0, 1), z_unfolded=round(z1, 1))
            if atom == "N":
                c.update(N_obs=c["obs"], N_unfolded=c["unfolded"])
            out.append(c)
    return out


def _atom(c: dict) -> str:
    return c.get("atom") or "N"


def _obs(c: dict) -> float:
    return float(c["obs"] if "obs" in c else c["N_obs"])


def _unf(c: dict) -> float:
    return float(c["unfolded"] if "unfolded" in c else c["N_unfolded"])


def _note(c: dict) -> str:
    nuc = "15N" if _atom(c) == "N" else "13C (%s)" % _atom(c)
    return "%s unfolded by %+d spectral width%s (%.2f ppm): observed %.2f, used %.2f (confirmed by the user)" % (nuc, c["k"], "" if abs(c["k"]) == 1 else "s", c["k"] * c["sw"], _obs(c), _unf(c))


def _set(r: dict, c: dict):
    a = _atom(c)
    r[a + "_obs"], r[a] = _obs(c), _unf(c)
    notes = [t for t in (r.get("folded") or "").split("; ") if t and not t.startswith(_note(c).split(" unfolded")[0] + " unfolded")]
    r["folded"] = "; ".join(notes + [_note(c)])


def _unset(r: dict, c: dict):
    a = _atom(c)
    if r.get(a + "_obs") is not None:
        r[a] = r.pop(a + "_obs")
        head = _note(c).split(" unfolded")[0] + " unfolded"
        rest = [t for t in (r.get("folded") or "").split("; ") if t and not t.startswith(head)]
        if rest:
            r["folded"] = "; ".join(rest)
        else:
            r.pop("folded", None)


def apply(rows: List[dict], cand: List[dict], decisions: Dict[str, dict]) -> List[dict]:
    """apply the remembered answers to ``rows``; returns the candidates with their state (yes / no / ask)"""
    by = {r["residue"]: r for r in rows}
    out = []
    for c in cand:
        a = _atom(c)
        d = decisions.get(key(c["residue"], a))
        state = "ask"
        if d and abs(float(d.get("obs", d.get("N_obs", 1e9))) - _obs(c)) <= 0.05:
            state = "yes" if d.get("accept") else "no"
        if state == "yes":
            _set(by[c["residue"]], c)
        out.append(dict(c, state=state))
    return out


def accepted(decisions: Dict[str, dict]) -> Dict[tuple, tuple]:
    """{(residue, atom): (observed, unfolded)} of the "yes" answers (the side-chain step of the next run starts from the unfolded CA / CB)"""
    out = {}
    for k, d in (decisions or {}).items():
        if not d.get("accept"):
            continue
        r, _, a = k.partition(":")
        out[(int(r), a or "N")] = (float(d.get("obs", d.get("N_obs"))), float(d.get("unfolded", d.get("N_unfolded"))))
    return out


def decide(result: dict, residue: int, accept: bool, atom: str = "N") -> dict:
    """record the answer for ``residue`` / ``atom`` in a saved SpinWeave result (in place) and apply / undo it on the rows"""
    R = result["result"]
    F = R.setdefault("folded", dict(candidates=[], decisions={}))
    c = next((x for x in F.get("candidates", []) if x["residue"] == int(residue) and _atom(x) == atom), None)
    if c is None:
        raise ValueError("%s %s is not a folded-peak candidate" % (residue, atom))
    d = dict(accept=bool(accept), atom=atom, obs=_obs(c), unfolded=_unf(c))
    if atom == "N":
        d.update(N_obs=_obs(c), N_unfolded=_unf(c))
    F.setdefault("decisions", {})[key(residue, atom)] = d
    r = next(x for x in R["rows"] if x["residue"] == int(residue))
    if accept:
        _set(r, c)
    else:
        _unset(r, c)
    c["state"] = "yes" if accept else "no"
    return F
