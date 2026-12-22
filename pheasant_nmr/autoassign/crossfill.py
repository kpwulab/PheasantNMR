"""Backbone CA / CB that the HN-based spectra did not give, filled from the side-chain spectra (author).

Protons the same way: the HA of the residue (HA2 / HA3 of a glycine) from the side-chain row of its CA,
with the spectra that saw the proton (15N-TOCSY, H(CCO)NH / HBHA(CO)NH of the next residue, the HCCH / CCH-TOCSY, the 13C-NOESY diagonal) as ``support``.

The side-chain assignment reads the residue's carbons from the HCCH-TOCSY and CCH-TOCSY strips (CA-CB, CB-CG ... within the residue) and from the C(CO)NH strip of the
next residue (its carbons as i-1). A backbone row without a CA or a CB takes the side-chain value when at least one of those spectra has a peak there
(``evidence`` of the side-chain row), with ``support`` naming them and ``pa`` = the side-chain probability (x LOW_SUPPORT_W with one spectrum). CNNShift and the
recheck judge it afterwards like any other value."""
from typing import List

from .backbone import LOW_SUPPORT_W

NAMES = {"cconh": "C(CO)NH (i-1)", "hcch": "HCCH-TOCSY", "cch": "CCH-TOCSY", "diag_hcch": "HCCH-TOCSY", "diag_cch": "CCH-TOCSY"}
H_NAMES = {"hown": "15N-TOCSY", "hprev": "H(CCO)NH / HBHA(CO)NH (i-1)", "hcch": "HCCH-TOCSY", "cch": "CCH-TOCSY", "diag_hcch": "HCCH-TOCSY", "diag_cch": "CCH-TOCSY",
           "diag_noe": "13C-NOESY"}
TOL = 0.3                       # ppm: a CB this close to the residue's CA is not taken as its CB


def fill(rows: List[dict], side_rows: List[dict]) -> List[dict]:
    """fills ``rows`` in place; returns one record per filled atom: residue, aa, atom, value, n, lists"""
    by = {}
    for x in side_rows or []:
        if x.get("carbon") in ("CA", "CB") and x.get("C") is not None and not x.get("dup"):
            ev = [NAMES[e] for e in (x.get("evidence") or []) if e in NAMES]
            if ev:
                by.setdefault((x["residue"], x["carbon"]), []).append((float(x["C"]), ev, float(x.get("pa") if x.get("pa") is not None else x.get("p") or 0.0)))
    out = []
    for r in rows:
        for atom in ("CA", "CB"):
            if r.get(atom) is not None or (atom == "CB" and r.get("aa") == "G"):
                continue
            obs = by.get((r["residue"], atom))
            if not obs:
                continue
            v = sum(o[0] for o in obs) / len(obs)
            if atom == "CB" and r.get("CA") is not None and abs(v - r["CA"]) <= TOL:
                continue
            lists = sorted({e for o in obs for e in o[1]})
            r[atom] = v
            r.setdefault("pa", {})[atom] = max(o[2] for o in obs) * (LOW_SUPPORT_W if len(lists) < 2 else 1.0)
            r.setdefault("support", {})[atom] = dict(n=len(lists), lists=lists)
            r.setdefault("filled", {})[atom] = "side-chain spectra"
            out.append(dict(residue=r["residue"], aa=r["aa"], atom=atom, value=round(v, 3), n=len(lists), lists=lists))
    return out


def protons(rows: List[dict], side_rows: List[dict]) -> int:
    """``rows[i]["HA"]`` (a glycine: ``HA2`` / ``HA3``) from the side-chain rows of the CA, with ``support`` and ``pa`` (x LOW_SUPPORT_W with one spectrum); returns how many"""
    at = {r["residue"]: r for r in rows}
    n = 0
    for x in side_rows or []:
        if x.get("carbon") != "CA" or x.get("H") is None or x.get("dup") or x.get("status") in (None, "prior"):
            continue
        r = at.get(x["residue"])
        if r is None:
            continue
        lists = sorted({H_NAMES[e] for e in (x.get("evidence") or []) if e in H_NAMES})
        if not lists:
            continue
        key = "HA" if r.get("aa") != "G" else ("HA3" if x.get("tag") == "y" else "HA2")
        if r.get(key) is not None:
            continue
        r[key] = float(x["H"])
        r.setdefault("pa", {})[key] = float(x.get("pa") if x.get("pa") is not None else x.get("p") or 0.0) * (LOW_SUPPORT_W if len(lists) < 2 else 1.0)
        r.setdefault("support", {})[key] = dict(n=len(lists), lists=lists)
        n += 1
    return n
