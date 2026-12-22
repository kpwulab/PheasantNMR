"""The confidence of a whole residue and the numbers of a run that has side chains.

* **Backbone only:** the score of a residue is the probability of its backbone assignment: the probability of its root; a proline has no root, its CA, CB and CO come from the strip of the next
  residue, so its score is the mean probability of those shifts (0 if none was found).
* **With the side-chain step:** the score is the mean over all atoms of the residue: its backbone atoms (each with the probability of the backbone assignment) and its aliphatic CH atoms
  (each with the probability of the side-chain assignment, 0 if the atom has none).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from .backbone import classify
from . import sidechain13c as S13

PROLINE_BACKBONE = ("CA", "CB", "CO")


def backbone_score(row: dict) -> Optional[float]:
    if row["aa"] != "P":
        return row["p"] if row["p"] is not None else 0.0
    ps = [row["pa"][k] for k in PROLINE_BACKBONE if k in row["pa"]]
    return sum(ps) / len(ps) if ps else 0.0


def n_backbone_atoms(row: dict) -> int:
    """N, H, CA, CB, CO that can exist for the residue (no N, H in a Pro, no CB in a Gly)."""
    return (0 if row["aa"] == "P" else 2) + 1 + (0 if row["aa"] == "G" else 1) + 1


def apply(rows: List[dict], seq: str, side: Optional[dict] = None, first: int = 1) -> List[dict]:
    """Add to every row ``score`` (0 to 1), ``score_cls`` and ``basis`` ("backbone" or "whole residue"), and with ``side`` (the ``sidechain`` result of the service) ``sc`` = the probability of every side-chain
    row of the overview plot (``S13.SIDE_ROWS``) and ``sc_score`` = the mean over its CH atoms."""
    if side:
        cells = S13.cells(seq, side["rows"], first)
        counts = S13.atom_counts(seq)
        by: Dict[int, list] = {}
        for r in side["rows"]:
            by.setdefault(r["residue"], []).append(0.0 if r["p"] is None else r["p"])
    for j, r in enumerate(rows):
        bb = backbone_score(r)
        r["bb_score"] = bb
        if side:
            nb, ns = n_backbone_atoms(r), counts[j]
            got = by.get(r["residue"], [])
            ssum = sum(got)                                                      # atoms of the residue that were not in the run count 0
            r["sc"] = cells[j]
            r["sc_score"] = ssum / ns if ns else None
            r["score"] = (bb * nb + ssum) / (nb + ns)
            r["basis"] = "whole residue"
        else:
            r["score"], r["basis"] = bb, "backbone"
        r["score_cls"] = classify(r["score"])
    return rows


def numbers(rows: List[dict], overall: dict, side: Optional[dict]) -> dict:
    """The numbers of the page: the major ones (backbone completeness, side-chain completeness, success rate; NOESY is not done) and the smaller ones below them.
    Backbone completeness = the residues that can have an HN with an assignment (probability >= 10 %); side-chain completeness = the aliphatic CH atoms with an assignment (probability >= 10 %,
    of all of the residues: an atom of a residue that was not in the run counts as not assigned); success rate = the share of all residues (a proline included) whose score is at least 80 %."""
    n = max(len(rows), 1)
    ok = sum(1 for r in rows if r["score"] >= 0.8)
    out = dict(basis=rows[0]["basis"] if rows else "backbone", backbone_completeness_pct=overall["completeness_pct"], success_pct=100.0 * ok / n, success=ok, residues=len(rows),
               certain=sum(1 for r in rows if r["score"] >= 0.98), mean_score=sum(r["score"] for r in rows) / n, noesy_completeness_pct=None,
               side_completeness_pct=None)
    if side:
        total = sum(S13.atom_counts("".join(r["aa"] for r in rows)))
        R = [r for r in side["rows"] if r.get("p") is not None]
        if any("pf" in r for r in R):                    # v2 (docs/SIDECHAIN_V2.md): assigned = the shift is real (Pf >= 0.5) and it is this atom's at least in part (Pa >= 0.1 or an ambiguity set)
            found = sum(1 for r in R if r.get("pf") is not None and r["pf"] >= 0.5 and (r["pa"] >= 0.1 or r.get("status") == "ambiguous"))
        else:
            found = sum(1 for r in R if r["p"] >= 0.10)
        conf, prob = sum(1 for r in R if r["p"] >= 0.8), sum(1 for r in R if r["p"] >= 0.5)
        out.update(side_completeness_pct=100.0 * found / max(total, 1), side_atoms=total, side_found=found, side_certain=sum(1 for r in R if r["p"] >= 0.9),
                   side_confident=conf, side_probable=prob, side_assigned=found)
    return out
