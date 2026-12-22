"""NOEmatch-4 on one case: ``prep`` (the features: numpy / gemmi, OpenMM only to add hydrogens to a template without them) and ``predict`` (the model: torch).
The two steps run as separate processes because the Python with OpenMM and the Python with torch may be different (``service.py`` chooses them).

    python -m pheasant_nmr.noematch.case prep CASE.json
    python -m pheasant_nmr.noematch.case predict CASE.json MODEL.pt [MODEL.pt ...]

CASE.json: dict(name, out, seq, first, hsqc15, hsqc13, noesy15 [dirs], noesy13 [dirs], template) (experiment folders with a Pheasant peak table; template = PDB path).
Output in ``out``: case.npz, node_names.json, prep.json; assignment.csv (root -> template proton, probability, models agree), shifts_noematch.nef (amide H/N, NH2, every
assigned CH proton with its carbon), assignment_summary.json. The decoding: mean probability of the models, one-to-one (Hungarian) with a dust-bin per root."""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np


def predict(C: dict, models: list) -> dict:
    from scipy.optimize import linear_sum_assignment
    from . import net as NET
    from .features import AA3, KINDS
    src = C["out"]
    out = C.get("pred_out") or src                             # the features of ``out``, the prediction (e.g. with anchors) into ``pred_out``
    os.makedirs(out, exist_ok=True)
    anchors = json.load(open(C["anchors"])) if C.get("anchors") else None
    Ps, mask, D = NET.probabilities(os.path.join(src, "case.npz"), models, anchors)
    P = Ps.mean(0)
    n, m1 = P.shape
    m = m1 - 1
    agree = np.array([len({int(np.argmax(q[a])) for q in Ps}) == 1 for a in range(n)])
    cost = np.full((n, m + n), 50.0)
    cost[:, :m] = -np.log(P[:, :m] + 1e-9)
    cost[:, :m][~mask] = 50.0
    cost[np.arange(n), m + np.arange(n)] = -np.log(P[:, m] + 1e-9)
    ri, ci = linear_sum_assignment(cost)
    asg = np.full(n, -1)
    asg[ri] = np.where(ci < m, ci, -1)
    nk = D["node_key"]
    par = D["node_par"]
    nn_ = json.load(open(os.path.join(src, "node_names.json")))
    roots = D["roots"]
    first = int(C.get("first", 1))
    rows, shifts = [], {}
    for a in range(n):
        j = asg[a]
        p = float(P[a, j]) if j >= 0 else 0.0
        rows.append(dict(root=a, kind=KINDS[int(roots[a, 0])], X=round(float(roots[a, 1]), 3), H=round(float(roots[a, 2]), 4), node=nk[j] if j >= 0 else "", p=round(p, 3), models_agree=bool(agree[a])))
        if j < 0:
            continue
        s, nm = nk[j].split(":")
        s = int(s)
        for hn in nn_["names"][nk[j]]:
            shifts.setdefault((s, hn), []).append(float(roots[a, 2]))
        shifts.setdefault((s, str(par[j])), []).append(float(roots[a, 1]))
    with open(os.path.join(out, "assignment.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    seq = str(D["seq"])
    name = str(C.get("name") or "noematch").replace(" ", "_")
    lines = ["data_%s" % name, "save_nef_chemical_shift_list_noematch", "   _nef_chemical_shift_list.sf_category nef_chemical_shift_list",
             "   _nef_chemical_shift_list.sf_framecode nef_chemical_shift_list_noematch", "   loop_", "      _nef_chemical_shift.chain_code", "      _nef_chemical_shift.sequence_code",
             "      _nef_chemical_shift.residue_name", "      _nef_chemical_shift.atom_name", "      _nef_chemical_shift.value", "      _nef_chemical_shift.value_uncertainty"]
    for (s, at), v in sorted(shifts.items()):                  # s: index in the sequence (1-based) -> the residue number of the project
        lines.append("      A %d %s %s %.4f 0.0" % (s + first - 1, AA3[seq[s - 1]], at, float(np.mean(v))))
    lines += ["   stop_", "save_", ""]
    open(os.path.join(out, "shifts_noematch.nef"), "w").write("\n".join(lines))
    kinds = roots[:, 0].astype(int)
    pa = P[np.arange(n), np.maximum(asg, 0)]
    summ = {nm: dict(roots=int((kinds == k_).sum()), assigned=int(((asg >= 0) & (kinds == k_)).sum()), p_ge_0_9=int(((asg >= 0) & (kinds == k_) & (pa >= 0.9)).sum()),
                     models_agree=int((agree & (kinds == k_)).sum())) for k_, nm in enumerate(KINDS)}
    summ["shift_entries"] = len(shifts)
    summ["models"] = [os.path.basename(x) for x in models]
    summ["device"] = NET.device()
    summ["anchors"] = len(anchors or [])
    json.dump(summ, open(os.path.join(out, "assignment_summary.json"), "w"), indent=1)
    return summ


def main(argv=None):
    a = argv or sys.argv[1:]
    C = json.load(open(a[1]))
    if a[0] == "prep":
        from .features import prep
        print(json.dumps(prep(C)))
    elif a[0] == "predict":
        print(json.dumps(predict(C, a[2:])))
    else:
        raise SystemExit("usage: python -m pheasant_nmr.noematch.case prep|predict CASE.json [MODEL.pt ...]")


if __name__ == "__main__":
    main()
