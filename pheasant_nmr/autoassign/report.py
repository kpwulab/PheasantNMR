"""By-residue tables and plots (made every time an assignment is run)."""
from __future__ import annotations

import csv
import numpy as np

COLORS = {"certain (>=98%)": "#1b7837", "80-98%": "#7fbf7b", "50-80%": "#f7e08a", "<50%": "#f4a259",
          "failed (<10%)": "#d73027", "not assigned": "#bdbdbd"}


def residue_rows(seq, info, probs, roots, lab=None, classify=None):
    """One row per residue.  info: root -> {'pos', ...}; probs: root -> calibrated probability;
    lab: root -> set(ARTINA residue numbers) (optional reference)."""
    by_pos = {d["pos"]: s for s, d in info.items()}
    rows = []
    ref_root = {}
    if lab:
        for k, rs in lab.items():
            for r in rs:
                ref_root.setdefault(r, []).append(k)
    for j, aa in enumerate(seq):
        r = j + 1
        row = {"residue": r, "aa": aa, "N": "", "H": "", "class": "not assigned", "p": "", "reference": "", "agrees": ""}
        if aa == "P":
            row["class"] = "proline (no HN)"
        s = by_pos.get(j)
        if s is not None:
            p = float(probs[s])
            row.update(N=f"{roots[s,0]:.2f}", H=f"{roots[s,1]:.3f}", p=f"{p:.2f}", **{"class": classify(p)})
        if lab is not None and aa != "P":
            ref = ref_root.get(r, [])
            row["reference"] = "ARTINA root" if ref else "ARTINA: none"
            if s is not None:
                row["agrees"] = "yes" if (s in lab and r in lab[s]) else ("no: junk root" if s not in lab else "no: other residue")
            else:
                row["agrees"] = "missed" if ref else ""
        rows.append(row)
    return rows


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def strip_plot(rows, path, title):
    import matplotlib                                   # only for the picture: matplotlib is not needed to assign
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    n = len(rows)
    fig, ax = plt.subplots(figsize=(max(10, n * 0.22), 3.2))
    for i, r in enumerate(rows):
        c = COLORS.get(r["class"], "#ffffff" if r["class"] == "proline (no HN)" else "#bdbdbd")
        ax.add_patch(Rectangle((i, 1), 0.9, 1, color=c, ec="k", lw=0.4))
        ag = r["agrees"]
        if ag:
            col = {"yes": "#1b7837", "missed": "#7f7f7f"}.get(ag, "#d73027")
            sym = {"yes": "✓", "missed": "–"}.get(ag, "✗")
            ax.text(i + 0.45, 0.45, sym, ha="center", va="center", color=col, fontsize=9, fontweight="bold")
        ax.text(i + 0.45, 2.25, r["aa"], ha="center", va="bottom", fontsize=7)
        if r["residue"] % 5 == 0 or r["residue"] == 1:
            ax.text(i + 0.45, 2.75, str(r["residue"]), ha="center", va="bottom", fontsize=7)
    ax.set_xlim(0, n); ax.set_ylim(0, 3.1); ax.axis("off")
    ax.set_title(title, fontsize=10, loc="left")
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    ax.legend(handles, list(COLORS.keys()), ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False)
    ax.text(-0.5, 0.45, "vs ARTINA", ha="right", va="center", fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def checkpoint_rows(seq, info, last, support_min=4.0):
    """Per residue: which of the expected peaks are found in the spin system assigned to it
    (own residue: CAi CBi COi ; previous residue: CAp CBp COp), and how many of the three
    link channels (CA, CB, CO) match the spin system assigned to the next residue.
    '+' found, '.' not found, '-' not expected (Gly CB, residue 1 has no i-1)."""
    from . import evidence as ev
    sy, curv, cnt, mu, sig = last["sy"], last["curv"], last["cnt"], last["mu"], last["sig"]
    by_pos = {d["pos"]: s for s, d in info.items()}
    out = {}
    types = (("CAi", "CA", 0, 0), ("CBi", "CB", 1, 0), ("COi", "CO", 2, 0), ("CAp", "CAp", 0, -1), ("CBp", "CBp", 1, -1), ("COp", "COp", 2, -1))
    for j, aa in enumerate(seq):
        s = by_pos.get(j)
        row = {k[0]: "" for k in types}
        row["link_next"] = ""
        if s is not None:
            for name, typ, ci, dj in types:
                jj = j + dj
                if jj < 0 or np.isnan(mu[jj, ci]):
                    row[name] = "-"
                    continue
                sup = ev.support_at(curv[typ][s], ev.CHAN[typ], mu[jj, ci], sig[jj, ci])
                row[name] = "+" if sup >= support_min else "."
            t = by_pos.get(j + 1)
            if t is not None and seq[j + 1] != "P":
                row["link_next"] = str(int(cnt[s, t]))
        out[j + 1] = row
    return out


def diff_runs(rows_a, rows_b, label_a="before", label_b="after"):
    """Per-residue corrections between two runs: what changed, and whether the change is toward ARTINA."""
    lines = []
    fixed = broke = other = 0
    for a, b in zip(rows_a, rows_b):
        if a["aa"] == "P":
            continue
        ra, rb = a["agrees"], b["agrees"]
        changed = (a["N"], a["H"]) != (b["N"], b["H"]) or a["class"] != b["class"]
        if not changed:
            continue
        if ra != "yes" and rb == "yes":
            tag, fixed = "CORRECTED", fixed + 1
        elif ra == "yes" and rb != "yes":
            tag, broke = "BROKEN   ", broke + 1
        else:
            tag, other = "changed  ", other + 1
        lines.append(f"  {a['aa']}{int(a['residue']):<3d} {tag} {label_a}: root({a['N']},{a['H']}) {a['class']:<14s}{ra:>18s}   ->   {label_b}: root({b['N']},{b['H']}) {b['class']:<14s}{rb}")
    return lines, fixed, broke, other
