"""Every sequential link of the assignment checked by the (H)N(CA)NNH and by the carbons (author
).

The HNN strips enter the assignment itself as link evidence (hnn.link_llr in the CRF); here each link i -> i+1 of the result is looked at afterwards:
* HNN: the strip of residue i has a peak at the 15N of residue i+1, or the strip of i+1 one at the 15N of i (either list; d27 12.5 ms shows i-1 / i+1 only, 8 ms also the
  anti-phase diagonal) -> "confirmed"; both strips have partner peaks but none at the other's 15N -> "contradicted"; no partner peaks -> "no data".
* Carbons: the experiments of the next strip that see residue i as i-1 at its assigned CA / CB / CO (the ``(i-1)`` support of the pooled shifts).
A link that neither confirms, or that the HNN contradicts while the carbons are thin (< ``CARBON_OK`` experiments), is listed for checking by hand."""
from typing import Dict, List, Optional

import numpy as np

from . import hnn

TOL_N = 0.15                    # ppm
CARBON_OK = 2                   # i-1 experiments at the residue's carbons that make a link sure without the HNN


def check(rows: List[dict], roots: np.ndarray, hnn_lists, unfold: bool = False) -> Dict:
    """``rows`` in sequence order (their ``root``); returns dict(links=[...], summary={...}, flagged=[...])"""
    strips = []
    for pl in hnn_lists or []:
        if unfold:
            try:
                fold, _ = hnn.estimate_fold([pl], roots)
                pl = hnn.unfold(pl, roots, fold)
            except Exception:
                pass
        strips.append(hnn.strips(pl, roots, tolN=TOL_N))
    links = []
    for a, b in zip(rows, rows[1:]):
        if b["residue"] != a["residue"] + 1 or a.get("root") is None or b.get("root") is None:
            continue
        s, t = int(a["root"]), int(b["root"])
        Ns, Nt = float(roots[s, 0]), float(roots[t, 0])
        seen, partners = False, False
        for st in strips:
            ps, pt = st[s]["par"], st[t]["par"]
            partners = partners or bool(ps) or bool(pt)
            if any(abs(x - Nt) <= TOL_N for x in ps) or any(abs(x - Ns) <= TOL_N for x in pt):
                seen = True
        both = bool(strips) and all(st[s]["par"] for st in strips[:1]) and all(st[t]["par"] for st in strips[:1])
        status = "no HNN" if not strips else "confirmed" if seen else "contradicted" if both else "no data"
        sup = a.get("support") or {}
        carbon = sorted({x for k in ("CA", "CB", "CO") for x in (sup.get(k) or {}).get("lists", []) if "(i-1)" in x})
        flag = (status != "confirmed" and len(carbon) == 0) or (status == "contradicted" and len(carbon) < CARBON_OK)
        links.append(dict(i=a["residue"], j=b["residue"], aa=a["aa"] + b["aa"], hnn=status, carbon=carbon, n_carbon=len(carbon), flag=bool(flag)))
    summ = {k: sum(1 for x in links if x["hnn"] == k) for k in ("confirmed", "contradicted", "no data", "no HNN")}
    summ.update(links=len(links), carbon_ok=sum(1 for x in links if x["n_carbon"] >= CARBON_OK), flagged=sum(1 for x in links if x["flag"]))
    return dict(links=links, summary=summ, flagged=[x for x in links if x["flag"]])


def text(rep: Optional[Dict]) -> Optional[str]:
    """one line for the warnings, or None when nothing is flagged"""
    if not rep or not rep["flagged"]:
        return None
    s = rep["summary"]
    return ("sequential links: %d of %d confirmed by the HNCANNH, %d with >= %d carbon experiments; %d to check by hand (%s)" % (
        s["confirmed"], s["links"], s["carbon_ok"], CARBON_OK, s["flagged"], ", ".join("%s%d-%d (HNN %s, carbons %d)" % (x["aa"][0], x["i"], x["j"], x["hnn"], x["n_carbon"])
                                                                                     for x in rep["flagged"][:12])))
