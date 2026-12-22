"""Is the 15N axis of a saved 3D peak list mirrored against the project's 15N-HSQC? (a warning only: nothing is changed.)

The cube check of the page (hsqccheck.py) works when a cube is processed; a list saved before it existed, or from a cube whose REV was chosen by hand, goes into SpinWeave
as it is, and a mirrored 15N axis is not an offset (ICV68 15N-TOCSY job 29: 277 of 379 peaks matched the HSQC when N' = 232.14 - N, 18 as it was).
Here the amide (1H, 15N) of every 3D peak is compared with the HSQC peaks as it is and with the 15N axis mirrored about a centre (searched, 220-250 ppm); a warning
only when the mirrored match is clearly better (>= 1.5x and >= 30 more peaks)."""
import json
import os

import numpy as np

TOL_H, TOL_N = 0.03, 0.4


def _peaks(path):
    d = json.load(open(path))
    dims = [x.get("axis") for x in d.get("dims", [])]
    A = np.array([[x["ppm"] for x in p["pos"]] for p in d.get("peaks", [])], float)
    return dims, A


def check(project: str, job: str, hsqc_job: str):
    """None when not applicable; else dict(level ok | mirrored | unknown, as_is, mirrored, centre, text)."""
    try:
        dims, A = _peaks(os.path.join(project, job, "PheasantNMR", "peaks.json"))
        hd, H = _peaks(os.path.join(project, hsqc_job, "PheasantNMR", "peaks.json"))
    except Exception:
        return None
    if len(dims) != 3 or "15N" not in dims or len(H) < 8 or len(A) < 20 or A.ndim != 2:
        return None
    ni = dims.index("15N")
    hs = H[:, [0, 1]] if hd[0] == "1H" else H[:, [1, 0]]
    hcols = [i for i, x in enumerate(dims) if x == "1H"]

    def count(hc, c):
        n = 0
        for p in A:
            x = p[ni] if c is None else c - p[ni]
            if np.min(((hs[:, 0] - p[hc]) / TOL_H) ** 2 + ((hs[:, 1] - x) / TOL_N) ** 2) < 1.0:
                n += 1
        return n

    best = None
    for hc in hcols:
        n0 = count(hc, None)
        cs = np.arange(220.0, 250.0, 0.1)
        nm = [count(hc, c) for c in cs]
        k = int(np.argmax(nm))
        if best is None or max(n0, nm[k]) > max(best[0], best[1]):
            best = (n0, nm[k], float(cs[k]), hc)
    n0, n1, c, hc = best
    if n1 >= 1.5 * n0 and n1 - n0 >= 30:
        level = "mirrored"
        text = ("job %s: the 15N axis looks MIRRORED against the 15N-HSQC (job %s): %d of %d peaks match when 15N' = %.1f - 15N, %d as it is; the list is used as it is (re-process the cube: "
                "REV auto reverses it, or reverse the axis by hand)" % (job, hsqc_job, n1, len(A), c, n0))
    else:
        level, text = "ok", ""
    return dict(level=level, as_is=int(n0), mirrored=int(n1), centre=round(c, 1), peaks=int(len(A)), text=text)
