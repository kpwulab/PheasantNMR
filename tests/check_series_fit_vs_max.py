"""A relaxation series: the heights of the Relaxation page (the highest point near the peak in every spectrum, found by tracking from spectrum to spectrum) against the
heights of the series fit (pheasant_nmr.fitting.fit_series: the reference spectrum fitted, the other spectra only get their heights at the fitted positions and widths, with errors),
and the rates that the exponential fit gives from each.

    python tests/check_series_fit_vs_max.py FOLDER_WITH_THE_PLANES JOB_WITH_peaks.json [TAU]

With TAU (the time constant of a decay, in the unit of the delays) it also simulates a series whose signal is gone at the long delays (``gone_signal``).

e.g. the T1 series of a job: its ``PheasantNMR/<job>-pNN-PheasantNMR.ucsf`` planes (``index.json`` has the delays) and its ``peaks.json``. Needs no server.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr import analysis, fitting, picking          # noqa: E402
from pheasant_nmr.ucsf import read_ucsf                      # noqa: E402


def track_at(sp, x0, y0, rx, ry, noise):
    ax0, ax1 = sp.axes
    d = sp.data
    R, C = d.shape
    ic, jc = (ax0.hi_ppm - y0) / ax0.dppm, (ax1.hi_ppm - x0) / ax1.dppm
    ir, jr = max(1, int(np.ceil(ry / ax0.dppm))), max(1, int(np.ceil(rx / ax1.dppm)))
    i0, i1, j0, j1 = max(1, round(ic) - ir), min(R - 2, round(ic) + ir), max(1, round(jc) - jr), min(C - 2, round(jc) + jr)
    if i1 < i0 or j1 < j0:
        return dict(x=x0, y=y0, h=0.0, ok=False)
    sub = d[i0:i1 + 1, j0:j1 + 1]
    bi, bj = np.unravel_index(int(np.argmax(sub)), sub.shape)
    bi, bj = bi + i0, bj + j0
    par = lambda a, b, c: 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) else 0.0
    return dict(x=ax1.hi_ppm - (bj + par(d[bi, bj - 1], d[bi, bj], d[bi, bj + 1])) * ax1.dppm, y=ax0.hi_ppm - (bi + par(d[bi - 1, bj], d[bi, bj], d[bi + 1, bj])) * ax0.dppm,
                h=float(d[bi, bj]), ok=bool(d[bi, bj] > 4 * noise))


def main(folder, job_folder, rad=0.5):
    idx = json.load(open(os.path.join(folder, "index.json")))
    planes = [s for s in idx["spectra"] if s.get("x") is not None]
    paths = [os.path.join(folder, s["file"]) for s in planes]
    t = np.array([s["x"] for s in planes], float)
    specs = [read_ucsf(p) for p in paths]
    noise = [float(np.median(np.abs(s.data)) / 0.6745) for s in specs]                 # the noise of the Relaxation page
    tab = json.load(open(os.path.join(job_folder, "peaks.json")))
    names = [d["axis"] for d in tab["dims"]]
    ih = names.index("1H")
    labs = [a.label for a in specs[0].axes]
    pts = []
    for pk in tab["peaks"]:
        x, y = pk["pos"][ih]["ppm"], pk["pos"][1 - ih]["ppm"]
        ax0, ax1 = specs[0].axes
        pts.append(((ax0.hi_ppm - y) / ax0.dppm, (ax1.hi_ppm - x) / ax1.dppm))
    # the old way
    old = []
    for pk in tab["peaks"]:
        x0, y0 = pk["pos"][ih]["ppm"], pk["pos"][1 - ih]["ppm"]
        pos = [track_at(specs[0], x0, y0, 0.04, 0.4, noise[0])]
        for k in range(1, len(specs)):
            p, q = pos[k - 1], (pos[k - 2] if k >= 2 else None)
            rx, ry = 0.05 * rad, 0.5 * rad
            tt = track_at(specs[k], p["x"] + 0.6 * (p["x"] - q["x"]), p["y"] + 0.6 * (p["y"] - q["y"]), rx, ry, noise[k]) if q else track_at(specs[k], p["x"], p["y"], rx, ry, noise[k])
            if not tt["ok"] and q:
                tt = track_at(specs[k], p["x"], p["y"], rx, ry, noise[k])
            pos.append(tt if tt["ok"] else dict(tt, x=p["x"], y=p["y"]))
        old.append([q["h"] for q in pos])
    old = np.array(old)
    # the series fit
    quiet = [picking.noise_estimate(s.data)["sigma"] for s in specs]
    ref = int(np.argmax([sum(abs(s.data[min(max(int(round(y)), 0), s.data.shape[0] - 1), min(max(int(round(x)), 0), s.data.shape[1] - 1)]) for y, x in pts) for s in specs]))
    res = fitting.fit_series([s.data for s in specs], pts, quiet, ref=ref)
    new = np.array([[res[k][i]["height"] for k in range(len(specs))] for i in range(len(pts))])
    err = np.array([[res[k][i]["height_err"] for k in range(len(specs))] for i in range(len(pts))])
    def rate(y, sg):
        try:
            r = analysis.fit_relax(list(t), list(y), sg, "exp")
            return r["rate"] * 1000.0, (r["rate_err"] or np.nan) * 1000.0
        except Exception:
            return np.nan, np.nan
    R = np.array([rate(old[i], noise) + rate(new[i], err[i]) for i in range(len(pts))])
    ok = np.isfinite(R).all(axis=1)
    d = R[ok, 2] - R[ok, 0]
    print(f"{len(pts)} peaks, {len(specs)} spectra (delays {t.min():g} - {t.max():g}), the reference spectrum is the one at {t[ref]:g}")
    print("rate (per unit of 1/delay x 1000): old median %.3f, series fit median %.3f; difference median %.4f, 5-95 %% %.4f .. %.4f" % (np.median(R[ok, 0]), np.median(R[ok, 2]), np.median(d), *np.percentile(d, [5, 95])))
    print("reported error (median): old %.4f, series fit %.4f" % (np.median(R[ok, 1]), np.median(R[ok, 3])))
    z = np.abs(d) / np.hypot(R[ok, 1], R[ok, 3])
    print("the two rates differ by more than twice their combined error for %d of %d peaks" % ((z > 2).sum(), ok.sum()))
    k = int(np.argmax(t))
    print("at the longest delay: height / height of the first (old | series fit +- error), the 6 weakest:")
    for i in np.argsort(new[:, k] / new[:, ref])[:6]:
        print("   peak %s: %.4f | %.4f +- %.4f" % (tab["peaks"][i]["id"], old[i, k] / old[i, ref], new[i, k] / new[i, ref], err[i, k] / new[i, ref]))


def gone_signal(folder, job_folder, tau=250.0, rad=0.5):
    """The same planes with the real peaks made to decay with the time constant ``tau`` (so that the signal is gone at the long delays) and the REAL noise of every plane put back: what
    the two ways give when there is no signal left. Result of on the T1 series of job 21 of dataset-A5 (84 peaks, 12 delays up to 1200 ms, tau 250 ms):
    at 1200 ms the signal is 0.8 % of the first spectrum; the highest point near the peak is 1.9 % (the level of the noise), the series fit 0.86 % (true 0.82 %); the rate is 4.0 per
    second: the highest points give 3.82 (-4.5 %, scatter 0.255), the series fit 4.00 (0.0 %, scatter 0.183)."""
    idx = json.load(open(os.path.join(folder, "index.json")))
    planes = [s for s in idx["spectra"] if s.get("x") is not None]
    specs = [read_ucsf(os.path.join(folder, s["file"])) for s in planes]
    t = np.array([s["x"] for s in planes], float)
    tab = json.load(open(os.path.join(job_folder, "peaks.json")))
    ih = [d["axis"] for d in tab["dims"]].index("1H")
    ax0, ax1 = specs[0].axes
    pts = [((ax0.hi_ppm - p["pos"][1 - ih]["ppm"]) / ax0.dppm, (ax1.hi_ppm - p["pos"][ih]["ppm"]) / ax1.dppm) for p in tab["peaks"]]
    quiet = [picking.noise_estimate(s.data)["sigma"] for s in specs]
    ref = int(np.argmin(t))
    res0 = fitting.fit(specs[ref].data, pts, noise=quiet[ref])
    signal = specs[ref].data - fitting.residual(specs[ref].data, res0)                            # the fitted peaks of the strongest plane
    noise_k = [fitting.residual(s.data, fitting.amplitudes(s.data, res0, quiet[k])) for k, s in enumerate(specs)]   # each plane without its peaks: its own noise and artefacts
    class Sp:                                                                                      # what track_at needs
        pass
    fake = []
    for k, s in enumerate(specs):
        o = Sp()
        o.axes, o.data = s.axes, signal * np.exp(-t[k] / tau) + noise_k[k]
        fake.append(o)
    nz = [float(np.median(np.abs(f.data)) / 0.6745) for f in fake]
    old = []
    for pk in tab["peaks"]:
        x0, y0 = pk["pos"][ih]["ppm"], pk["pos"][1 - ih]["ppm"]
        pos = [track_at(fake[0], x0, y0, 0.04, 0.4, nz[0])]
        for k in range(1, len(fake)):
            p, q = pos[k - 1], (pos[k - 2] if k >= 2 else None)
            rx, ry = 0.05 * rad, 0.5 * rad
            tt = track_at(fake[k], p["x"] + 0.6 * (p["x"] - q["x"]), p["y"] + 0.6 * (p["y"] - q["y"]), rx, ry, nz[k]) if q else track_at(fake[k], p["x"], p["y"], rx, ry, nz[k])
            if not tt["ok"] and q:
                tt = track_at(fake[k], p["x"], p["y"], rx, ry, nz[k])
            pos.append(tt if tt["ok"] else dict(tt, x=p["x"], y=p["y"]))
        old.append([q["h"] for q in pos])
    old = np.array(old)
    res = fitting.fit_series([f.data for f in fake], pts, [picking.noise_estimate(f.data)["sigma"] for f in fake], ref=ref)
    new = np.array([[res[k][i]["height"] for k in range(len(fake))] for i in range(len(pts))])
    err = np.array([[res[k][i]["height_err"] for k in range(len(fake))] for i in range(len(pts))])
    fit = lambda y, sg: analysis.fit_relax(list(t), list(y), sg, "exp")["rate"] * 1000.0
    ro = np.array([fit(old[i], nz) for i in range(len(pts))])
    rn = np.array([fit(new[i], err[i]) for i in range(len(pts))])
    k = int(np.argmax(t))
    true = 1000.0 / tau
    print(f"tau {tau:g}: at {t[k]:g} the signal is {100 * np.exp(-t[k] / tau):.1f} % of the first; height / first: highest point {np.median(old[:, k] / old[:, ref]):.4f}, "
          f"series fit {np.median(new[:, k] / new[:, ref]):.4f}")
    print("rate (true %.3f): highest points %.3f (%+.1f %%, scatter %.3f), series fit %.3f (%+.1f %%, scatter %.3f)" %
          (true, np.median(ro), 100 * (np.median(ro) / true - 1), np.std(ro), np.median(rn), 100 * (np.median(rn) / true - 1), np.std(rn)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
    if len(sys.argv) > 3:
        gone_signal(sys.argv[1], sys.argv[2], float(sys.argv[3]))
