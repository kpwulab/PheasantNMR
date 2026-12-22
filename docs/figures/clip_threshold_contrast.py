"""CLIP explained (2026-11-26, author
). ICV68 15N-HSQC (autoProcess): every CLIP candidate (local maximum >= 3 x noise) with its S/N and contrast; four examples, each with
its region, the 1H line and the 15N line through it, and the median |value| of each line (contrast = height / the larger median)."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/path/to/software")
from pheasant_nmr.ucsf import read_ucsf
from pheasant_nmr import picking
S = read_ucsf("/path/to/lab-data")
iN = [a.label for a in S.axes].index("15N"); D = np.asarray(S.data, float); D = D if iN == 0 else D.T; aN, aH = S.axes[iN], S.axes[1 - iN]
yN = aN.hi_ppm - np.arange(aN.n) * aN.dppm; xH = aH.hi_ppm - np.arange(aH.n) * aH.dppm
res = picking.pick(D, [aN, aH], mult=3.0, contrast=0.0, sign=0, drop=0.8, max_peaks=6000); pk = res["peaks"]; sig = res["noise"]["sigma"]
P = np.array([q["pos"] for q in pk]); snr = np.array([q["snr"] for q in pk]); con = np.array([q["contrast"] for q in pk]); h = np.array([q["height"] for q in pk])
T, C = 6.0, 10.0
nh2 = (P[:, 0] > 108) & (P[:, 0] < 116.5) & (P[:, 1] > 6.5) & (P[:, 1] < 7.8)
iso = np.array([not np.any((np.abs(P[:, 0] - p[0]) < 0.6) & (np.abs(P[:, 1] - p[1]) < 0.06) & (snr >= 6) & (np.arange(len(P)) != i)) for i, p in enumerate(P)])
def pick(mask, key, isolated=False):
    idx = np.flatnonzero(mask & (P[:, 1] < 10.3) & (P[:, 1] > 6.3) & (P[:, 0] > 104) & (P[:, 0] < 132) & ~nh2 & (iso if isolated else True))
    return idx[np.argsort(key(idx))][0] if len(idx) else None
ex = [("A  passes both: a peak", pick((snr >= 30) & (con >= 50) & (h > 0), lambda i: np.abs(np.log(snr[i] / 100)), isolated=True)),
      ("B  tall but low contrast: on a ridge /\n    the foot of a strong peak (rejected)", pick((snr >= 20) & (con < 8) & (h > 0), lambda i: con[i])),
      ("C  weak real peak: high contrast, low signal\n    (kept at 6 x noise, lost at a higher threshold)", pick((snr >= 6) & (snr < 25) & (con >= 10) & (h > 0), lambda i: snr[i] - 0.05 * con[i])),
      ("D  fails both: noise", pick((snr < 4.5) & (con < 4) & (h > 0), lambda i: np.abs(snr[i] - 3.8)))]
fig = plt.figure(figsize=(16, 15))
ax0 = fig.add_axes([0.06, 0.70, 0.40, 0.27])
ax0.scatter(snr, con, s=4, c="0.6"); ok = (snr >= T) & (con >= C); ax0.scatter(snr[ok], con[ok], s=5, c="tab:green")
ax0.axvline(T, color="tab:red", lw=1.2); ax0.axhline(C, color="tab:blue", lw=1.2)
ax0.set_xscale("log"); ax0.set_yscale("log"); ax0.set_xlabel("signal-to-noise (height / noise)"); ax0.set_ylabel("contrast (height / median of its lines)")
ax0.text(T * 1.05, ax0.get_ylim()[0] * 1.3 if False else 1.2, "threshold 6 x noise", color="tab:red", fontsize=9); ax0.text(3.1, C * 1.15, "contrast 10", color="tab:blue", fontsize=9)
for lab, i in ex:
    if i is not None:
        ax0.plot(snr[i], con[i], "o", ms=12, mfc="none", mec="k", mew=1.6); ax0.text(snr[i] * 1.15, con[i] * 1.15, lab[0], fontsize=13, weight="bold")
ax0.set_title("ICV68 15N-HSQC: every local maximum >= 3 x noise (%d); green = kept by CLIP (6 x noise, contrast 10)" % len(snr), fontsize=10)
ax1 = fig.add_axes([0.53, 0.70, 0.43, 0.27]); ax1.axis("off")
ax1.text(0, 1, "How CLIP judges a local maximum\n\n"
         "threshold:  height  >=  6 x noise\n    (noise from the quietest blocks of the spectrum)\n\n"
         "contrast:   height  /  median |value| of its own 1H line\n             and of its own 15N line   >=  10\n    (the larger of the two medians is used)\n\n"
         "A real peak is a local bump: its lines are mostly baseline,\nso the medians are small and the contrast is large.\n"
         "A t1-noise ridge or the foot / wiggle of a strong peak raises\nthe WHOLE line: the median goes up with the point, the\ncontrast stays small - even when the point is tall (B).\n"
         "Noise fails both (D).\n\n"
         "Below 6 x noise a maximum cannot reach contrast 10 on a normal\nline (the median of pure noise is about 0.7 x noise): 'contrast\n"
         "good, threshold bad' only happens when the threshold is set\nhigher than 6 - then weak real peaks like C are lost.", va="top", family="monospace", fontsize=10.5)
for k, (lab, i) in enumerate(ex):
    if i is None: continue
    n0, h0 = P[i]; ii = int(round((aN.hi_ppm - n0) / aN.dppm)); jj = int(round((aH.hi_ppm - h0) / aH.dppm))
    y0 = 0.05 + (3 - k) * 0.162
    a = fig.add_axes([0.06, y0, 0.20, 0.11]); b = fig.add_axes([0.32, y0, 0.30, 0.12]); c = fig.add_axes([0.68, y0, 0.28, 0.12])
    wN, wH = int(1.5 / aN.dppm), int(0.25 / aH.dppm)
    sl = (slice(max(0, ii - wN), ii + wN), slice(max(0, jj - wH), jj + wH))
    Z = D[sl]; lv = sig * 5 * 1.6 ** np.arange(12)
    a.contour(xH[sl[1]], yN[sl[0]], Z, levels=lv, colors="k", linewidths=0.5); a.contour(xH[sl[1]], yN[sl[0]], Z, levels=-lv[::-1], colors="r", linewidths=0.5)
    a.plot(h0, n0, "o", ms=11, mfc="none", mec="tab:orange", mew=2); a.set_xlim(xH[sl[1]][0], xH[sl[1]][-1]); a.set_ylim(yN[sl[0]].max(), yN[sl[0]].min())        # 1H high -> low left to right; 15N low at the top
    a.set_xlabel("1H (ppm)", fontsize=8); a.set_ylabel("15N (ppm)", fontsize=8); a.tick_params(labelsize=7); a.set_title(lab, fontsize=10, loc="left", pad=4)
    row, col = D[ii, :], D[:, jj]
    mr, mc = np.median(np.abs(row)), np.median(np.abs(col))
    for axx, xs, tr, m, nm in ((b, xH, row, mr, "1H line through it"), (c, yN, col, mc, "15N line through it")):
        axx.plot(xs, tr / sig, lw=0.7, color="k"); axx.axhline(m / sig, color="tab:blue", lw=1.2); axx.axhline(-m / sig, color="tab:blue", lw=0.6, ls=":")
        axx.axhline(T, color="tab:red", lw=0.8, ls="--")
        x0 = h0 if axx is b else n0; axx.plot(x0, D[ii, jj] / sig, "o", ms=8, mfc="none", mec="tab:orange", mew=2)
        axx.set_xlim(xs[0], xs[-1]); axx.tick_params(labelsize=7); axx.set_xlabel(nm + " (ppm)", fontsize=8); axx.set_ylabel("x noise", fontsize=8)
        top = max(abs(D[ii, jj]) / sig * 1.3, 12); axx.set_ylim(-0.25 * top, top)
        axx.text(0.01, 0.92, "median |line| = %.1f x noise" % (m / sig), transform=axx.transAxes, fontsize=8, color="tab:blue")
    b.text(0.62, 0.92, "S/N %.0f   contrast %.0f" % (snr[i], con[i]), transform=b.transAxes, fontsize=9, weight="bold")
fig.text(0.06, 0.002, "Blue line: median |value| of the line (its level sets the contrast); red dashed: the threshold (6 x noise); orange circle: the maximum judged. Spectrum axes: 1H high -> low, left to right; 15N low at the top.", fontsize=9)
plt.savefig("/path/to/software", dpi=110); print("ok", [(lab[0], None if i is None else (round(snr[i], 1), round(con[i], 1), np.round(P[i], 2).tolist())) for lab, i in ex])
