# CLIP (Contrast and Local-Intensity Picking) and peak fitting

**the contrast by decoys** - how *Suggest* and autoPilot now choose the contrast from the false discovery rate measured on the spectrum itself: `docs/CLIP_DECOY.md`.

**CLIP** is the name of Pheasant NMR's automatic peak picking: local maxima above *threshold* x noise (the local intensity), filtered by the *contrast* against the median of their own lines. How it works, how to set the two numbers and a figure: `docs/CLIP-SPINWEAVE.md`.

Pheasant NMR picked peaks only by hand (click, import a list, *Optimize positions*). This page records what was added, how it was checked, and what is planned. **Inspired by PINT and iPick, this is Pheasant NMR's own 2D peak picking**; the user-facing description is in the manual, section 2t. The central idea for the user: **combine the threshold and the contrast** to filter out the noise peaks and the satellite peaks (ridges, feet and wiggles of strong peaks), and set the two numbers by eye with the preview (*Find the settings*); that is more accurate than one automatic threshold. The plan is **Pheasant NMR's own version of two programs**: **iPick** (peak picking and validation, Lee group, in POKY / NMRFAM-SPARKY; BSD 2-Clause, `github.com/pokynmr/ipick`, installed for comparison at `/path/to/software`) and **PINT** (line shape fitting of overlapped peaks and the volumes, Niklasson, Lundstrom et al., J Biomol NMR 2017 and 2013, `pint-nmr.github.io/PINT`; its source was not read). Both are read for their ideas; the code here is written for Pheasant NMR.

## What exists (v1: picking)

`pheasant_nmr/picking.py`, used by the page **2D analysis > Peak picking** (and `POST /api/peaks/pick`):

1. **Noise** from the quietest regions: the spectrum is cut into blocks (about 24 per dimension), the noise of a block is its median absolute deviation / 0.6745, and the noise of the spectrum is the lower quartile of the block values. A block with a peak, a ridge or the water has a larger value and is not counted. (iPick: the median of 100 random points; the median absolute deviation of the whole spectrum is larger the more signal there is: 1.8 x on the 15N-HSQC below.)
2. **Candidates**: points that are the largest of their neighbourhood (half width 1 point in every dimension) and above the threshold, 6 x noise by default; positive, negative or both.
3. **Merging**: maxima closer than `min_sep` points, or whose valley on the line between them is higher than `drop` (0.8) x the lower of the two, are one peak (iPick has the same two parameters, minimum distance and drop factor).
4. **Position and height** by a parabola through the three points around the maximum in each dimension.
5. **Contrast test** (new, not in iPick): the height must be at least 10 x the median |value| of the row and the column through the peak. The t1-noise ridges and the feet of strong peaks raise the whole line and fail the test; a real peak does not. `contrast = 0` switches it off.
6. Every peak carries its signal-to-noise, its contrast and the width at half height (points).

## Where it is

**2D analysis > Peak picking** (the second tab, after Overlay): picking, fitting and cleaning in one place. Tick the spectra in the list on the right (a processed `.ucsf` of the project); *on the first spectrum* (the reference of a titration or a series) or *every ticked spectrum*; threshold, contrast and signs; **Pick peaks** picks and, with *then fit the line shapes* ticked (the default), fits all the peaks of the list at once (shape, widths, *move peaks*; **Fit peaks** does the fit alone, for example after you deleted peaks). The peaks go into the peak list (`peaks.json`) of the experiment of each spectrum, which is the list that Peak ratios, CSP / Kd, Relaxation and IPAP read.

The **table** under the controls and the **marks** on the spectrum are the list of the first spectrum ticked (S/N, height, volume with its error, source of the position). Tick peaks in the table or click them on the spectrum; **Select all**, **Unselect all**, **weak: S/N below ...** (the weakest picks are the most likely noise), **Delete selected**, **Clear all peaks** (asks first; every ticked spectrum), **Undo** (the last 20 changes). *match first <-> last (titration)* (three spectra or more, on the first spectrum) also picks the last spectrum and pairs the peaks that vanished from their first position with the ones that appeared in the last one; the pairs are the anchors of the tracking in CSP / Kd. Peak ratios, CSP / Kd and Relaxation do not pick (their pages say so); IPAP uses the HSQC peaks made here. With *edit peaks on the spectrum*: drag a peak to move it (its height and volume are cleared: fit again), right click a peak to delete it, click an empty place to add a peak exactly there. The Peaks tab keeps the other table functions (assignments, import, export, the numbers) and shows the *vol. error* column; it has no picking.

**Finding the threshold and the contrast** (the box *Find the settings*): the server finds every candidate (local maximum above 3 x noise) once, with its signal-to-noise and its contrast, and the page applies the two numbers at once, so nothing waits when you change them. The **histogram** of the candidates by signal-to-noise (log scale, counts on a log scale) shows the pale noise on the left, the peaks on the right and the threshold as a line; coloured bars pass both numbers, grey bars fail the contrast. **On the spectrum**, rings mark the candidates that pass and grey dots the ones the contrast test throws out (the ridges and the feet of strong peaks), before you pick anything. **Suggest settings** looks for the gap between the noise and the peaks (the split of the log signal-to-noise with the largest variance between the two groups, used only when the two groups are clear) and sets the threshold a little below its middle, so weak peaks stay; the contrast is changed only when the candidates above the threshold still hold a small group of clearly lower contrast, else it stays at 10. Checked on a 15N-HSQC: the histogram has two clear groups (noise at 3-25 x noise, peaks above 90), the suggestion is a threshold of 20 x noise and the contrast stays, which passes 90 of the 94 picks of the default (6 x noise, contrast 10) and drops the weak ones; the hand-picked list has 76. The marks are drawn with a dark or a light halo and a colour that suits the theme (yellow on dark, purple on light), so they are clear in both.

The new peaks are **added** to `peaks.json` (a peak within 0.02 ppm 1H / 0.2 ppm 15N or 13C of an existing one is not added twice), marked `origin.kind = "auto"`, with their signal-to-noise and contrast. Check them in the 2D view; tick and delete the ones that are not peaks.

## How it was checked

A synthetic spectrum with 25 peaks (a fifth of them negative), noise and a noisy column (`tests/test_features.py`, `test_automatic_picking_finds_the_peaks_and_not_the_ridges`): at least 24 found, at most 28 picked, nothing on the ridge, the position of the largest peak to 0.3 points.

A real spectrum: a 15N-HSQC (128 x 842 points), 76 peaks assigned by hand:

| | peaks | manual peaks found (of 76) | near a manual peak |
|---|---|---|---|
| iPick, multiplier 8.5 | 163 | 75 | 80 |
| Pheasant NMR, 6 x noise, contrast 10, drop 0.8 | 94 | 72 | 71 |
| Pheasant NMR, contrast 0 (no ridge test) | 356 | 72 | |

(tolerance 0.3 ppm in 15N, 0.03 ppm in 1H). The peaks that are not near a manual peak: with the contrast test, mostly real peaks that the manual list does not have (the Asn / Gln side-chain NH2 pairs near 112 ppm 15N, signal-to-noise 100-350) and the weakest; without it, the noise at 5-13 x noise with a contrast of 2-6, while the manual peaks have a signal-to-noise of 100-300 and a contrast above 30. The few manual peaks that are not found sit in crowded places where two peaks are about one point apart in 15N (the drop factor merges them; a joint fit, below, is the way to tell them apart).

Not a good test: the 13C-HSQC of a fully labelled protein (1024 x 1024 points, a ubiquitin sample) has thousands of maxima above 6 x noise (many real peaks and the artefacts of very strong ones) and a manual list of only 20 methyl peaks; no number can be taken from it.

## What exists (v2: the line shape fit, the PINT part)

`pheasant_nmr/fitting.py`, used by **Fit peaks** on the page 2D analysis > Peak picking (`POST /api/peaks/fit`):

1. **Overlap groups**: two peaks are in one group when they are closer than 2.5 x the larger line width in both dimensions; a chain of such pairs is one group. Each group is fitted by itself, on the box of the group plus 2 x the width on every side; **every peak of the table takes part** (the ticked ones are updated), so a neighbour is not left out.
2. **Model**: a 2D peak is `h x S(y; wy) x S(x; wx)`, the line shape `S` Gaussian (the default, as in PINT), Lorentzian, or pseudo-Voigt (a mix of Lorentzian and Gaussian of equal width, the mix fitted), widths in points; a constant baseline per group. Per peak: height, two positions (bounded: 1.5 points from where they start, or fixed), two widths (own, or one pair shared in a group, or fixed). A group of four peaks or more is first fitted with shared widths and then with own widths, which is faster and ends in a better minimum (24 s -> 4 s in an example).
3. **Volume** (units of the spectrum x points x points) from the fitted height and widths, **with an uncertainty**: from the Jacobian of the fit, with the scale of the larger of the noise and the residual (a shape that does not fit makes the error larger; so the error includes the misfit), or by resampling (`mc`: refits of the model with noise added). The error of the position and the line widths (in Hz) are stored too.
4. The result goes to the table: `height`, `height_err`, `volume`, `volume_err`, the error and the line width of every position, and `fit` (model, group, size of the group, rms in noise units, misfit as a fraction of the highest point of the region, the centre, the widths in points, the spectrum). *Move peaks* also puts the peak at the fitted centre (position source *optimized*); off by default.

**How it was checked**

* Synthetic spectrum (`tests/test_features.py`, `test_joint_line_shape_fit...`): a pair of peaks 1.5 and 6 points apart, 120 noise realisations: the volumes are unbiased (< 1 %), the reported error is 0.9-1.1 x the scatter of the fitted volumes, and the error covers the true volume in 66-71 % of the fits (one sigma: 68 %); the residual is noise.
* Real spectrum (a 15N-HSQC, 76 hand-picked peaks): the 76 peaks form 28 groups (the largest has 20 peaks); fitted volume / box sum is **1.00** for the peaks that are alone and a median of **0.53** (0.09 - 1.03) for peaks in groups of three or more: the box sum counts the neighbours. The median misfit is 4.3 % of the highest point of a region with a Gaussian (Lorentzian 4.8 %, pseudo-Voigt 4.3 %; a Gaussian is not exactly the line shape of a spectrum with a window and a few points per line in 15N), the median volume error 5.3 % with own widths and 3.9 % with shared widths (Lorentzian 7.3 / 4.2 %, pseudo-Voigt 6.3 / 4.7 %; these are the numbers after the error bug below was fixed: before, the errors with shared widths were 1 - 2 %), 12 s for own widths and 3 s for shared ones, and no two peaks collapse into one.
* Not checked: volumes against a second program (PINT itself was not run); the error by resampling on real data; series with shared positions and widths. The 3D fit has its own checks (below).

## What exists (v3: the series fit)

The Relaxation, CSP / Kd and Peak ratios pages did not pick or fit in the other spectra of a series: they **tracked** each peak, that is the highest point in a small window (0.05 x the search radius in 1H, 0.5 x in 15N, extended by the trend of the previous two spectra) of every spectrum, refined by a parabola, and used that point as the height (flagged lost below 4 x noise, but still used). Two weaknesses: a peak whose signal is gone gets the height of the noise maximum (always positive, about 2 x the true value at 1 % signal), and a neighbour that is higher in the window (overlap) takes over.

**Peak picking > Series > Fit the series** (`POST /api/peaks/series_fit`, `fitting.fit_series`):

1. The spectrum with the strongest peaks (for a relaxation series the shortest delay) is the **reference**: the peaks of the list are fitted freely there (v2).
2. **Relaxation, the peaks do not move**: every spectrum (the reference too) gets only its **heights**: a linear least squares per overlap group at the fitted positions and widths of the reference, with the baseline of the group. Nothing is searched, so nothing jumps; a peak whose signal is gone comes out as about zero (also slightly negative) with its error, an unbiased number. The error is the noise of the spectrum scaled by how well the shapes fit, and is larger where peaks overlap.
3. **Titration, the peaks may move**: from the reference outwards each spectrum is fitted starting where the one before ended, the positions free within 1 point, the widths those of the reference.
4. The Relaxation, CSP / Kd and Peak ratios pages then take these heights (and positions) instead of the highest points; the relaxation fit gives every height its **own error** (`sigmas`), so a long delay with a small signal weighs less. *Use the highest points again* switches the tracking back. The result is kept in the page (not saved with the analysis yet).

**Checked** on the T1 series (84 peaks, 12 delays 10 - 1200 ms): the median R1 is the same (2.066 and 2.064 per second); the rates differ by a median of 0.8 % for the peaks that are alone, 1.2 % in groups of two or three and 1.5 % in larger groups (largest difference 0.59 per second, in a group of four or more); the reported error of the rate is 0.009 against 0.004 (the old one counts the noise only); the page itself gives the same numbers as the script. With no signal left (the same planes, the real peaks made to decay with 250 ms so that 0.8 % is left at 1200 ms, the real noise of each plane put back): the height at 1200 ms is 1.9 % of the first with the highest point (the noise floor) and 0.86 % with the fit (true 0.82 %); the rate is 3.82 per second with the highest points (-4.5 %, scatter 0.26) and 4.00 with the fit (0.0 %, scatter 0.18; true 4.0).

**A bug found on the way**: the errors of `fit` were far too small for spectra with large numbers (heights of 1e10): the columns of the Jacobian differ by many orders of magnitude and the inverse dropped the height direction (an error of 1e-13 for a height of 4e10). The columns are scaled now; the errors do not depend on the scale of the data (tested with a factor 1e9) and the calibration test (one-sigma coverage 66 - 71 %) is the same.

## Plan

* **Reliability** of a peak (iPick has a score from the volume, the signal-to-noise and the line width, with weights you can change; its formula is in its supplement, which was not read): from the fitted height, the volume, the signal-to-noise, the contrast and the line width relative to the other peaks.
* **Cross-validation across spectra** (iPick `xcheck`): a peak that is in no other spectrum of the project (titration, temperature, relaxation series) within a tolerance is probably noise; with the water region excluded.
* Volumes of the series as a table (R1, R2, NOE, and later CPMG, CEST and Rex), widths that may differ from spectrum to spectrum, and the same for Peak ratios and IPAP.
* A **residual map** of a fit (`fitting.residual` exists; not on the page yet), the true Voigt shape, and a coupling (J) pattern for doublets.
* 3D: done, see the next sections. Not done: 4D, cross-validation between 3D experiments, the use of the 3D list to assign (strips of the same 1H, 15N in different experiments are there to look at).

## What exists (v4: 3D picking and fit, and the series fit saved)

* **3D picking** (`picking.pick` works on float32 cubes without a copy; page *3D analysis > Peak picking*, `POST /api/peaks3d/pick`): the 2D method; the noise of a cube is a lower quantile of the blocks and the plain MAD of a thinned copy; the contrast is the height over the largest of the median |value| of the three planes **and the three lines** through the peak (a ridge is a line: with planes alone a ridge of 40 x noise along one dimension leaves five false peaks, test `test_picking_a_3d_cube`). *Suggest* looks at the **count of peaks against the contrast** (a cube has no gap between noise and peaks) and puts the contrast at the start of the flat part.
* **3D fit** (`fitting3d.py`, `POST /api/peaks3d/fit`): the 2D fit with three dimensions on a box around each group (the cube is not copied), sparse Jacobian within +-8 widths. Synthetic cubes: heights, positions and widths recovered, the reported height error equal to the scatter within a factor of two (`test_3d_line_shape_fit_recovers_the_truth_and_calibrates_its_errors`); HNCO of ubiquitin: 97 peaks in 3.4 s, median misfit 0.9 %.
* **Where the list is**: the experiment's `peaks.json` with three dimensions, the direct one first (1H, 15N, 13C), shown in the Peaks tab; Strips marks the peaks of each experiment's list (read only).
* **The series fit is saved** with the analysis (`sfit` in `analysis.json`), and a crowded group (more than 25 peaks) is fitted with a sparse Jacobian: 277 peaks of the T1 series, shared widths 171 s -> 10 s, the same misfit.

**Compared with a plain threshold and with iPick** (HNCO of ubiquitin, 256 x 128 x 839, the 106 peaks of the 15N-HSQC of the same sample as the reference: a 3D peak counts when its 1H and 15N are within 0.04 and 0.4 ppm of one; the HSQC list is not the truth of an HNCO, so only the differences mean something):

| picker | peaks | on an HSQC peak | not on one | HSQC peaks covered |
|---|---|---|---|---|
| local maxima > 6 x noise | 36 083 | 9 902 | 26 181 | 105 / 106 |
| iPick, 8.5 x its noise | 32 011 | 9 459 | 22 552 | 104 / 106 |
| Pheasant NMR, 6 x noise, contrast 94 (Suggest) | 97 | 78 | 19 | 75 / 106 |
| iPick, the highest 100 | 100 | 79 | 21 | 75 / 106 |
| Pheasant NMR, contrast 30 | 325 | 174 | 151 | 85 / 106 |
| iPick, the highest 400 | 400 | 181 | 219 | 84 / 106 |

A threshold alone cannot be used on a cube (t1 noise of the NUS reconstruction and the wiggles of strong peaks give tens of thousands of maxima); iPick is used with a number of peaks, which one has to know. At the same number of peaks the two choose about the same (79 against 78), so what Pheasant NMR adds is that the number comes out of the contrast and the count curve, and the fitted heights, volumes and errors. One cube and one reference list: no hand-picked HNCO list, and neither picker was checked against the assignment. The 2D numbers (76 hand-picked peaks) are above: iPick at 8.5 x noise finds 75 with 163 peaks, Pheasant NMR 72 with 94.
## Licence note

iPick is BSD 2-Clause. No iPick code is in Pheasant NMR; if some is taken later, its copyright notice and licence text must be kept with it. PINT's licence was not found; nothing of its source was used.
