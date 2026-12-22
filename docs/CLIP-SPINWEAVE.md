# CLIP and SpinWeave: how they work, how to use them, and figure prompts

**Why the contrast** (a figure with a peak, a ridge point, a weak peak and noise, each with its lines): `docs/figures/clip_threshold_contrast.png`, explained in `docs/CLIP_DECOY.md`.

Figures made from real data (ubiquitin, the lab's NUS data set), in `docs/figures/`:

* `clip_workflow.png` – CLIP: the steps, and for the 15N-HSQC of ubiquitin the two numbers (signal-to-noise and contrast) of every candidate, the histogram, and the spectrum with the picks and the removed ridges.
* `spinweave_workflow.png` – SpinWeave: the steps, and the two result plots (confidence by residue, assignment overview) of the ubiquitin run.

---

## 1. CLIP = Contrast and Local-Intensity Picking

**What it does.** It finds the peaks of a processed 2D or 3D spectrum and gives every peak a position (ppm), a height, a signal-to-noise and a *contrast*. The idea for the user: **two numbers, the threshold and the contrast, are combined** to remove the noise peaks (low) and the satellite peaks (ridges of t1 noise, feet and wiggles of strong peaks). They are set by eye on a preview, which is more accurate than one automatic threshold.

**Steps** (`pheasant_nmr/picking.py`)

1. **Noise σ** from the quietest part of the spectrum: the spectrum is cut into blocks (about 24 per dimension), the noise of a block is its median absolute deviation / 0.6745, the noise of the spectrum is the lower quartile of the blocks (a block with a peak, a ridge or the water is larger and does not count).
2. **Local intensity**: a candidate is a point that is the largest of its neighbourhood (half width 1 point in every dimension) and whose |height| is at least **T × σ** (the *threshold*, default T = 6); positive, negative or both signs.
3. **Merge**: maxima closer than `min_sep` points, or whose valley on the line between them is higher than 0.8 × the lower maximum, are one peak.
4. **Position and height** by a parabola through three points in every dimension (positions finer than a point).
5. **Contrast**: the height must be at least **C × the median |value| of the row and the column** through the peak (default C = 10). In a 3D the median of the three planes **and of the three lines** through the peak. A t1-noise ridge or the foot of a strong peak raises its whole line and fails the test; a real peak does not.
6. Every peak keeps its S/N, contrast and line width (points). **Fit peaks** (optional) fits the line shapes of overlapping groups and gives heights, volumes and errors.

**Suggestions for users**

| situation | what to do |
|---|---|
| start | 2D: T = 6, C = 10. Look at the preview (rings = picked, grey dots = removed by the contrast) before picking. |
| too many peaks, many on noise | raise **T** (use *Suggest settings*: it puts T in the gap of the S/N histogram, between the pale noise and the peaks). |
| real peaks are missing | lower **T** (weak peaks), and check the histogram: a peak at S/N 10 needs T below 10. |
| rows of dots along a strong peak or along one axis (ridges, feet) | raise **C**; they have a low contrast (2 - 6) while real peaks have 30 or more. |
| rings of the contrast test sit on real peaks of a crowded region | lower **C** (overlap raises the median of the line). |
| 3D cube | there is no gap between noise and peaks: use **Suggest**, which looks at the number of peaks against the contrast and puts C at the start of the flat part; a threshold alone gives tens of thousands of maxima on a cube. |
| after picking | tick and delete what is not a peak; the weakest peaks (*weak: S/N below ...*) are the most likely noise. |

**Checked** (a 15N-HSQC with 76 hand-picked peaks): iPick at 8.5 × its noise 163 peaks, 75 of 76 found; CLIP at T = 6, C = 10: 94 peaks, 72 of 76 found; without the contrast test 356 peaks, the extra ones at S/N 5 - 13 with a contrast of 2 - 6. (`docs/PICKING.md` has the details and the 3D comparison.)

### Prompt for a figure of CLIP

> Scientific schematic for a methods paper, clean flat style, white background, sans-serif labels. Title: "CLIP: Contrast and Local-Intensity Picking". Top row: six rounded boxes joined by arrows, in blue except box 5 in orange: (1) Noise σ from the quietest blocks (MAD/0.6745); (2) Threshold: local maxima with height ≥ T×σ; (3) Merge maxima that are one peak; (4) Sub-point position by a parabola; (5) Contrast: height ≥ C × median of its row and column (the ridge test); (6) Peaks with S/N, contrast, width. Bottom row, three panels of real data: (a) scatter of every candidate, log S/N on x and log contrast on y, grey = rejected (noise and t1 ridges) and magenta = picked, a dashed blue vertical line at T and a dashed orange horizontal line at C, quadrant labelled; (b) histogram of S/N with the noise on the left and the peaks on the right and the threshold line; (c) a 2D 15N-HSQC contour plot with magenta rings on the picked peaks and small grey crosses on the horizontal streaks that the contrast test removed. Caption line: "T = threshold in noise units, C = contrast; raise T for noise, raise C for ridges."

---

## 2. SpinWeave = automatic assignment from peak lists

**What it does.** From the saved peak tables of the experiments of a project, the sequence and the expected shifts (random coil statistics, or the S2CS prediction of a structure), it assigns the backbone (N, H, CA, CB, CO) and then the side chains (aliphatic 13C and 1H), and gives **a probability for every assignment**, so the person sees what to trust and where to look.

**Backbone** (`pheasant_nmr/autoassign/backbone.py`)

1. **Calibrate** the lists against each other (one constant offset of H, N, aliphatic 13C and CO for every spectrum, found from the peaks) and the absolute 13C scale against the shift prediction; the offsets of every spectrum are in the result.
2. **Roots**: the peaks of the 15N-HSQC (duplicates merged). Amides that the HNN confirms and the HSQC lacks can be added.
3. **Spin system** of each root: CA, CB, CO of the residue (i) and of the one before it (i-1) from the 3D strips, where two spectra agree; the sign of the CB peaks is used when the heights carry it.
4. **Evidence**: how well the spin system fits each residue type and position (the expected shifts and their sigma), how well two roots link (HNN partner peaks, NOE contacts, C(CO)NH / H(CCO)NH / TOCSY side-chain fingerprints), each as a log-likelihood.
5. **Global assignment**: a forward-backward (CRF) pass over the chain with a one-to-one step gives, for every root and residue, a **probability**; classes: certain (≥ 98 %), 80 - 98 %, 50 - 80 %, 10 - 50 %, failed (< 10 %). A proline has no root; its CA, CB, CO are read from the strip of the next residue.

**Side chains** (`pheasant_nmr/autoassign/sidechain13c.py`)

6. **CH groups**: the peaks of the 13C-HSQC; diagonal peaks of the HCCH-TOCSY, CCH-TOCSY and 13C-NOESY that the HSQC lacks are added when two spectra show them. Every 3D spectrum is aligned to the HSQC by its own offset; a spectrum that is far off or does not match is **skipped and reported**.
7. **Priors**: CA and CB are the values measured by the backbone assignment; the side-chain carbons are matched to the carbons of the C(CO)NH of the residue; the other atoms (and the protons) come from the S2CS prediction.
8. **One-to-one assignment** of the atoms (a CH2 is two atoms) to the groups, with an "unassigned" option (Hungarian algorithm); TOCSY partners within one residue raise the score; the probability comes from the competing groups. The two protons of a CH2 are not told apart (x / y).

**Result and numbers.** The *confidence of a residue* is the probability of its backbone, or, with side chains, the mean over all its atoms (backbone atoms with the backbone probability, CH atoms with theirs, 0 for an atom without an assignment). The page shows four large numbers: **backbone completeness**, **side-chain completeness**, **NOESY completeness** (not done yet) and **success rate** (the share of residues with confidence ≥ 80 %), the *confidence by residue* plot and the FLYA-like *assignment overview* (atoms × residues, colour = probability), the offsets of every spectrum, and warnings (a spectrum that was not calibrated, lists with too few peaks).

**Suggestions for users**: check the table *Calibration and offsets of every spectrum* first (a large value means that spectrum was processed without the referencing); tick one list of each kind; give a structure (S2CS) when the side chains are wanted; pick all the peaks of the 13C-HSQC (a list with far fewer peaks than CH groups is reported); look at the shaded stretches of the confidence plot, those are the places to check by hand.

### Prompt for a figure of SpinWeave

> Scientific schematic for a methods paper, clean flat style, white background. Title: "SpinWeave: probabilistic automatic assignment from peak lists". Top: a green box "Inputs" (peak tables of the project: 15N-HSQC, HNCA, HN(CO)CA, HNCACB, CBCA(CO)NH, HNCO, HNN, C(CO)NH, TOCSY, 13C-HSQC, HCCH/CCH-TOCSY; sequence; S2CS prediction) → blue boxes "1 Calibrate (offset of every spectrum)", "2 Roots (HSQC peaks)", "3 Spin systems (CA, CB, CO of i and i-1)", "4 Evidence (shifts, HNN/NOE links, fingerprints)" → an orange box "5 Backbone: forward-backward over the chain, one root per residue, probability". Second row, joined from box 5 by an arrow "roots with p ≥ 0.9": blue "6 CH groups (13C-HSQC + diagonals of HCCH/CCH-TOCSY, each 3D spectrum aligned or skipped)", blue "7 Priors (measured CA/CB, C(CO)NH carbons, S2CS)", orange "8 Side chains: one-to-one assignment with an unassigned option, TOCSY links", green "Result". Below, two real result plots: a bar chart of the confidence of every residue (green certain, yellow and orange uncertain, a dashed line at 0.8) and a heat map "atoms × residues" (rows N, H, CA, HA, CB, HB, CG, HG, CD, HD, CE, HE, C'; green certain, orange uncertain, grey expected but not found). Woven-thread motif in the logo colours is welcome.
