# CLIP with the contrast by decoys

Automatic peak picking in which the one free number of CLIP, the contrast, is chosen so that the false discovery rate measured on the spectrum itself stays at a
target. Code `pheasant_nmr/autopick.py`; used by the page (*2D analysis > Peak picking* and *3D analysis > Peak picking*, button *Suggest*) and by autoPilot (every 3D table).
CLIP itself (candidates, noise, contrast) is described in `docs/PICKING.md` and `docs/CLIP-SPINWEAVE.md`; this page is the method of choosing its settings.

## 1. Why

CLIP keeps a local maximum when it is above *threshold* x noise and when its **contrast** - its height over the median of the absolute values of the lines through it -
is at least a set number. The contrast removes t1-noise ridges, the feet and wiggles of strong peaks and most of the noise maxima; it is the number that decides how many
peaks a crowded spectrum gets. Earlier versions suggested it from the **count of peaks against the contrast**: the count falls steeply while the contrast removes
artefacts and becomes flat where only peaks are left. On the HNCO of ubiquitin this works (contrast 94, 97 peaks). On the autoProcess spectra of ICV68 and ICV84 the rule
**failed on 21 of 30 cubes**: mostly the curve has no flat part (it falls all the way: ICV68 HNCACB 9 257 peaks at contrast 10, 1 510 at 30, 304 at 66, 235 at 100,
141 at 200) and the page default 10 stayed (4 000 - 17 000 peaks per cube); on four the 20 000-candidate cap flattened the low end and contrast 4 was taken. A table of 15 216 peaks for the
HN(CA)CO of ICV84 made SpinWeave assign 44 of 78 CO correctly instead of 77.

**Figure** `docs/figures/clip_threshold_contrast.png` (made by `docs/figures/clip_threshold_contrast.py`): every local maximum of the ICV68 15N-HSQC by signal-to-noise and
contrast, and four of them with their region, their 1H line and their 15N line - A a peak (passes both), B a tall point on the ridge / foot of a strong peak (above the
threshold, contrast 6: the whole 15N line is raised, median 3.5 x noise), C a weak real peak (contrast 11, signal-to-noise 12: kept at 6 x noise, lost at a higher
threshold), D noise (fails both). Below 6 x noise a maximum cannot reach contrast 10 on a normal line (the median of pure noise is about 0.7 x noise), so 'contrast good,
threshold bad' happens only when the threshold is set higher than 6.

## 2. Principle: target and decoys on the same spectrum

A threshold on a score is set by the false discovery rate (FDR) when the score of a known-false population can be measured next to the population of interest (the
target-decoy idea of proteomics database searches). In NMR the spectrum itself provides such decoys, because a real peak can only be at certain places:

* **Root decoys (3D).** Every peak of a 3D sits on a peak of an HSQC by the pair (heavy atom, the 1H attached to it): an HN-detected 3D (HNCO, HNCA, HN(CO)CA, HN(CA)CO,
  HNCACB, CBCA(CO)NH, C(CO)NH, H(CCO)NH, HBHA(CO)NH, 15N-TOCSY, HN(CA)NNH, 15N-NOESY) on the 15N-HSQC by (15N, detected 1H); a 13C-edited 3D on the 13C-HSQC by
  (13C, its proton). Maxima whose pair is on no HSQC peak cannot be real peaks of that spectrum; they measure how many false maxima pass a contrast per unit area, and
  the same density applies to the area on the HSQC peaks.
* **Sign decoys (2D, or a 3D without an HSQC table).** In a spectrum whose real peaks all have one sign, the maxima of the other sign are noise and artefacts: t1 noise and
  truncation wiggles have both signs equally.

The contrast is then the lowest one at which the estimated FDR is at most the target. Nothing is learned from other proteins and no answer key is used; the spectrum
and the project's own HSQC table are the only inputs.

## 3. The method

### 3.1 Candidates

CLIP candidates of the whole spectrum: local maxima of |intensity| (both signs) at least `MULT` = 6 x noise (the noise from the quietest blocks, as in CLIP), merged as in
CLIP (drop 0.8), each with its position (parabolic, between points), height, signal-to-noise and contrast; at most 200 000 (the highest).

### 3.2 Root decoys (a 3D with an HSQC peak table)

1. **The root pair of each maximum.** Heavy atom = the indirect heavy-atom axis that carries the attached proton; 1H = the detected 1H, **except in the HCCH-TOCSY**
   (Bruker `hcchdigp3d`), whose 13C belongs to the **indirect (starting) 1H**: on ICV68 / ICV84, 77-82 % of the strong cross peaks sit on a 13C-HSQC peak by
   (13C, indirect 1H) and only 23-33 % by (13C, detected 1H). In the (H)CCH-TOCSY and the 13C-NOESY-HSQC the 13C belongs to the detected proton.
2. **Calibration.** The HSQC peaks are laid onto the 3D by the offset (heavy atom, 1H) that the isolated HSQC peaks agree on (`sidechain13c.align_isolated`, the method of
   `docs/MANUAL_DETAILED.md` 2-1), refined by the repeated median, using the strongest 5 % of the off-diagonal maxima.
3. **On and off.** A maximum is *on* when its pair is within the tolerance of a calibrated HSQC peak: heavy atom max(0.3 ppm, 0.6 points of that axis), 1H 0.03 ppm.
   The area ratio r = A_on / A_off is measured on a 500 x 500 grid over the box of the HSQC peaks (+-1 ppm heavy atom, +-0.1 ppm 1H): the share of the grid within the
   tolerance of an HSQC peak.
4. **The diagonal** (TOCSY / NOESY: indirect 1H = detected 1H within 2 points; CCH-TOCSY: 13C = 13C within 1 point) is left out of the statistics: diagonal peaks are on
   an HSQC peak by construction and would make the FDR look smaller than it is for the cross peaks.
5. **FDR.** For a contrast c, with n_on(c) / n_off(c) the off-diagonal maxima in the box with contrast >= c on / off the HSQC peaks:

       FDR(c) = n_off(c) * r / n_on(c)

   The contrast is the lowest c on a log grid (120 values from 3 to 3 000) with FDR(c) <= target. **Target 1 %** for spectra with one or a few peaks per strip (the triple-
   resonance experiments); **10 %** for TOCSY and NOESY (15N-TOCSY, HCCH- and (H)CCH-TOCSY, 15N- and 13C-NOESY), which have many weak relay or NOE peaks per strip that a
   1 % target would cut (the 15N-TOCSY of ICV68 would keep 335 peaks for 81 residues).
6. **What is kept.** Maxima on an HSQC peak (or on the diagonal) with contrast >= c; maxima on no HSQC peak only with contrast >= c_1% (the contrast of FDR 1 %): with a
   10 % target a peak on no HSQC peak is most likely an artefact, but an amide missing from the HSQC table must not lose all its peaks.
7. **The probability of each peak** is 1 - the local FDR of its contrast: the FDR in each bin of the contrast grid, made monotone (it may only fall as the contrast rises).
   It is written into the peak table (`origin.p`); SpinWeave reads it for NOESY peaks (as `p_real`, the prior that the peak is real).

### 3.3 Sign decoys (a 2D, or a 3D without an HSQC table)

Used when the 60 strongest maxima are at least 90 % of one sign. With M(c) / O(c) the maxima of the major / other sign with contrast >= c:

    FDR(c) = O(c) / M(c)

and the contrast is the lowest one with FDR <= 1 % (10 % for TOCSY / NOESY). Not used when the strong peaks have both signs (HNCACB, HN(CA)NNH, constant-time HSQC,
folded peaks of the other sign).

### 3.4 When neither applies

The flat-part rule of the page (the lowest contrast before the count of peaks starts to climb again), else contrast 10. The page and the autoPilot log always say which
rule was used.

### 3.5 Parameters

| name | value | where |
|---|---|---|
| threshold | 6 x noise | `autopick.MULT` |
| FDR target | 1 % (few peaks per strip), 10 % (TOCSY, NOESY) | `FDR_FEW`, `FDR_MANY`, `MANY` |
| off-root peaks | kept only at the 1 % contrast | `root_decoy` |
| tolerance | heavy atom max(0.3 ppm, 0.6 points); 1H 0.03 ppm | `root_decoy` |
| diagonal | 2 points (1H x 1H), 1 point (13C x 13C) | `diagonal` |
| contrast grid | 120 log steps, 3 - 3 000 | `GRID` |
| candidates | at most 200 000 | `MAX_CAND` |
| sign decoys | 60 strongest, >= 90 % one sign | `sign_decoy` |

None of them was fitted to a protein; the targets are the conventional 1 % and a looser 10 % for spectra whose weak peaks matter.

## 4. Where to use it

* **Page, 3D** (*3D analysis > Peak picking*): **Suggest** asks the server; with the project's HSQC table of the right nucleus it reports the root decoys, the contrast,
  the FDR target, the peaks and how many are on HSQC peaks. **Pick peaks** with these numbers uses the whole rule (off-root peaks at 1 %, probabilities); change a number
  to pick by threshold and contrast only (plain CLIP).
* **Page, 2D** (*2D analysis > Peak picking*): **Suggest** uses the sign decoys when the strong peaks have one sign, else the page's own rule.
* **autoPilot**: the 2D tables as before (the 15N-HSQC amides, the 13C-HSQC by TOCSY evidence); every 3D is then picked with root decoys against them, several cubes at a
  time in separate processes (`autopilot/picking.py`; setup `picking: "strip"` for the strip tables of 0.7.x).
* **Command line** (one cube): `python -m pheasant_nmr.autopick CUBE.ucsf KIND ROOTS.npy OUT.json` (ROOTS: (heavy atom, 1H) of the HSQC peaks; KIND as in SpinWeave,
  e.g. HNCA, HCCHTOCSY, NOESY).
* **API**: `POST /api/peaks3d/pick` with `suggest: true` (the settings) or `decoy: true` (pick); `POST /api/peaks/pick` with `suggest: true` (2D).

## 5. Validation

Same autoProcess spectra (autoPilot run 2 of 2026-11-26), same 2D tables, SpinWeave with the autoPilot settings on copies of the projects; scored against SpinWeave on the
person's own lists and the side-chain reference `ref_v1`.

Peaks per spectrum (ICV68 / ICV84):

| spectrum | page Suggest | decoys |
|---|---|---|
| HNCO | 152 / 4 122 | 168 / 149 |
| HN(CA)CO | 206 / 15 216 | 222 / 213 |
| HNCACB | 14 619 / 6 480 | 405 / 416 |
| HNCA | 269 / 276 | 253 / 242 |
| HN(CA)NNH (2nd) | 17 113 / 15 676 | 327 / 313 |
| 15N-TOCSY | 5 949 / 4 980 | 445 / 411 |
| 15N-NOESY | 5 194 / 4 333 | 1 348 / 1 125 |
| HCCH-TOCSY | 6 782 / 6 109 | 1 865 / 1 682 |
| 13C-NOESY | 6 158 / 5 472 | 1 846 / 1 792 |

Assignment (backbone = residues with p >= 0.9 of the counted ones; HN against the person's 15N-HSQC labels; side chains level A against `ref_v1`):

| tables | ICV68 backbone | ICV68 HN | ICV68 side A | ICV84 backbone | ICV84 HN | ICV84 side A |
|---|---|---|---|---|---|---|
| strip picking (0.7.x) | 76/81 | 78/80 | 81 % | 74/81 | 75/78 | 81 % |
| page Suggest | 79/81 | 78/80 | 85 % | 73/81 | 75/78 | 68 % |
| decoys | 78/80 | 78/80 | 81 % | 80/81 | 76/78 | 84 % |
| (the person's own lists) | | 80/80 | 82 % | | 76/78 | 84 % |

SpinWeave took 23 s on the decoy tables, 118-502 s on the page-Suggest tables. A full autoPilot run on ICV84 with decoy picking (2026-11-26) assigned the backbone of
81 / 81 counted residues with p >= 0.9.

Two earlier variants failed and are recorded: the HSQC roots matched by the detected 1H in the HCCH-TOCSY (29-57 peaks), and the spectrum's own diagonal as the roots
(the diagonal picks noise: 500 - 3 400 "roots").

## 6. Limits

* **Root decoys need the HSQC table** of the right nucleus in the project; its quality matters: false HSQC peaks (ripples, feet) count their 3D maxima as real. On a crowded protein
  (15N t1 26 ms, crowded helices) the 15N-HSQC held 181 amide roots for about 110 residues; the backbone stayed at 76 / 102 (the person's own lists: 80 / 103).
* **The off-root density is assumed uniform** in the box of the HSQC peaks. t1-noise ridges and wiggles that run through an HSQC peak position are on it and are not
  counted as decoys; the contrast test removes most of them, but the FDR of spectra with strong ridges is somewhat underestimated.
* **Sign decoys** fail when real peaks have both signs; such spectra fall back to the page's rule unless an HSQC table exists.
* The targets (1 %, 10 %) are conventions; the probability per peak lets later steps weigh the weak ones instead of a second threshold.
* Checked on three proteins of one laboratory (ICV68, ICV84 and one more); Ub not yet.

## 7. Test

Unit test `tests/test_autopilot.py::test_autopick_sign_and_root_decoys`.
