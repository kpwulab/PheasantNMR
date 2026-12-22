# Side chains v3: HN pairs first (`autoassign/sidechain_v3.py`)

Agreed with the author on 2026-11-21. Option `sidechain_method = "v3"` (default); `"v2"` (`docs/SIDECHAIN_V2.md`) and `"v1"` stay available.

## The order a person works in

1. **Calibration first.** No measurement or matching between spectra that are not synced. `sidechain13c.run` measures and removes, before anything else:
   the 13C-edited 3D lists against the 13C-HSQC (diagonal peaks, 13C and 1H), the C(CO)NH carbons against the 13C-HSQC (13C, with a loose 1H tolerance), the 1H of the
   15N-edited strips (H(CCO)NH, HBHA(CO)NH, 15N-TOCSY) against the 13C-HSQC (offset `HSQC vs HN-strip 1H`; a warning from 0.02 ppm), and only then the 13C-HSQC against the
   expected shifts (S2CS) with the synced protons. A 13C-HSQC processed without the water / temperature referencing is about 0.035 ppm low in 1H, the size of the pairing
   tolerance: unsynced, the pairs below are chance. An offset equal to the water / temperature referencing (13C 2.70, 1H 0.035 ppm, same sign) is a known referencing
   difference: corrected and used, with a warning, never a reason to drop a spectrum (ICV68 lost both TOCSYs that way). The first note of the step is the calibration table.
2. **Stage A, HN pairs.** For residue i: the carbons of the C(CO)NH strip of i+1, the protons of the H(CCO)NH and HBHA(CO)NH strips of i+1 and of the 15N-TOCSY strip of i.
   A 13C-HSQC peak whose carbon is one of those carbons (0.35 ppm) **and** whose proton is one of those protons (0.03 ppm) is a C-H group of residue i: both dimensions, one
   residue. The residue's atoms go to its paired peaks by the expected shifts (one-to-one, an atom may stay out; |z| <= 3 in both dimensions):
   * HBHA(CO)NH shows HA and HB only: an HBHA(CO)NH proton goes to CA / CB atoms, a proton not on it to the atoms beyond CB (soft, cost 2.0: shifts can coincide);
   * a CH2 takes two peaks on its carbon when the residue has two paired peaks there; both protons on one peak (degenerate CH2) only when there is no second (cost 2.5).
   Residues are independent: residues with the same shifts (KKK, EEDA, their CA / CB / side-chain peaks on top of each other) may each pair the same peak. The shifts of
   each come from its own strips; the 13C-HSQC peak only pairs C with H. Status `shared`.
3. **13C TOCSY peaks (`tocsy_pick.py`).** The TOCSY spectra are read at every 13C-HSQC peak (calibration first, from the spectrum's diagonal); every strip maximum has a
   probability (mirror peak, at an HSQC shift, S/N, shape, crowding); peaks with P >= 0.7 are used, the list peaks no strip peak explains are added. Saved lists held a third of
   the strip peaks on several proteins.
   **Stage B, stairs (default).** From the anchors the residue's free carbons are walked (CA-CB-CG, CB-CG-CD; HA-HB-HG, HB-HG-HD): a beam search over the whole side chain, each
   step scored with the carbons within two bonds on both TOCSY spectra and both ways, by log-likelihood ratios with the chance measured per strip and the detection measured on
   the anchors; an unbroken stair is strong evidence, a carbon on no stair stays for stage C. The older stage B below (links) is the fallback for atoms the stairs leave.
   **HCCH-COSY (2026-11-28).** A COSY peak shows a one-bond neighbour only, so it is a stair step in itself: for two carbons one bond apart, the partner's proton on the
   other's COSY strip adds COSY_W = 2 x log(detection / chance) (detection measured on the anchors, chance per strip); a miss on a COSY strip with peaks costs the same
   way; two bonds apart the COSY gives no evidence. This comes on top of the TOCSY term (the COSY peaks are also merged into the HCCH-TOCSY list after aligning the
   diagonals), so a step the COSY confirms scores higher than one the TOCSY alone shows. ICV68-combined: confident 307 -> 314 of 397.
   **Stage B, links.** Atoms the HN strips did not show are looked for among the peaks linked by the CCH / HCCH-TOCSY to the residue's paired peaks (a partner carbon / proton
   of one strip at the place of the other, either way), by their expected shifts; a peak paired by another residue is taken only with a cost (1.0). Status `tocsy`.
4. **CH2 check by the TOCSY.** HBHA(CO)NH often shows one HB only, so stage A can put both protons of a CH2 on one peak. When another peak on the same carbon (1H within 3 sd,
   not used by the residue, not paired by another residue) is confirmed by the HCCH-TOCSY (the two protons on each other's strips, or the second proton on the strip of another
   group of the residue such as its CA), the proton that fits it better moves there. Without TOCSY confirmation the CH2 stays on one peak (degenerate as far as the data show).
5. **Stage C.** Residues without usable HN strips (difficult proteins, where the TOCSY carries the side chains) and atoms without links keep the v2 answer (prior + all
   channels + balance), with its status.

## Probabilities

* **Pf** (the shift is real): every spectrum that should show the atom, seen or missed, with the detection rates measured on the confident atoms and the chance of a match
  (`sidechain_v2.pf_of`). An atom expected in four spectra and seen in four is strong; seen in three of four, weaker. Shown as Pf, not as counts.
* **Pa** (the peak is this atom's): stage A / B: the chosen peak against the atom's other admissible peaks of the residue and "unassigned" (softmax of the costs; the CH2
  partner's peak is no rival, x / y are not told apart). Stage C: the v2 balance.
* p = min(Pf, Pa). An atom placed by its expected shift alone (status `prior`) is at most 0.5.

## Folded peaks

* A 13C-HSQC peak whose carbon one 13C-HSQC spectral width up or down (acquNs SW of the 13C axis) is a C(CO)NH carbon of a residue whose strips have its proton is that group
  folded in the HSQC (two spectra agree): used unfolded; the row keeps the observed carbon (`C_obs`) and says so (`folded`).
* CA / CB folded in a narrow window of the triple-resonance spectra, and 15N folded in the HSQC, are questions to the person (`folded.py`, yes / no); a yes on CA / CB is the
  start of the side chains of the next run.

## Output

As v2: per atom `pf`, `pa`, `p`, `evidence`, `status` (`hn`, `shared`, `tocsy`, v2 statuses for stage C), plus `stage` (A / B / C); the notes give the numbers placed per
stage and the calibration offsets.
