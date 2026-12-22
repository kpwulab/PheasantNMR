# autoNOE: how the NOE peaks are assigned, and how the structure calculation uses them

This page describes what the code does (`pheasant_nmr/autoassign/noesy.py`, `pheasant_nmr/autonoe/service.py`, `pheasant_nmr/structure/calc3d/`). The comparison with other programs at the end is
written from memory: **every statement about another method and every reference marked "to verify" must be checked against the original papers before it is quoted anywhere.**

## 1. Assignment of one NOE peak

Inputs: the NOESY peak tables (3D 15N- / 13C-NOESY-HSQC, 4D CN / CC / NN), the assigned atoms of the last SpinWeave run (shifts with a probability per atom, offsets of every spectrum)
or a shift table, and a template structure (or, in the structure calculation, the ensemble of the round before).

1. **Source.** The strip a peak lies on gives its source: the amide proton of an assigned 15N-HSQC root or the proton of an assigned CH group. A peak on two overlapping strips stays with both
   until one of them holds 80 % of the probability (`STRIP_SURE`).
2. **Candidates.** Every proton group (site: amide H, a CH, both protons of a CH2, a methyl) within 6.5 A of the source in the template (`R_CUT`; r^-6 sum distance of the groups).
3. **Likelihood of a candidate t:**

       L(t) = N(delta; mu_t, sigma_t) x p_det(r_st)        p_det(r) = 1 / (1 + exp((r - 5.0) / 0.45))

   - `mu_t`: the shift of t. An atom assigned by SpinWeave with probability p is a mixture: weight p on the assigned shift (sigma 0.03 ppm), 1 - p on the predicted one. An unassigned atom has
     the predicted shift (S2CS on the same structure, or the typical shifts), sigma at least 0.12 ppm. Every candidate says where its shift came from (assigned p >= 0.8, probable 0.5-0.8, predicted).
   - `p_det(r)`: the chance of seeing a contact at distance r (half of them at 5.0 A).
   - 4D NOESY: the heavy atom of the source and of the partner must agree too (the extra dimension); a candidate whose heavy atom has no shift gets a weight of 0.3.
4. **Probability:** `p(t | peak) = L(t) / (L_null + sum L)`. `L_null` (weight 0.05 spread over 8 ppm) is "no candidate explains this peak": a peak the template does not give
   (another conformation, an unassigned proton, an impurity or an artefact) is reported as *unexplained* instead of being forced onto a candidate.
5. **Reciprocity.** A contact s -> t that is also seen from t (a peak in the strip of t at the shift of s, within 0.05 ppm) is weighted x 3; if the strip of t exists and shows nothing there, x 0.5.
6. **Real or noise.** For strip-picked peaks the picker's probability that the peak is real (clipped to 0.02-0.98) is the prior of "real" against the noise level of the strip.
7. Diagonal peaks (indirect 1H = the strip's own proton; for 4D also the same heavy atom) are not NOEs.

Output per peak: the candidates with their probabilities, the best one, `p_null`, and the state (*assigned* when the best candidate has p >= 0.1, *unexplained* otherwise, *diagonal*,
*no strip*).

## 2. Use in the structure calculation (5a; 5b differs in the start)

1. **Rounds T1-T5** (Anchor, Backbone, Methyl, Side chains, Ambiguous): each round takes the peaks up to its tier (from the number of effective candidates, the probability and the kind of
   contact), restrains them with flat 1.8-6.0 A bounds, makes the conformers, and assigns all peaks again from the ensemble of that round (5a: from the template in T1; 5b: every conformer
   starts from a stretched chain).
2. **Intensity classes** (before Screen): K = I_rel x r^6 (I_rel = peak height / the diagonal of its strip; r from the template in 5a, from the last ensemble in 5b, which has no template), median per spectrum, then per (experiment, source type, partner type);
   each NOE gets strong / medium / weak / very weak with upper bounds 3.0 / 4.0 / 5.5 / 6.0 A; a peak on overlapping strips gets 1.8-6.0 A.
3. **Ambiguity** is kept as one restraint: an undecided peak on two overlapping strips (and its partners) is restrained as the r^-6 sum over all proton pairs of the union.
4. **A / Screen**: all NOEs, then three checks per NOE: (1) violated by > 0.5 A in at least 30 % of the conformers of A, (2) hold-out: in 5 folds, the NOEs of one fold are released
   and the structure made without them still violates them in half of its conformers, (3) re-assignment of the peak from the A ensemble gives another partner (or p < 0.3 for the old one).
   Two flags of three: the NOE is left out of B (still evaluated). The torsion windows and H-bonds get the same three checks.
5. **B / Clean**: the conformers without the flagged NOEs; **W**: the 20 lowest refined in explicit water (OpenMM, OPC, 20 ps, restraints at full strength).
6. **Stereospecific swap** (built, OFF: the validations failed; described for the record): CH2 / Gly CA pairs with two shifts and Val / Leu methyl pairs are restrained with both members in T1-T2, checked after
   T2-T5 (distance as named minus swapped, summed over the pair's NOEs, per conformer; >= 90 % of the conformers and >= 0.5 A) and fixed after Screen. autoNOE then chooses the partners
   of a Val / Leu methyl with the r^-6 sum of both methyls (``stereo_free``), so the candidates do not depend on the 1 / 2 names. The side-chain assignment changes only when the user
   confirms (structure page).
7. **5c** (Xplor-NIH) uses the same assignment (all NOEs from the template at once) with exclusion cycles instead of the rounds; see the manual, section 2x.

## 3. Comparison with other methods (TO VERIFY: written from memory, check every line against the papers)

| | start | how a candidate is scored | ambiguity | how wrong NOEs are removed |
|---|---|---|---|---|
| **autoNOE (5a)** | template; then the ensemble of the round before | shift agreement (SpinWeave per-atom probability; predicted shifts for unassigned atoms) x detection probability, against a null; reciprocity; picker probability | r^-6 sum restraint for undecided overlapping strips | Screen: violation + hold-out + re-assignment, 2 of 3 |
| CYANA / CANDID (Herrmann, Güntert, Wüthrich 2002, to verify) | no template; preliminary structures from the second cycle | shift tolerance; network anchoring (support from other NOEs) | ambiguous restraints; constraint combination | violation analysis per cycle |
| ARIA (Nilges and co-workers; ARIA 2: Rieping et al. 2007, to verify) | no template | contribution of each candidate in the current structures | partial assignment (candidates above a contribution cut-off) | violation analysis; spin-diffusion correction; final water refinement |
| PASD (Xplor-NIH; Kuszewski, Clore et al. 2004, to verify) | no template | probabilistic assignment, built to tolerate many wrong peaks | several independent passes | probability updates |
| AutoStructure / ASDP (Montelione group, to verify) | secondary structure, symmetry of peaks | interproton distance network | ambiguous restraints | RPF scores |
| ARTINA (Klukowski, Riek, Güntert 2022, to verify) | spectra only | deep-learning peak picking + FLYA assignment + CYANA | as CYANA | as CYANA |

What autoNOE does in its own way (a description, not a claim that it is better): the candidate score uses SpinWeave's probability of every atom and fills unassigned atoms with
S2CS shifts instead of a fixed tolerance window; a peak the template cannot explain is reported (null) instead of assigned; Screen uses hold-out folds (cross-validation) next to
violations; 4D heavy atoms and the picker's probability enter the same score.

## 4. Limits

- 5a depends on its template: a run whose first round does not fold (for example a stretched-chain start with the anchors only) assigns the later rounds from a wrong ensemble.
- Network anchoring is limited to reciprocity; there is no constraint combination and no spin-diffusion correction.
- The intensity classes can be too tight for a correct assignment (a strong class at 3.0 A for a contact of 4-6 A); Screen then removes or flags it.
- A second, independent assignment (an AI model) agreeing with autoNOE does not make an NOE right: such agreement must not exempt an NOE from Screen (research note, ICV68, 2026-11-24).
