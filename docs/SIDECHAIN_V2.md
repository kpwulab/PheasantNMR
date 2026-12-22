# Side-chain assignment v2: HN first, Pf / Pa

Agreed with the author on 2026-11-20. Replaces the scoring of `autoassign/sidechain13c.run` (v1, kept as the option `sidechain_method = "v1"` for comparison);
the preparation (offsets of the 13C axes, the CH-group catalogue, the TOCSY partners) is shared.

## Why

v1 gives every aliphatic CH atom one 13C-HSQC group (one-to-one, S2CS prior), the residue's own 15N-edited data only as a bonus, and p = a softmax over all groups.
With a 13C-HSQC list of 884 aliphatic peaks for about 400 CH atoms (ICV84) every predicted position has several candidates, p is split, and only 23 % of the atoms beyond
CB reach p >= 0.8 although C(CO)NH, H(CCO)NH and the 15N-TOCSY show most of them on the residue's own amide strip. HCCH- / CCH-TOCSY alone are too crowded to start from
(ARTINA and I-PINE do little with them either).

## Order (the author's rule)

1. **HN-based.** For residue r: carbons of the C(CO)NH strip of r+1, protons of the H(CCO)NH / HBHA(CO)NH strip of r+1 and of the 15N-TOCSY strip of r (all residue-specific:
   a strip holds 5-15 values, so a match by chance is unlikely). They are paired through the 13C-HSQC groups and named by the S2CS prior and the topology.
2. **Confirmed in the CCH / HCCH-TOCSY**: the TOCSY strip of a group is only checked at the places of the other groups of the same residue (no search in the crowd).
3. **Dug out of the TOCSY**: atoms with no HN evidence (the residue before a Pro, ends of long side chains, weak C(CO)NH) by walking the TOCSY from the groups of the residue
   already placed (repeated passes).
4. **NOESY** (later step): shifts seen only in the NOESY, status `noesy-only` (intensity, several strips, the symmetry peak in the 13C-NOESY, the structure); a shift absent from all
   side-chain spectra is a warning, not a reason to drop it.

## Two probabilities per atom

* **Pf (peak found)**: the shift is real (the atom has a signal at this value). Prior pi0 = the share of the 13C-HSQC groups that the atoms can explain (expected CH positions /
  groups; a noisy list gets a lower prior), then for every spectrum k that should show the atom a likelihood ratio: d_k / q_k when a peak is there, (1 - d_k) / (1 - q_k) when not.
  d_k = the detection rate of that spectrum for that class of atom (CA / CB, HA / HB, beyond), learned from the confident atoms of the same run (two passes, (hits + 1) / (n + 2));
  q_k = the chance of a peak there by accident (the number of values in the strip or the TOCSY strip x the window / the range). Seen in one specific spectrum only can still
  give a high Pf ("assigned in A, not in B" is normal).
* **Pa (peak accepted)**: given that the shift is real, it is this atom's (not another atom's). The scores (prior + evidence) of all atoms against all groups are balanced so that a
  group is not given twice (Sinkhorn-like, with a 'no group' option per atom); the two protons of a CH2 (x / y) may share a group (one peak), and two atoms that each have their own
  HN evidence on the same group may share it too (**shared**: an overlap, both keep a high Pa; the peak gets both labels at the writeback).
* **Ambiguity set**: when no atom takes a group with Pa >= 0.8 but two or three together hold >= 0.8 of it, the shift is reported once with its candidate atoms
  (NMR-STAR ambiguity code 4 within a residue, 5 between residues, `Ambiguity_set_ID`).
* `p` (kept for every consumer) = min(Pf, Pa): p >= 0.8 is **confident**, p >= 0.5 **probable** (the thresholds used so far keep their meaning); **assigned** = Pf >= 0.5 and
  (Pa >= 0.1 or in an ambiguity set); below Pf 0.5 **tentative**.
* Every atom carries its **evidence** (the spectra that show it) and a **status**: `hn` (residue-specific evidence), `tocsy` (only TOCSY links), `shared`, `ambiguous`, `prior`
  (only the 13C-HSQC and the prediction), later `noesy-only`.

## NOE evidence from a structure (option `sidechain_noe`, added 2026-11-20 night)

After the spectra passes, with a structure (the one given as the source of the expected shifts; a structure calculation is not borrowed) and the 13C- / 15N-NOESY:

* **known protons**: the amides of the backbone assignment (p >= 0.9) and the side-chain groups confident without the NOE (p >= 0.8);
* for an atom (residue, carbon) and a CH group g: **forward**, the 13C-NOESY strip of g shows the 1H of the known protons within 5.5 A of the atom's protons in the structure; **reverse**, the strips of those protons show the 1H of g;
* each expected NOE counts by distance class (< 3, < 4, < 5, < 5.5 A) as log(r / q) when seen and log((1 - r) / (1 - q)) when not, r = the detection rate of the class measured on the confident atoms, q = the chance of a match from the number of values on the strip; an empty strip (nothing picked) and a partner at the group's own 1H (diagonal) give no information;
* the partner 1H axes (13C-NOESY, 15N-NOESY) and the amide 1H are first put on the 1H scale of the 13C-HSQC groups (median of the deviations of close confident pairs, >= 10 pairs);
* the sum is added to the score (Pa); clipped to -3 / +6 it is added to Pf; a sum >= 3 counts as residue-specific (sharing), >= 2 names `noe` in the evidence; an atom placed by it alone has status `noe`;
* two rounds: the second uses the known protons after the first.

Circularity: the structure decides between groups only through the NOESY; the detection rates come from atoms that were confident without it. A predicted structure is used as given; where the template is wrong, the evidence is wrong too, so a later structure calculation checks the result.

### 4D NOESY channel (option `sidechain_4d`, 2026-11-21)

With saved 4D peak tables in the project (CN: 13C-H source, amide detected; CC: 13C-H source and detected), every atom / group pair gets a further term:
* the partners of a group = the detected groups of the 4D peaks whose source is that group (the amides of the backbone assignment for CN, the CH groups for CC; either way for CC);
* each known neighbour of the atom in the structure counts by distance class: seen among the partners, log(r / q); not seen, log((1 - r) / (1 - q)); r measured on the confident atoms, q = the share of the amides (CN) or groups (CC) that are partners of that group;
* a group without any 4D peak gives no information;
* the offsets between the 4D and the groups / amides are measured first (coarse grid, then fine).

### Logic fixes

* C(CO)NH carbons are matched to the residue's carbons without the values of carbons fixed already (CA / CB), with an "unmatched" option, and not fixed when two carbons fit a value about equally (`sidechain13c.match_cconh`).
* A collapsed CH2 (both protons on one peak) takes a second HSQC peak on its carbon when that peak is held only by prior-only guesses (groups added from diagonals do not count).
* Atoms placed by the expected shift alone (status `prior`) have p <= 0.5.

## One rule for the whole program (to follow this module)

* One place for the thresholds (`confident_p = 0.8`, `probable_p = 0.5`, `assigned` as above), read by SpinWeave, the summary, autoNOE / structure, the writeback and the deposition.
* SpinWeave shows three numbers: confident / probable / assigned; the summary bars have the same three shades.
* autoNOE and the structure use a shift with a sigma that grows as p falls; a partner from the prediction is marked `predicted` in the NOE table; Table 1 counts NOEs by the
  status of their atoms.
* Deposition: every assigned atom (Pf >= 0.5) with `Assign_fig_of_merit` = Pf x Pa and the ambiguity code of its status; shifts of atoms that the structure used but SpinWeave did
  not assign are added from the NOE peaks (median of the peaks, consistency checked; marked `from NOESY`); the restraints as the structure used them.

## Checks

ICV84 and ubiquitin (copies): v1 against v2 counts per class (confident / probable / assigned, CA / CB, HA / HB, beyond), the v1 atoms with p >= 0.9 and both supports kept by v2,
the TOCSY consistency of the confident atoms. There is no full side-chain answer key on this machine (POKY saves only with the author's permission).
