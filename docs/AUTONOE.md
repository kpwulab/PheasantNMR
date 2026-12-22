# autoNOE: NOESY assignment guided by a template structure

The **auto NOE & Structure** tab (button *Run autoNOE*; the structure calculation below it is `docs/STRUCTURE3D.md`) assigns the peaks of the NOESY experiments (15N-NOESY-HSQC and 13C-NOESY-HSQC). The **template structure is required**: the NOE peaks are guessed from what the structure allows. The engine is `pheasant_nmr/autoassign/noesy.py` (+ `template.py`); the tab's service is `pheasant_nmr/autonoe/`. **SpinWeave calls the same engine in the background** when a NOESY table is ticked and a structure is given as the source of the expected shifts; the result is the same as with *Run autoNOE* (`<project>/PheasantNMR/autonoe.json`) and SpinWeave shows its numbers (*NOESY completeness*).

## Two ways to use it

1. **Inherit SpinWeave**: the assigned atoms (amide N, H; CH groups), the offsets of every spectrum and the sequence of the last SpinWeave run.
2. **Its own table of assigned shifts**: NEF, BMRB NMR-STAR, a Sparky / Poky resonance list or a CSV (`resnum, resname, atom, shift`), with the sequence. The offsets of the NOESY spectra against the table are **estimated from the strips** (15N and 1H of the amide strips on the amide N, H of the table; 13C and 1H of the 13C strips on the CH groups); a table that does not fit the spectrum is reported.

## The method

* **Template** (`template.py`): the protons of a PDB / mmCIF file in *sites* (the amide H, HA, the two protons of a CH2 or the three of a methyl as one site, an aromatic H); **the hydrogens are built when the file has none** (the amide H opposite the bisector of its neighbours, sp3 CH, CH2, methyl and aromatic geometry; they agree with the hydrogens of an NMR model within 0.1 Å for every site of ubiquitin) and **used from the file when it has them**. The effective distance of two sites is `(sum over the proton pairs of <r^-6>)^(-1/6)`, averaged over all the models of the file. The sequence of the assignment is the reference: the structure may lack (or have more) residues at the ends (identical overlap required).
* **Strip and partner**: the strip of a peak says where it comes from (the assigned amide of an HSQC root, or the CH group); its indirect 1H shift says where it goes. Candidates are the sites of the structure within 6.5 Å (adjustable) of the source.
* **Shifts of the candidates**: the **assigned** shift where the proton is assigned (sharp, 0.03 ppm), else the **predicted** shift (the S2CS prediction of the same structure, or the typical shifts; wide).
* **Probability**: `L(t) = N(delta; mu_t, sigma_t) x p_det(r)` with `p_det(r) = 1 / (1 + exp((r - 5 Å) / 0.45))`, against all the other candidates and against "none of them" (`null_weight / 8 ppm`, weight 0.05). The numbers 5 Å, 0.45, 0.05 are set by hand, not fitted.
* **Reciprocity**: a contact s -> t that is seen from t as well (a peak at the shift of s in a strip of t) counts x3; if the strip of t exists and shows nothing there, x0.5 (both experiments are looked at).
* **Not counted**: diagonal peaks (the indirect shift equals the proton of the strip); peaks on **no assigned strip** (ridges, noise, side-chain NH2, unassigned strips: reported as a number).

## The numbers

*NOESY completeness* = the peaks on an assigned strip whose best partner has p >= 10 % (of the peaks on a strip, diagonal excluded); *success rate* = p >= 80 %; *not explained by the template* (a real peak that the structure does not give: another conformation, an unassigned proton, an artefact); *on no assigned strip*; the contacts by range (intra / sequential / medium / long). Lists: the peaks not explained, and the **close contacts (< 3.5 Å, amide proton to an assigned proton) that no peak shows**: a check of the template.

**A self-check that needs no answer key**: the heights of the assigned peaks (p >= 0.8) against the distance of their assignment, each height relative to the median of its strip (Spearman of log height with -log r; an NOE falls as r^-6). It is shown per experiment and a value below 0.2 gives a warning.

## Checked on ubiquitin (the lab's NUS data; 2534 NOE peaks)

* 15N-NOESY: 556 peaks on assigned strips, **517 assigned (93 %), 307 at p >= 0.8**, 39 not explained; the height-distance self-check **+0.55** (p = 8e-25, n = 299). 455 peaks are on no assigned strip: 355 are not near any HSQC peak, 216 of those are on the 1H of a root with another 15N (t1 ridges) and have one fifth of the median height: noise, as expected.
* 13C-NOESY: 639 peaks, 589 assigned (92 %), 252 at p >= 0.8; **the self-check is +0.10: the heights of this experiment do not follow the distances** (also not for the cleanest subsets), so these assignments are candidates with less weight than the 15N ones (the tab says so). Cause not known (mixing time, spin diffusion, how the heights are measured).
* The structure without its hydrogens (built) gives the same decision for 100 % of the peaks as the structure with the hydrogens of the NMR model (the model's hydrogens are idealised, so this tests the code path, not the geometry). Standalone from a shift table made from the SpinWeave result, the estimated offsets are those of SpinWeave (15N, 1H within 0.002 ppm) and 97 % of the best partners are the same.
* **No answer key**: there is no assigned NOESY of this sample to compare with. The numbers above are internal consistency, not accuracy.

## Limits

Stereo-specific assignment of a CH2 / methyl pair and of Leu / Val methyls is not made (a site is a group); exchangeable protons other than the amide proton of the chain (side-chain NH2, NH3+, OH) are not sites; peak heights are not used in the score (only in the self-check); spin diffusion is not modelled; one template (an ensemble is averaged); a peak with two equally good partners gets p about 0.5 for each (both are listed); the 5 Å / 0.45 / 0.05 numbers are not tuned.

## Overlapping strips

Every peak records the other assigned strips within the acceptance radius at its position (`overlap`: other amide roots for the 15N-NOESY, other CH groups, not the same carbon, for the 13C-NOESY; `writeback.Assigned.roots_within` / `groups_within`). The structure calculation gives such a peak 1.8-6.0 A (class *overlap*) and does not use it to calibrate the intensity classes: one volume, more than one strip. Which strip the peak belongs to is decided in the assignment: the candidates of all the overlapping strips compete; with 80 % or more of the probability on one strip the peak goes to that strip (`strip_p`; the label follows), otherwise the best partner of the second strip is kept in `alt` and the structure calculation uses one ambiguous restraint (r^-6 sum over both strips and both partners). Ubiquitin: 1 overlapping amide pair (G10 / T22), 31 overlapping CH-group pairs.

## Shifts with their probability; explained / unused / noise

An assigned proton shift with probability p is a mixture: weight p on the assigned shift (sharp), 1 - p on the predicted one (wide), since the assignment may be wrong. Every candidate says where its shift came from (`src`: assigned p >= 0.8, probable 0.5-0.8, predicted); the NOE table of a structure run has `strip_src` / `partner_src`. Per experiment the peaks are **explained** (a partner from the template, p >= 0.1, or a diagonal peak), **unused** (on an assigned strip without a partner, or on an unassigned 15N- / 13C-HSQC peak of the SpinWeave run) and **noise** (on no HSQC peak; not told apart with a shift table as the source).

## Writing back

*Write the partner atoms into the peak tables*: every assigned peak (p >= *min p*) gets the label of its strip and partner (`K16HA-T17N-T17H`: the HA of K16 seen in the strip of T17; a group of protons `HB*`), `source = "autonoe"`, the probability, the distance and the next candidates (`alternatives`). Existing assignments of another source are kept (*preserve*) or replaced; the table before is copied to `<job>/PheasantNMR/before-autonoe/`.
