# Structural quality: the quality of a model or an NMR ensemble

The tab **Structural quality** (next to *auto NOE & Structure*) analyses a model or an ensemble of models: the final ensemble of a calculation (Water, or Clean when Water was switched off; every step of a run can be chosen) or any PDB / mmCIF file.
Code: `pheasant_nmr/quality/` (the analysis), `quality/service.py` (the tab's server side); endpoints `/api/quality/*`; tests `tests/test_quality.py`.

## Where the analysis comes from
It is **ifacekit** (https://github.com/kpwulab/ifacekit, MIT, the same author; ifacekit 0.7.6 plus the unreleased NMR ensemble code of 2026-11-13), copied into the package: `core`, `contacts`, `model`, `geometry`, `rama`, `rotamer`, `hbonds`, `hydrogens`, `flips`, `rings`, `sasa`,
`waters`, `chem`, `attach`, `ensemble`, `ensemblereport`, `htmlreport`, `qualityreport`, `ramaplot`, `rotamerhtml`, `banner`, `about`, with its data (`data/rama_ifacekit.npz`, `data/rotamer_ifacekit.npz`: the Ramachandran grids and the rotamer reference built from
high-resolution X-ray entries). Nothing was changed in the code. How everything is calculated, how it was compared with MolProbity (293 X-ray structures) and its limits: the design document of ifacekit (sections 5.9 to 5.13). It needs `gemmi` (`pip install gemmi`, 0.6.5 or newer), numpy and scipy;
without gemmi the tab says so. If ifacekit changes, copy the files again (the folder has no change of its own).

## The page, from top to bottom
The fact boxes (mean, standard deviation, minimum and maximum over the models); then the **figures**: the **Ramachandran plots** (all models or one model of your choice, two plots wide, one plot for each residue class of ifacekit's reference: general, glycine, Ile / Val, pre-Pro, trans-Pro, cis-Pro; the contours favored solid and allowed dashed, the points blue = favored, orange = allowed, red = outlier), the **restraints per residue** (up: the NOEs used, counted at both residues i and j, by range, ticks of 10; **down, in red: the NOEs that are violated, scale fixed to 10 with room of its own below the zero line (ticks -5 and -10)**), the **contact map** and the **spread of the ensemble per residue**; then the **tables**: the restraints, the models, the Ramachandran outliers (residue, class, in how many models and which model numbers, median phi / psi), the violated NOEs, and the **clashes of all models** (model number, heavy-atom contacts that are unfavorable or borderline, clashes with hydrogens added, atoms, distance, overlap; filter by kind or model, CSV). Every figure and table has **PNG** and **PDF** buttons.

## The 3D view and what you can click
A **Mol\*** viewer (MolViewSpec of Mol\* 5.0.0, the same as ifacekit) is a **floating window**: it opens at the lower right when the analysis is done, you **drag it by its title bar**, resize it at its lower right corner, make it big or small with *big*, close it with the cross and open it again with the button *3D view (Mol\*)* above the figures; its place and size are remembered in the browser and it follows the tab (hidden when you leave the tab). It shows the ensemble (model 1 solid, the others transparent) or the single model chosen at the Ramachandran plots. Clicking in a figure shows the object in the viewer:
* a **point of a Ramachandran plot**: a card in the colour of the point (residue, class, region, phi / psi, in how many of the models the residue is an outlier, which models) and the residue in Mol\*;
* a **dot of the contact map**: a card in the colour of the dot (blue NOE satisfied, red NOE violated, grey ring NOE left out, black H-bond, grey square structure contact) with limit and class, median and range of the distance, the violations, the template distance, p, candidates, tier and the Screen flags (NOE), the H...O and N...O distances (H-bond) or the share of the models and the median CB distance (contact); Mol\* shows the two residues and, for an NOE or an H-bond, a dashed line between the two groups.
Mol\* itself (4.7 MB) is not part of the program: the page uses a local copy when there is one (`$PHEASANT_MOLSTAR`, `~/.pheasant/molstar/` or `pheasant_nmr/assets/molstar/`, the files `molstar.js` and `molstar.css`; ifacekit's portal has them in `server/static/molstar/`) and otherwise loads it from the jsDelivr CDN (needs the internet). Without either the viewer says so and everything else works.

## What it gives
Per model and as mean, standard deviation, minimum and maximum over the models:
* **Ramachandran**: favored, allowed, outliers (%), and the plot in the full report;
* **rotamers**: favored and outliers (%);
* **geometry**: RMSZ of the bond lengths and bond angles (against the ideal values of the residues), outliers;
* **clashes**: the heavy-atom contacts with a verdict (unfavorable = overlap or an impossibly short polar contact, borderline), and, when the check box is on, the **clashes with hydrogens added** (ifacekit places the hydrogens itself: 0.4 A overlap, Probe radii; clashscore per 1000 atoms);
* **flips** of Asn, Gln and His that would improve the contacts (a hint, not a decision).
Colours of the numbers (green / orange / red) follow guide values (`quality/service.py`, `LIMITS`; Ramachandran favored >= 97 / 90 %, outliers <= 0.5 / 2 %, rotamer outliers <= 2 / 5 %, RMSZ <= 1.0 / 1.5, clashscore <= 5 / 15): they come from X-ray structures and are a guide for an NMR ensemble, not a verdict.
**Spread per residue** (a mean line with bands): the models are superposed on their mean (CA of all residues, iterated); for every residue the deviation of its backbone atoms (N, CA, C, O) from their mean positions is taken in every model; the line is the mean over the models, the dark band mean \u00b1 1 SD, the light band the range (minimum to maximum) of the models, and the dashed line the RMSD over the models.
**Interaction network** (in the JSON result, not drawn on the page since 2026-11-13): the residue pairs with a **hydrogen bond** (ifacekit's geometry test without hydrogens), a **salt bridge** or a **hydrophobic contact** inside the chain and the share of the models that have it.
Downloads: the **full ifacekit report** (HTML, the first 20 models, with the Ramachandran and rotamer plots and the problem tables), the table of the models (CSV) and the whole result (JSON). Everything is saved in `<project>/PheasantNMR/quality/q-YYYYMMDD-HHMMSS/` and listed as *Earlier analyses*.

## The restraints of the run against the ensemble (for the ensembles of *auto NOE & Structure*)
When the ensemble is one of a run of the project, the tab also reads the restraints of that run (`quality/restraints.py`; the NOE table of the step: `R1` ... `R5` for the rounds, `FINAL/noe_table.csv` for Screen, Clean and Water; `restraints/hbond.upl` and `torsion.aco` for Screen, Clean and Water) and
checks them against the models of the file (hydrogens are in the files; an NOE is the r^-6 sum over the proton pairs of its two groups, as in the calculation):
* **Counts** (one table): the NOEs used, by experiment (15N, 13C), by intensity class (strong, medium, weak, very weak), and by sequence separation **|i-j| = 0 (intra-residue), 1 (sequential), 2 to 4 (medium range) and >= 5 (long range)**, the number violated (more than 0.5 A over the upper limit in at least N % of the models; 30 % by default), the NOEs that Screen left out of Clean and Water (not restrained, still evaluated: how many of them the ensemble violates, which is the check that the removal was right), **the H-bonds (by |i-j|) and the phi / psi windows of the final restraints** in the same table, with how many are violated, and a line with the number of NOEs per model that are more than 0.5 A (and more than 0.3 A) over their limit.
* **Restraints per residue**: stacked bars of the NOEs used at each residue (both ends counted, by range) and, downwards in red, the number of NOEs that are violated at that residue.
* **NOE pattern** (`quality/noepattern.py`): the classic connectivity plot of the NOEs used - dNN, dαN, dβN (i, i+1), dNN, dαN (i, i+2), dαN, dαβ (i, i+3), dαN (i, i+4); the bar
  weight is the intensity class of the calibration, not a measured strength, so the plot is a reference and a flag, not a primary tool. Below it four tracks:
  the NOE pattern (helix: a chain of >= 3 helical NOEs - dαN (i, i+3), dαβ (i, i+3), dαN (i, i+4) - starting at most 2 residues apart and covering >= 6 residues, so one
  i, i+3 with a few i, i+2 in a beta turn is no helix; turn: >= 2 medium-range NOEs over the residue outside a helix, with helix / strand residues within 3 on both
  sides, so the chain ends stay loop; strand: no medium-range NOE spans it and it has a long-range backbone NOE or a dαN (i, i+1) stronger than its dNN), CNNShift
  (the shifts), the phi / psi of the models, and **all agree** (the helix / strand residues where the three agree). A residue where they disagree (helix against
  strand) is marked.
* **Click a residue** in the 3D view, in the restraints per residue or in the NOE pattern: its NOEs are drawn in Mol* (blue satisfied, red violated, the protons as small balls,
  the partner residues labelled; one model, zoomed) and listed (partner, groups, |i-j|, class, limit, median distance, share of models violated).
* **Contact map**: the NOEs used in the upper right (blue; red when violated; the NOEs left out as grey rings on request; hover for the details), the contacts of the ensemble (CB, CA for Gly, closer than 8 A in half of the models) and the H-bonds (black) in the lower left.
* **Violations**: every NOE that the ensemble violates, largest first: the residues and groups, experiment, |i-j|, limit and class, median and maximum distance in the models, how far over the limit, in what share of the models, the distance of the pair in the template, the assignment probability, the number of candidates, the tier, and the three checks of Screen (violation, hold-out, re-assignment) that flagged it; a summary line says what the violated NOEs are (range, experiment, how many ambiguous, how many flagged but kept). H-bonds and torsion windows that are violated are listed under the table.
On the ubiquitin run of 2026-11-12 (50 ps, standard size, Water): of 1538 NOEs used 40 (2.6 %) are violated in 30 % of the 20 models (Clean: 29), and 363 of the 366 NOEs that Screen took out are violated.
The rounds (Anchor ... Ambiguous) have only their NOE tables: their H-bonds and torsion windows were not kept.

## Why a few NOEs are violated in Clean and Water, and what a stronger restraint costs
The numbers of the page agree with the run's own (ubiquitin, 2026-11-12, 50 ps, standard size): in Clean 1.5 % of the NOE-model pairs are more than 0.5 A over their limit (the run reports 1.6 % for its 50 conformers), 29 of 1538 NOEs in at least 30 % of the models, about 23 NOEs per model, the largest violation 1.1 A.
The reason is the weight of the restraints: the calculation ends with a force constant of 5000 kJ/mol/nm2 (about 12 kcal/mol/A2, a quarter of the 50 kcal/mol/A2 that Xplor-NIH commonly uses) and the potential is linear beyond 0.5 A, so a restraint that disagrees with the force field or with another restraint is left a little over its limit.
A restrained minimisation of the 20 Clean conformers with stronger restraints (same restraints, torsions and H-bonds; tested 2026-11-13, one run):

| final restraint | NOEs over limit by more than 0.5 A (per model) | more than 0.3 A | TM to 1UBQ / CA RMSD | Ramachandran favored | rotamer outliers | clashscore with H | angle RMSZ |
|---|---|---|---|---|---|---|---|
| as in the run (5000) | 22.9 | 106 | 0.902 / 0.99 | 95.1 % | 4.6 % | 1.9 | 1.12 |
| 20000 | 0 | 19 | 0.891 / 1.05 | 94.7 % | 6.1 % | 8.8 | 1.35 |
| 50000, linear beyond 2 A | 0 | 0 | 0.883 / 1.09 | 93.3 % | 8.2 % | 22.7 | 1.51 |

So the violations can be removed, at the price of clashes and strain: the moderate weight is a choice for good geometry, not an error of the analysis. A final tightening step with a larger force constant was considered and **not wanted** (author, 2026-11-13): the calculation keeps 5000.

## Figures and tables as PNG and PDF
Every figure of the restraint part (restraints per residue, contact map), the spread per residue and the tables (restraints, violations: the first 70 rows) have **PNG** and **PDF** links: PNG at 300 dpi (the resolution is written into the file; contact map 6.5 x 6.5 inch at 96 css px per inch = 1938 x 1938 pixels), PDF a single page with the same 300 dpi image. The list of the violated NOEs is also saved as CSV (all rows). The figures are drawn with white background.

## RDC
RDCs have a tab of their own (*RDC*, after this tab): `docs/RDC.md`.

## Files that Pheasant NMR writes for it
The ensembles of *auto NOE & Structure* have the force-field names (HID, CYX ...) and `MODEL` lines that gemmi does not accept; the tab converts them in a copy (`input.pdb`; `MODEL` numbers in the PDB columns, standard residue names, no REMARK lines). The PDB files of the calculation are written with
`MODEL` numbers in the PDB columns  as well.

## Limits
* The reference grids and the clash rules are for proteins at high resolution; an NMR ensemble from Cartesian MD with implicit solvent has no density, so Ramachandran and rotamer scores say how ordinary the conformations are, not how right.
* One chain per analysis (the first protein chain, or the one typed); ligands, waters and nucleic acids are not part of the NMR calculation.
* The ensemble from one calculation is made of the lowest-energy conformers: it is tight, and the spread per residue is a measure of the restraints, not of the real mobility.
