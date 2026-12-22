# auto NOE & Structure: calculate the structure (NMR "molecular replacement")

A structure from NOESY peaks and a **template** (a homolog, a known or a predicted structure). The template guesses the NOE assignments (the autoNOE engine), the structure is calculated in rounds, and what the NOEs and the
template agree on is kept. Code: `pheasant_nmr/structure/calc3d/`; page: the *auto NOE & Structure* tab (top level) is one page: the inputs (assigned atoms, NOESY tables, template), the button *Run autoNOE* (guess the NOESY assignment only) and, below it, *5. Structure* with the button *Calculate structure* (this document; it uses the same inputs and assigns again in every round). CNNShift and S2CS are top-level tabs of their own; endpoints `/api/structure/calc3d/*`; tests `tests/test_structure_calc3d.py`. Written 2026-11-11 from the ubiquitin work in
`/path/to/software` (`ub/v4`).

## Two ways to calculate: 5a and 5b
The part *5. Structure* of the page has two modes (setup option `mode`; the worker option `start`):
* **5a. Template-based refinement** (the method of this document): the coordinates of the template are the start of every round, torsion angles and H-bonds come from the template and / or CNNShift, and every round assigns the NOEs again from the ensemble of the round before.
* **5b. Ab initio folding and refinement** (experimental): the template only proposes the NOE candidates. **Every conformer starts from a stretched chain** (all phi / psi in the extended region with a random jitter of 25 degrees, generic rotamers: three staggered chi positions with fixed weights and a random ring plane, no library; `calc3d/build.py`), so no coordinate, torsion angle, side-chain chi or contact of the template is used. Torsion windows come from **CNNShift** alone (no CNNShift result: no torsion angles); **H-bonds** are added only when the secondary structure of the lowest-energy conformer (DSSP) agrees with the template's in at least 75 % of the template's helix / strand residues (usually after the first or second round; then the template H-bonds between residues that are regular in both); the first phase of the annealing is at **1000 K**; the NOE candidates of every round come from the template (the ensemble does not correct the assignment: see the limit below); the calibration of the intensities of Screen uses the ensemble of the last round; a conformer that diverges (NaN) is made again from another stretched chain. A GPU is required. The length per conformer is **200 ps** (default), **700 ps** (longer; the 5a GPU protocol, untested in 5b), **50 ps** (faster) or **20 ps** (fastest, untested): ubiquitin, standard size, true template, Clean TM 0.94 / CA RMSD 0.76 A (200 ps, seed 0) against 0.93 / 0.83 A (50 ps, seed 0), about 50 and 15 minutes on one GPU.
Results on ubiquitin (1UBQ as the template, TM and RMSD to 1UBQ, Clean): 6 seeds at 200 ps, **TM 0.943 +- 0.008, CA RMSD 0.73 A** (spread of the ensemble 0.26-0.44 A); with a template that was moved by a smooth field (CA RMSD 3.1 A) 7 seeds gave TM 0.68-0.80, RMSD 2.0-2.75 A, spread 1.2-1.5 A.
**The reference is critical**: the NOE candidates, and with them the assignment, stay with the template in 5b; a wrong template is not repaired (5a repairs a poorly fitting template because the ensemble re-assigns, but it also starts from it). Experimental: one protein, one laboratory; the results of the 50 ps protocol are one seed.

## What the user gives
1. **Template structure** (PDB / mmCIF; first chain, or the chain typed). Hydrogens are built (PDBFixer); an NMR ensemble is used as its first model.
2. **Assigned atoms** (protons, carbons): the last SpinWeave result of the project, or a shift table (NEF, NMR-STAR, Sparky / Poky list, CSV) and the sequence.
3. **NOESY spectra** (15N- and / or 13C-NOESY-HSQC; the ticked tables of the page). *NOESY peaks* is three buttons (the chosen one coloured; none chosen = autoPilot): **Saved peaks** (the peak tables saved in the jobs), **autoPilot** (Pheasant NMR picks the processed 3D cube `<job>/PheasantNMR/*-3D-*.ucsf` as autoPilot does: autopick, CLIP with the contrast set by HSQC-root decoys at FDR 10 %, docs/CLIP_DECOY.md) and **Weak signals included** (the same at FDR 20 %: more real weak NOEs and more false ones). The picks go to the run folder; the project's tables are not changed. The fixed depths of earlier versions (strong / standard / weak / very weak: a threshold and a contrast, no HSQC roots, no error estimate) are no longer offered: on R4-pH3 'standard' gave 8-10x the autoPilot peaks, about 80 % of them on no HSQC peak (author 2026-11-27: provide only reliable NOEs).
   An **SM-NOESY** (simultaneous 13C / 15N NOESY-HSQC, Bruker noesyhsqcgpsismsp3d) is one cube with both heavy atoms in the same dimension (13C with in10, 15N with in30). Process the job as usual (keep the whole detected 1H window: no extract that cuts the amide or the aliphatic side; a warning says so). When its cube is saved, Pheasant NMR makes two jobs next to it: `<job>C`, the 13C part (detected 1H <= 5.8 ppm, 13C axis; 13C-NOESY-HSQC) and `<job>N`, the 15N part (1H >= 5.5 ppm, the 15N axis from O3 and SW = 1 / in30; the sign turned, since the 15N signals come negative in this sequence; 15N-NOESY-HSQC). The whole cube itself is not a NOESY table; tick `<job>C` and `<job>N` (`smnoesy.py`). autoProcess phases the two sides on their own peaks (the 15N side in a second pass with an F3 check). By hand: phase (and, if you like, extract) B-32 for one side and press *Save as 13C part* or *Save as 15N part* in the Process 3D panel: only that part is remade; then phase for the other side and save it the same way.
   included* (4, 5), *very weak peaks included* (3, 4); or the saved peak table is used as it is. The picks live in the run folder: **a peak table of the project is never changed.**
4. **Torsion angles**: from the template (phi / psi of its helices and strands, +-40 degrees), from CNNShift (confidence >= 0.8, if CNNShift was run in the project), or both. **Backbone H-bonds** come from the template (H...O <= 2.5 A,
   N...O <= 3.4 A inside its helices and strands). Torsions and H-bonds are always used; between rounds they are corrected (an H-bond that half of the conformers lose is dropped, a new one that they keep is added; a window that is
   violated is widened to +-80 degrees, then dropped) but never below 10 H-bonds / 40 windows (or what the template has). With no regular structure and no CNNShift, every residue gets +-60 degrees from the template.
5. **Choices** (2026-11-12): *device* GPU (default) or CPU; *size* = the number of conformers: quick (10 per round / 20 in Screen and Clean), standard (20 / 50), full (50 / 100); *annealing per conformer* on a GPU 700 ps (default) or 50 ps, on the CPU fixed at 20 ps (with shorter minimisations); *water refinement* only with a GPU (a check box, on by default); on the CPU: how many CPUs (1 to the number of cores).

## What it does
* **Rounds T1 ... T5** (every round `nconf` conformers, flat 1.8 - 6.0 A bounds): T1 clear contacts (HN-HN, HN-HA, Ala HB, Thr HG, Gly HA), T2 other 15N-NOESY contacts and backbone-side chain, T3 methyl-bearing residues, T4 the rest with
  fewer than 5 candidates, T5 peaks with 5 or more candidates (p >= 0.3). **Every round assigns again, from the ensemble of the round before** (nothing of the earlier assignment is carried over; there is no ban list). After every round the 10
  lowest-energy conformers can be looked at (CA trace, rotate / zoom) and the numbers are added to the table.
* **Screen, Clean, Water** (steps A, B, W): the NOEs get a class from their intensity (I = cross peak / diagonal peak of the strip; K = I r^6 is calibrated on the NOEs with p >= 0.8 per experiment, strip type and partner type; class by the calibrated distance r = (K / I)^(1/6): strong r <= 2.7, medium <= 3.5, weak <= 5.0,
  very weak above; upper bounds 3.0, 4.0, 5.5 and 6.0 A (lower 1.8 A) on the r^-6 sum distance, wider than the class limits because the intensities give the distance only roughly; a peak whose strip overlaps another assigned strip (two amides, or two CH groups, within the strip tolerance) is 1.8-6.0 A, class *overlap*, and is not used for the calibration); **run A** (all NOEs with their classes, `nfinal` conformers); the evidence for every NOE (since 2026-11-17 also for every torsion window and backbone H-bond, option `check_geometry`, on by default: violated in A (more than 5 degrees outside / H...O over 2.9 A), more than 20 degrees outside when left out in its hold-out fold, residue assignment not trusted; `FINAL/torsion_hbond_table.csv`): (1) **violation** in A (more than 0.5 A over its bound in 30 % of the conformers), (2) **hold-out folds** (5 folds of
  `nfold_conf` conformers in which the NOE is not restrained: does the rest of the data bring the pair within its bound), (3) **reverse**: every peak is assigned again from the ensemble of A (is the assigned partner still the best one,
  p >= 0.3); an NOE with **at least two of the three flags is not restrained** in **run B** (it is still evaluated); **Clean = the 20 lowest-energy conformers of run B**; the final ensemble is that of Water (`downloads/water-select_ensemble.pdb`), or of Clean when Water is off.
* **Tentative amides**: residues placed by the NOESY rescue of SpinWeave and not yet confirmed: their NOEs are 1.8-6.0 A (class *tentative*), all in hold-out fold 0, and at the end `FINAL/assignment_check.json` says for each whether the final ensemble confirms it, rejects it or is undecided (`docs/SPINWEAVE.md`); the next SpinWeave run uses it.
* **Cycle table**: every step has rows for the torsion windows and H-bonds: used, violated by more than 5 / 20 degrees (torsions) or 0.5 A (H-bonds), and left out after Screen. Ubiquitin: without the checks Clean 96.4 % favoured / 1.08 % Ramachandran outliers, Water 96.1 / 1.35 %; with them (1 window, R72, and 1 H-bond, O28-HN31, left out) Clean 97.0 / 0.34 %, Water 96.6 / 1.01 %, NOEs violated by 0.5-3 A Clean 37 -> 28, Water 49 -> 44.
* **Group NOEs** (methyl, CH2, aromatic rings): the restraint and the report use the r^-6 **sum** over all proton pairs of the two groups (Xplor-NIH SUM, CYANA expand=1: `d = (sum r^-6)^(-1/6)`; the bound is used as it is, the multiplicity is in
  the calibration of the intensity). Earlier code used the distance of the centres with a scaled bound: 0.1 - 0.3 A longer than the sum.

## The eight steps (names are shown on the chips and over the columns of the table; the keys T1 ... T5, A, B, W stay in the files)
| key | name | what it does |
|---|---|---|
| T1 | Anchor | clear contacts first: HN-HN, HN-HA, Ala HB, Thr HG, Gly HA |
| T2 | Backbone | the other 15N-NOESY contacts and the Ha / Hb contacts of the 13C-NOESY |
| T3 | Methyl | contacts of residues with methyl groups (Ile, Val, Leu, Ala, Met) |
| T4 | Side chains | all other peaks with fewer than 5 candidates |
| T5 | Ambiguous | peaks with 5 or more candidates (p >= 0.3), assigned from the best ensemble so far |
| A | Screen | intensity classes, all NOEs, then three checks on every NOE |
| B | Clean | the NOEs that failed are left out; the 20 lowest-energy conformers are selected |
| W | Water | the 20 selected conformers are refined in a box of explicit water (OPC, ff19SB, PME, 20 ps at 300 K, 1 bar) with the NOEs that Clean used at full strength: restrained minimisation, the short run, restrained minimisation; **no heating, no cooling, no change of the force constant: not an annealing**. Needs a GPU (the box has about 30 000 atoms); it can be switched off. |

*Stop*: on the CPU (the conformers are folded by worker processes) it ends the workers within a few seconds; on a GPU the first press stops after the conformer it is on (seconds) and a second press ends it at once; the conformers that are finished stay on disk and the run shows as *cancelled*.

## The NOE restraint tables (NEF, CYANA, XPLOR-NIH)
Written after Clean: `restraints/noe_clean.nef|upl|tbl` (the NOEs that were used) and `noe_screen.*` (all NOEs with their intensity class). One restraint = two proton groups (a methyl, a CH2, a single proton) and an upper limit that is valid for the **r^-6 sum over all proton pairs of the two groups**
(what the calculation restrains; the intensities were calibrated on the same sum), lower limit 1.8 A. **NEF**: one row per restraint (`nef_distance_restraint_list`, columns of the NEF dictionary), a group as `stem%` (`HB%`, `HG1%`) as in the dictionary's example, target value in the middle, `potential_type square-well-parabolic`.
**CYANA** `.upl`: every restraint as an ambiguous restraint over all proton pairs (first line the limit, the further lines of the same restraint the limit 0.00, which CYANA sums over the assignments), no pseudoatoms and no pseudoatom correction; no lower-limit file.
**XPLOR-NIH** `.tbl`: `assign (sel 1) (sel 2) d dminus dplus` with d = the upper limit, dminus = upper - 1.8, dplus = 0; a group is one selection with a wildcard (`name HB*`); the amide proton is `(name HN or name H)`; the header says to set the averaging to SUM; CH2 protons carry the Xplor-NIH topology names (X1 / X2 for IUPAC X3 / X2: Gly HA1, Lys HB1, Ile HG11 = IUPAC HA3, HB3, HG13; 2026-11-28). **CYANA folder** `restraints/cyana/`: the sequence, `final.upl` (NOEs + H-bonds), `hbond.lol`, `torsion.aco`, `init.cya`, `CALC.cyana` and a README (2026-11-28; not tested with CYANA: users are asked to report whether it runs). Xplor-NIH reads the `.tbl` files in 5c. Sources: the NEF dictionary (wwPDB, `mmcif_nef.dic`), the Xplor-NIH manual (assign / averaging), the CYANA wiki (upl, ambiguous restraints). CYANA not tested; the NEF file is read back with Pheasant NMR's own STAR parser.

The same folder has the other restraints of the final calculation: `final_restraints.nef` (the NOEs, the H-bonds as distance restraints with origin `hbond`, and the phi / psi windows as `nef_dihedral_restraint_list`; atoms of the dictionary's example: phi = C(i-1) N CA C, psi = N CA C N(i+1), limits = angle -+ the half width of the window, degrees, they may pass +-180), `hbond.upl` / `hbond.tbl` (H ... O 1.7 - 2.4 A and N ... O 2.6 - 3.4 A per H-bond) and `torsion.aco` (CYANA: residue, name, PHI / PSI, lower, upper, lower < upper < lower + 360) / `torsion.tbl` (XPLOR-NIH `restraints dihedral`: assign (4 atoms) C target range 2, C = 200 kcal mol-1 rad-2, to be scaled with SCALe). These are the torsion windows and H-bonds after the corrections of the rounds. Sources: the NEF dictionary (dihedral restraints), the CYANA wiki (torsion angle restraint file), the Xplor-NIH manual (dihedral restraints).

The ensembles of **Water contain no water and no ions**: only the protein atoms (with all protons) are written, as in the other steps.

## What it shows
Per step (the steps are the columns of the table, the latest on the left; the values are the rows): TM-score and CA RMSD against the template (CA of the core residues = all but the first and last 3), spread of the 10 lowest-energy conformers, contact F1, the violation rate of the NOEs (15N and 13C apart), the share of NOEs the
template itself satisfies, the energy; at the end the four RMSDs (all atoms with all protons, heavy atoms, backbone of the core, backbone of the secondary structure; superposition on the secondary-structure backbone; equivalent atoms swapped), within
the ensemble and against the template. A **CYANA-style table** (peaks selected / assigned / unassigned with the reason, cross peaks, unique, short / medium / long range, upper limits, average assignments per constraint, target function, RMSD to the mean)
with one column per round and run A / B. Per-NOE tables (`R*/noe_table.csv`, `FINAL/noe_table.csv`) carry the secondary-structure type of both residues (H / E / L / T from the template), |i-j|, the proton types, p, the number of candidates, the
distances and the three flags, to see *where* the violations are.

The **statistics of a step are those of the NOEs that were used** (in Clean and Water the NOEs that Clean left out are not counted: they violate by design; they are reported on their own as *NOEs left out* and *violated, NOEs left out*). The **Run** list above the result opens the results of an earlier run of the project, and *Parameters of this run* (a fold-out under it) lists what that run was given and what the worker made of it: template and chain, source of the assigned atoms, the NOESY tables and how they were picked, torsion source and windows, H-bonds, device, CPUs, protocol per conformer, conformers, hold-out, the removal rule, water (runs made before 2026-11-12 lack the fields that were not recorded then) (nothing of it is changed; the latest run is shown live).

## Files (in `<project>/PheasantNMR/structure3d/run-YYYYMMDD-HHMMSS/`)
`setup.json` (inputs of the run), `status.json` (live), `log.txt`, `steps.tsv`, `cyana_table.txt/.json`, `downloads/<step>-all.pdb` (every conformer of a step, by energy, superposed on the lowest) and `downloads/<step>-select_ensemble.pdb` (the selected ensemble: 10 lowest of a round, 20 lowest of Screen and Clean, all 20 of Water; `anchor`, `backbone`, `methyl`, `side_chains`, `ambiguous`, `screen`, `clean`, `water`), `restraints/noe_clean.{nef,upl,tbl}` (the NOEs that Clean used) and `restraints/noe_screen.*` (all NOEs with their intensity class), `R1 ... R5/` and `FINAL/{A,B,H*}` (`conf_*.npz`, `dist.npz`, `noe_table.csv`, `ensemble_lowest10.pdb`, `summary.json`), `peaks/` (the picked tables).

## Force field, energy function and protocol (`calc3d/engine.py`, `runner.py`)

Every conformer of 5a and 5b, and the Water step, is a restrained molecular-dynamics calculation in OpenMM. The energy is the physical force field plus three restraint
terms; nothing else (no knowledge-based potential, no database torsion term, no repulsion-only "geometric" force field as in CYANA / Xplor-NIH simulated annealing).

**1. The molecule.** The template (5a; in 5b only its topology) is read with PDBFixer: the first chain, non-standard residues replaced by the standard ones, hetero
groups and waters removed, missing heavy atoms added, all hydrogens removed and rebuilt at **pH 7.0** by OpenMM (`addHydrogens`: standard protonation states at pH 7, the histidine
tautomer from its hydrogen-bond partners; charged N and C termini). Missing residues are not modelled: the template must cover the sequence residue by residue (otherwise the run stops and says so).

**2. Force field (rounds T1-T5, Screen, Clean).**

| | setting |
|---|---|
| protein | **Amber ff19SB** (`amber19/protein.ff19SB.xml`, shipped with OpenMM >= 8.1) |
| solvent | **GBn2 implicit solvent** (`implicit/gbn2.xml`) |
| non-bonded interactions | no cut-off (`NoCutoff`: every pair, as for an isolated protein in implicit solvent) |
| constraints | bonds to hydrogen (`HBonds`) |
| integrator | Langevin (middle scheme), friction 1 ps^-1, time step 2 fs |
| precision | mixed on a GPU (CUDA / OpenCL); the CPU platform's own default |

**3. Restraint terms** (added as OpenMM custom forces; one global force constant `knoe` for NOEs and H-bonds):

* **NOE distances.** For a restraint between proton groups A and B the effective distance is the r^-6 sum over all proton pairs,
  `d = (sum_ij r_ij^-6)^(-1/6)` (methyl and CH2 groups, ambiguous restraints of several assignments: Xplor-NIH `SUM`, CYANA `expand`; the bound is used as it is,
  the multiplicity is in the calibration of the intensities). The violation `x = max(d - u, 0) + max(l - d, 0)` (upper limit u from the intensity class, lower limit
  l = 1.8 A) enters a flat-bottom potential with a linear (Huber) tail:
  `E = knoe/2 * x^2` for x <= 0.5 A, `E = knoe/2 * (0.5^2 + 2 * 0.5 * (x - 0.5))` beyond (the force stays constant, so a wrong restraint cannot pull without limit).
* **Backbone H-bonds** (from the template / the ensemble, added and dropped between rounds): two distance restraints each, H...O 1.7-2.4 A and N...O 2.6-3.4 A,
  with the same potential and the same `knoe`.
* **phi / psi windows** (CNNShift and / or the template): flat-bottom in the angle, `E = 0.1 * knoe/2 * x^2`, x = the distance (radians) outside the window (zero inside;
  a residue may have up to four allowed windows, the nearest counts).
* `knoe` goes from **100 to 5,000 kJ mol^-1 nm^-2** (1 to 50 kJ mol^-1 A^-2) during the cooling (below); the torsion force constant is a tenth of it.

**4. Restrained annealing of one conformer.** Restrained minimisation (1000 iterations), then `n` steps at the starting temperature, then 60 stages in which the temperature
falls linearly to 10 K and `knoe` rises linearly from 100 to 5,000 (6 n steps in all), then a final minimisation (3000 iterations).

| | 5a (refinement of the template) | 5b (ab initio from a stretched chain) |
|---|---|---|
| start | the prepared template (T1) or a conformer of the previous round | a stretched chain with generic rotamers (no coordinate, torsion, chi or contact of the template) |
| starting temperature | 300 K | 1000 K |
| length on a GPU | 50, **200** (default, autoPilot) or 700 ps | 20, 50, **200** or 700 ps |
| on the CPU | 20 ps, minimisations of 300 and 600 iterations, no Water step | not available (needs a GPU) |

One step is 2 fs: 200 ps = 100,000 steps (14,286 at the starting temperature, 85,714 in the cooling). A conformer whose coordinates diverge (NaN) is restarted with
another seed, then with a lower starting temperature (x 0.7, then x 0.5, never below 300 K; 5b: from another stretched chain).

**5. Water refinement (step W).** Each selected conformer in a box of explicit water: **ff19SB + OPC** water (TIP3P as an option), 1.0 nm padding, neutralised,
0.1 M NaCl, PME electrostatics with a 0.9 nm cut-off, rigid water, bonds to hydrogen constrained; restrained minimisation (1000 iterations), **20 ps at 300 K and
1 bar** (Langevin 1 ps^-1, Monte Carlo barostat, 2 fs) with the NOEs, H-bonds and torsion windows of Clean at full strength (`knoe` 5,000, no heating, no cooling: it is
not an annealing), restrained minimisation (1000 iterations). The protein coordinates are kept; the water is not written.

**Sources of each setting and equation** (checked 2026-11-28 against the publisher / PubMed / the program documentation):

| setting / equation | reference |
|---|---|
| r^-6 sum over the proton pairs as the effective distance; with one calibration of all intensities the multiplicity is absorbed by the calibration (no pseudo-atom correction) | Fletcher, Jones, Diamond, Neuhaus, *J. Biomol. NMR* 8, 292-310 (1996), doi:10.1007/BF00410328 |
| one restraint over several possible assignments, summed (ambiguous restraint) | Nilges, *J. Mol. Biol.* 245, 645-660 (1995), doi:10.1006/jmbi.1994.0053 |
| flat-bottomed NOE potential with a linear asymptote ("soft square") | Nilges, Gronenborn, Brünger, Clore, *Protein Eng.* 2, 27-38 (1988), doi:10.1093/protein/2.1.27; Xplor-NIH documentation *Soft-Square Function* / *noePot* (soft form, defaults exponent 1, switch 0.5 = ours) |
| the same function of the violation (Huber loss) | Huber, *Ann. Math. Statist.* 35, 73-101 (1964), doi:10.1214/aoms/1177703732 |
| force field ff19SB (its authors recommend OPC water with it) | Tian et al., *J. Chem. Theory Comput.* 16, 528-552 (2020), doi:10.1021/acs.jctc.9b00591 |
| GBn2 implicit solvent | Nguyen, Roe, Simmerling, *J. Chem. Theory Comput.* 9, 2020-2034 (2013) |
| restrained refinement with GB: closer to explicit-water refinement than vacuum, much cheaper | Xia, Tsui, Case, Dyson, Wright, *J. Biomol. NMR* 22, 317- (2002) (last page to read) |
| OPC water | Izadi, Anandakrishnan, Onufriev, *J. Phys. Chem. Lett.* 5, 3863-3871 (2014), doi:10.1021/jz501780a |
| a short refinement in explicit water improves NMR structures | Linge, Williams, Spronk, Bonvin, Nilges, *Proteins* 50, 496-506 (2003), doi:10.1002/prot.10299 |
| the same (RECOORD) | Nederveen et al., *Proteins* 59, 662-672 (2005), doi:10.1002/prot.20408 |
| OpenMM 8 | Eastman et al., *J. Phys. Chem. B* 128, 109-116 (2024), doi:10.1021/acs.jpcb.3c06662 |
| LangevinMiddle integrator | Zhang, Liu, Yan, Tuckerman, Liu, *J. Phys. Chem. A* 123, 6056-6079 (2019) |
| particle-mesh Ewald (PME) | Essmann et al., *J. Chem. Phys.* 103, 8577-8593 (1995), doi:10.1063/1.470117 |
| CYANA / DYANA (for comparison) | Güntert, Mumenthaler, Wüthrich, *J. Mol. Biol.* 273, 283-298 (1997), doi:10.1006/jmbi.1997.1284 |
| Xplor-NIH (for comparison) | Schwieters, Kuszewski, Tjandra, Clore, *J. Magn. Reson.* 160, 65-73 (2003), doi:10.1016/S1090-7807(02)00014-9 |

**6. Checked once on the GPU** (ubiquitin, the *quick* size, the same inputs): 350 ps and 20 ps per conformer gave nearly the same result (TM to the template after T5
0.943 and 0.947, after Clean 0.929 and 0.934; violations of the NOEs used 0.1 % and 0.1 %; spread of the final ensemble 0.19 and 0.20 A). One protein, the
template-based measures only.

## NOEmatch consensus (TEST, 2026-11-29; off by default)

A box under the 5a options ("NOEmatch consensus (test)"; autoPilot: the same box under OpenMM refinement; setup option `noematch`). Not for 5b.

1. **NOEmatch's own assignment** (`pheasant_nmr/noematch/`): the peaks of SpinWeave's 15N-HSQC and 13C-HSQC lists are the roots (amide, NH2 / indole by position,
   every CH peak); the peaks of the run's 15N- and 13C-NOESY lists (3D only) are grouped into the strips of the roots after a grid search of their offsets against the
   HSQC; the template's protons are the nodes (methyl = one node). A graph network (NOEmatch-4, one model `NOEmatch4_ft_real_s2.pt`) gives every root a probability
   over the protons of its type; one-to-one decoding (Hungarian, a dust-bin per root). Output `noematch/` (assignment.csv, shifts_noematch.nef, prep.json, the log).
   Step 1 runs in the OpenMM Python, step 2 in a Python with torch (`PHEASANT_TORCH_PYTHON`, the own Python, or a known one); no peak assignment of the project is read.
2. Its table is moved onto the SpinWeave frame (median offsets per nucleus N, amide H, C from CA / CB, side-chain H; robust to wrong atoms):
   `noematch_spinweave_frame.nef`; the log gives the residues whose amide differs from SpinWeave's.
3. **Every round**: autoNOE assigns the NOESY peaks twice, with SpinWeave's and with NOEmatch's table, and compares per peak (`calc3d/consensus.py`):

| autoNOE (SpinWeave) vs autoNOE (NOEmatch) | what the calculation does |
|---|---|
| the same strip and partner | **fixed**: the partner is kept in the later rounds; Screen still checks it, a flagged fixed NOE is reported (`FINAL/noematch_fixed_flagged.json`) and kept in Final |
| another partner, the same resonances (both partners have the same 1H shift within 0.03 ppm in the two tables) | **ambiguous** restraint (both partners, r^-6 sum); after Screen it becomes unambiguous when one partner holds >= 90 % of the sum in the ensemble of Screen (`FINAL/noematch_ambiguous_resolved.csv`) |
| another strip or another resonance of the partner | **set aside**: SpinWeave's assignment is used; after the run each case is looked at in the hold-out ensembles of Screen (`FINAL/noematch_set_aside.csv`, report only; nothing is written into SpinWeave) |
| NOEmatch abstains (its partner or strip shift is not from its own table) | autoNOE as without the option |

`R*/consensus.json` has the categories per round, `FINAL/noematch_summary.json` the whole. **It is a second opinion next to autoNOE** (a validation and a guide for the
assignment guesses); it was not shown to improve the structures: judge a run by its own checks (violations, the ensemble RMSD), not by the agreement.
History: the research run #8a (2026-11-24) used a NOEmatch table made on 2026-11-20, before the referencing was redone (2026-11-21); a run with NOEmatch on the
current peaks is still to be made.

## Environment
Pheasant NMR needs only numpy and scipy; the calculation needs **OpenMM and PDBFixer in a Python of their own** (`pip install openmm pdbfixer`; ff19SB and GBn2 come with OpenMM >= 8.1). `PHEASANT_OPENMM_PYTHON=/path/to/python` names it; without it this Python and
`/path/to/software` are tried. The worker is a separate process (`python -m pheasant_nmr.structure.calc3d.runner RUN_DIR`), so it survives a reload of the page; *Stop* ends it after the conformer it is on. CUDA wheels of OpenMM need
nvrtc / runtime of the version of the driver. Speed (ubiquitin, 76 residues, idle RTX 4070 Ti SUPER, measured 2026-11-12): about 3 s per conformer at 50 ps, 18 s at 350 ps and 35 - 40 s at 700 ps, so the standard size at 700 ps (225 conformers, 245 with Water) takes about 2.3 h and at 50 ps about 12 min; the quick-size run of 2026-11-12 (350 ps, 130 conformers + Water) took 43 min; on the CPU (measured 2026-11-12) one thread does 5.6 MD steps/s and 200 minimisation iterations take 96 s; 4 threads do 21 steps/s, so a standard conformer takes about 18 h on one CPU thread. The conformers are independent, so *CPUs* (1 to the number of cores) fold that many at the same time (one thread each), but even 32 CPUs need about 5 days for a standard run: **the CPU is not usable at the 700 ps protocol or at these sizes**; the CPU protocol is 20 ps per conformer (about 37 min per conformer and thread; no Water step), so a quick run on 16 CPUs takes hours, not minutes.

## Limits (read before trusting a structure)
* **The result is a refinement of the template by your NOEs, not an independent determination.** The candidates of an NOE come from the template (<= 6.5 A), the bounds are loose in the rounds, the conformers are annealed from the template at 300 K: the ensemble stays
  close to the template and is tighter than a real NMR ensemble. On ubiquitin (one protein, one laboratory, 8 peak-picking settings, 1UBQ as the template; 2026-11-11) rounds T1 - T5 stayed at TM 0.93 - 0.957 to the template; the intensity classes pulled
  the structure away (run A TM 0.85 - 0.88) and the removal of 21 - 24 % of the NOEs brought it back (run B 0.895 - 0.923); the ensemble of B was very tight (0.09 - 0.23 A). Violations were mostly 13C and chemical groups; CH2 -> NH and CH -> NH were the worst.
* Accuracy of the NOEs was judged against the template only (a user has no other structure). In earlier tests against an independent NMR ensemble of the same protein, a sizeable share of the assigned NOEs (more than one in ten, more among the long-range ones)
  were not close in that ensemble, and the violation filter found few of them: the template cannot see its own mistakes. Treat the **violation maps** (`noe_table.csv`) as the thing to look at.
* Torsion angles from the template make the structure follow the template; CNNShift ones are independent but not available for every residue.
* The explicit-water step (Water) is a short refinement with the Clean restraints, not an annealing, and needs a GPU. No stereospecific assignment (the swap of `calc3d/stereo.py` was tested and is off, see MANUAL); no RDC, no torsion-angle dynamics (the annealing is Cartesian MD; CYANA and Xplor-NIH anneal in torsion-angle space, so the sampling differs). A missing or wrong chemical shift is not corrected from the structure yet. Not validated on other proteins yet.
