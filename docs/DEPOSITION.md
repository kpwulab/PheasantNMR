# Table 1 and deposition files from a structure calculation

Agreed with the author on 2026-11-19 (options stay options). Package `pheasant_nmr/deposit/`, one button under the results of a run of *auto NOE & Structure*
(*Table 1 and deposition files*), command `python -m pheasant_nmr.deposit RUN_DIR`. Everything is written into `<run>/deposition/` and a zip of it; nothing else of the
project is changed.

## What it makes

| file | what | for |
|---|---|---|
| `table1.txt`, `table1.md`, `table1.csv`, `table1.html` | the NMR "Table 1" of the final ensemble (Water, else Clean) | the paper; the html opens in Word |
| `shifts.str` | NMR-STAR 3.1 assigned chemical shifts (`_Atom_chem_shift`, ambiguity codes) | BMRB |
| `<name>.nef` | one NEF 1.1 file: molecular system (the whole construct, the tag with its numbers), the chemical shift list, the NOE, H-bond and dihedral restraint lists of the final calculation | wwPDB OneDep (NMR restraints + shifts) |
| `ensemble.cif` | the final ensemble as mmCIF (models in the order of the energy, hydrogens kept, author numbers = the numbers of the NEF, entity sequence = the whole construct) | wwPDB OneDep |
| `checks.txt`, `checks.json` | the checks before deposition (below) | you |
| `README.txt` | what is in the folder, the settings, the version | you |

Optional (not made unless asked, later): peak lists in the NEF (the assigned NOESY / triple-resonance peaks), NMR-STAR restraints, raw data for BMRB.
Not made: author, sample, instrument and citation records: they are entered in OneDep (the temperature and pH of the experiment card may go into the NEF later).

## Table 1 (the usual NMR table; every number from the files of the run)

* **Restraints** (the NOEs Clean and Water used: `FINAL/noe_table.csv`, `removed = 0`): total; intra-residue (|i-j| = 0); sequential (1); medium range (2-4); long range (>= 5);
  15N- / 13C-NOESY; hydrogen bonds (pairs; each is two distance restraints, H...O and N...O); dihedral angle restraints (phi, psi) of the final windows.
  An ambiguous restraint (r^-6 sum over several proton groups) counts once.
* **Violations** over the models of the ensemble (mean +- sd per model): NOEs over 0.5 A and over 0.3 A, the largest NOE violation, the RMS deviation from the NOE bounds;
  dihedral windows exceeded by more than 5 deg, the largest; H-bonds over 0.5 A.
* **Geometry and quality** (the Structural quality code, `quality/`): Ramachandran favoured / allowed / outlier (%), bond and angle RMSZ, all-atom clashscore when hydrogens are there.
* **Precision**: RMSD of the models to their mean structure, backbone (N, CA, C) and heavy atoms, over the **ordered residues** = residues whose own backbone spread (CA RMSD per residue after the fit) is at most 1.0 A
  (a CYRANGE-like rule, written here; the ranges used are printed), and over all residues.

* **Precision**: also the RMSD over the **helix + strand residues by CNNShift** from the assigned shifts the calculation used (p >= 0.5; the author's choice, not DSSP of the models); the residues are printed.
* **NOEs by the source of their shifts **: both atoms assigned (p >= 0.8), an atom at p 0.5-0.8, an atom from the predicted shift.

## The window

The button opens Table 1 in a window with *Copy table* (tab-separated, for Word / Excel), the checks, and the files to download one by one or as a zip. The files are made once and kept (`manifest.json`, `table1.json` in `deposition/`); *Make again* makes them anew. The NOE list of older runs is made from `restraints/noe_clean.upl` (a group spanning several residues was written with the residue of its first atom in NEF / XPLOR before 2026-11-20).

## Shifts that go into the files

From the assignment the structure calculation used (`setup.json` of the run: the SpinWeave rows and side chains), and the side-chain NH2 of the project's SpinWeave result:

* backbone N, H, CA, CB, C of residues placed with p >= 0.8 (each atom by its own probability `pa`); residues placed by the NOESY rescue and still **tentative are left out**;
* side-chain C and H with p >= 0.8; CH2 protons and the methyls of Leu / Val, and the NH2 protons, are **not stereo-specific**: NMR-STAR names HB2 / HB3, HD11-13 / HD21-23 with ambiguity code 2,
  NEF names HBx / HBy, CDx / CDy, HDx% / HDy%; a methyl gets its three protons in NMR-STAR (HB1, HB2, HB3) and `HB%` in NEF;
* the threshold (0.8) is an option; what was left out is counted in `checks.txt`.
* the error (NMR-STAR `Val_err`, NEF `value_uncertainty`; 2026-11-28): the SD over the observations of a backbone atom in the backbone spectra (seen in two or more); otherwise unknown ('.').

## Checks before deposition (`checks.txt`)

1. the sequence of the structure equals the sequence of the assignment at every residue number (the tag included when modelled);
2. every atom with a shift exists in the structure (IUPAC names; methyl and NH2 protons);
3. every atom of a restraint exists in the structure (`%` wildcards expanded);
4. what was left out of the shift list: tentative residues, residues below the threshold;
5. NOEs violated by more than 0.5 A in more than half of the models; dihedral windows exceeded by more than 5 deg; Ramachandran outliers (residue and model);
6. residues of the sequence without any shift (completeness of the backbone and of the side chains).

Each check is `ok`, `note` or `warning`; nothing is changed by them.
