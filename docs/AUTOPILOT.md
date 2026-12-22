# autoPilot: from spectra to structure in one run

autoPilot runs the existing Pheasant steps one after another, without a person, and stops where the data are not good enough. It adds no new method: it is
autoProcess -> calibration -> picking -> SpinWeave -> S2CS / CNNShift -> autoNOE -> 5a or 5b, with a gate after every step. Menu: between *NOE and structure* and
*Analysis*.

## 1. The start page (everything is chosen here, nothing is asked later except an unclear sign)

* **Sequence** (required from level c on; the residue numbering of the first residue; tag residues such as GSGGS marked, they do not count in the percentages).
* **Template / reference PDB** (optional). Without a template autoPilot stops after the backbone (level c): S2CS, autoNOE and the structure need it.
* **Spectra**: the project's experiments with the type Pheasant reads from the pulse program and the nuclei (`exptype.classify`); the user ticks the ones to use and
  confirms or corrects the type. For each ticked spectrum, two choices:
  * processing: **use the processed spectrum** (the job's UCSF, 2D / 3D / 4D, as the user processed it) or **autoProcess it again**; the first is offered only when a
    UCSF exists;
  * peaks: **use the peak table** of the job or **pick automatically**; the first only when a table exists.
* **Stop after** (one choice; each level includes the ones before):
  * a. processing
  * b. + automatic peak picking
  * c. + backbone assignment (SpinWeave; side-chain spectra not needed)
  * d. + side-chain assignment (needs side-chain spectra; NOESY optional)
  * e. + NOE assignment (autoNOE)
  * f. + structure: OpenMM refinement (5a) or OpenMM ab initio (5b, needs a GPU), annealing 200 ps, standard size; the other settings at their defaults
* **Pre-flight check** before anything runs: the spectra the chosen level needs are there (table below); otherwise the page says what is missing and does not start.
  Also: GPU free (gpu_queue), disk space, the time it will take (estimate from the spectra and the level).

| level | needs at least |
|---|---|
| a, b | any spectrum |
| c | 15N-HSQC (reference) + at least the CA / CB connections (e.g. HNCA + HN(CO)CA, or HNCACB / CBCANH + CBCA(CO)NH); the user may give more or less: SpinWeave runs on what is there and the gate stops it when the data are not enough (author) |
| d | c + 13C-HSQC + one of HCCH-TOCSY / (H)CCH-TOCSY / C(CO)NH / H(CCO)NH / HBHA(CO)NH / 15N-TOCSY |
| e | d + template + at least one NOESY (15N- / 13C-NOESY-HSQC, 4D) |
| f | e |

## 1b. Pre-analysis (before the run; the page says "checking the spectra, please wait")

Pressing **Start** first runs a pre-analysis (minutes, no processing of cubes) and the page waits for it:

* **types**: every ticked spectrum's type and nuclei; a type the user changed is checked against the nuclei;
* **conditions**: field, temperature (TE), date, sample title of each spectrum against the reference 15N-HSQC; a spectrum more than 2 K (T) from the reference
  is not used without the user's confirmation;
* **duplicates** (the same type twice or more), each group classified:
  * *complementary* (different pulse program family or region: a full 13C-HSQC and a methyl SOFAST-HMQC, aliphatic vs aromatic): the full one is primary, the
    other one checks it (first version: a report of the peaks seen in both, no change of the assignment);
  * *nearly identical* (same conditions, >= 90 % (T) of the smaller one's peaks found in the larger after calibration): the primary is chosen by S/N and resolution
    (pre-ticked, the user may change it); the others are **backups**: they confirm the primary's peaks (report) and **replace the primary** when it fails at
    processing (a warning instead of a hold); at the later gates they only report;
  * *different conditions*: not duplicates; only the one that matches the reference is used;
* **SpinWeave takes one peak table per type** (it refuses a second one with an error, two HNN tables excepted): autoPilot gives it the primary of each type;
* the level's required spectra (pre-flight table), existing UCSF / peak tables for the reuse choices, GPU / disk / time.

The result is shown as a list of findings (pass / warn / needs a choice). When every item passes (or the user has made the choices), the state changes from
*checking* to **running**.

## 2. The steps and their gates

Every gate gives **pass** (go on), **warn** (go on, flagged in the report) or **hold** (stop the steps that depend on it; the reason is shown; the user fixes it
by hand and presses *Resume from this step*, or presses *Continue anyway*, which is written into the record). A spectrum that fails (processing, calibration or
picking): if a later step of the chosen level needs it, the run **holds** with the warning; if no later step needs it, it is dropped with a warning and the run goes
on (author).

**Picking (2026-11-26).** The 2D tables as before (the 15N-HSQC amides, the 13C-HSQC by TOCSY evidence; they need the strip picking's evidence); every 3D table is then
picked by autopick with the contrast by HSQC-root decoys (`pheasant_nmr/autopick.py`, MANUAL_DETAILED 2n-3): every peak at its own 3D position (the strip tables put the 15N / 1H at
the HSQC root + offset, so an offset change of 0.02-0.03 ppm moved strips to another plane and weak peaks in and out: ICV84 run 1 / run 2), FDR 1 % / 10 % (TOCSY, NOESY),
peaks on no HSQC peak at 1 %, a probability per peak; several cubes at a time in separate processes. Setup `picking: "strip"` gives the old tables.

**Parallel processing (2026-11-26).** Each spectrum set to autoProcess runs in its own process (`autoprocess/worker.py`); N at a time = N processes on N cores (before:
threads of the server process, which share one Python interpreter lock - 8 at a time ran on about 2 cores). N is the user's number, at most half of the physical cores (one core per spectrum; the other half is
the IST pool, shared by the NUS 3D running at the same time; ) and what the free memory holds (4 GB per 3D job); the largest
spectra (NOESY) start first.

**Calibration (2026-11-26).**
`autoassign.sidechain13c.align_isolated`, used first by `align_offset` (so by every alignment: HN 3D onto the 15N-HSQC in `hn_pick.calibrate`, 13C 3D diagonals onto the
13C-HSQC, SpinWeave side chains, autoNOE, rescue): only the isolated reference peaks (none other within 0.5 ppm heavy / 0.05 ppm 1H) vote with the offsets to the peaks of
the other spectrum within the search window; the offset most isolated peaks agree on (within tol / 3) wins, the known referencing differences (0, +-2.70 / 0.035) are
preferred at 95 % of that support; then the median of the matched differences over all peaks, repeated until it settles. Fewer than 3 (and < 20 % of the isolated peaks)
agreeing: the old grid search, also with the repeated median. The slope of the offset across the spectrum is computed (not yet a gate). Found on ICV84 (run
2026-11-26 09:55): the HNCACB got 15N +0.361 (68 matched) from a grid maximum on the far side of a double-humped count and a single median step; isolated +0.271 (117).
ICV84 HN 3D: +0.257-0.271 (HNCO, HN(CA)CO, CBCA(CO)NH, HNCACB, HNCA, HN(CO)CA, HBHA(CO)NH) and -0.005-+0.006 (C(CO)NH, H(CCO)NH, 15N-TOCSY, HN(CA)NNH x2, 15N-NOESY);
another protein +0.212-0.223 / -0.011-+0.002, HN(CA)NNH by the fallback; 13C 3D unchanged on ICV84 and the other protein. A batch check (one HN 3D far from the others) is not done:
the HN 3D fall into two real groups, so it must compare within a group first. Script: /path/to/software

Numbers marked (T) are trial values; the final values are still to be decided.

| step | hold | warn |
|---|---|---|
| 1. processing (autoProcess, or the user's UCSF) | a required spectrum gives up; the overall sign unclear (no rule, both signs strong: the A / B choice is asked, the only question during a run) | not converged; no TE in acqus; an optional spectrum gives up (dropped) |
| 2. calibration (every spectrum against the reference HSQC by its isolated peaks, see below; rule P1) | the offset cannot be found (too few matched peaks); mirrored or folded axis | offset large (1H > 0.05, 15N / 13C > 0.5 ppm) (T) |
| 3. picking (or the user's table) | 15N-HSQC peaks / expected (non-Pro residues + NH2) < 0.7 or > 1.5 (T); a 3D finds its peaks at too few HSQC roots; NOESY decoy FDR > 10 % at the floor | ratio 0.7-0.85 or 1.3-1.5 (T); ripple over-picking flag |
| 4. backbone (SpinWeave) | SpinWeave reports too little data; < 85 % of the counted residues confident (p >= 0.9): the low bound (author 2026-11-26; 90 % was too strict - 3 missing in the middle and 2 at the ends of 70-80 residues); below it the data or their handling are suspect | - |
| 5. side chains (SpinWeave + S2CS for the rest) | < 65 % of the aliphatic 1H (aromatic rings not counted) (T) | - |
| 5b. CNNShift recheck (after CNNShift) | - | a residue CNNShift marks strongly / very strongly atypical whose candidates (equal support in the strips) give no single one that fits its -6..+6 neighbours (dCA - dCB, or dCA without a CB; within 2.5 robust SD): "no solution, check by hand". With CA and CB, the side-chain spectra (C(CO)NH, HCCH-, CCH-TOCSY) are asked first; the final call is CNNShift's residue-type check of each candidate; a CB no side-chain spectrum has is dropped when the CA passes alone, both when nothing supports them. One fitting candidate replaces the value (logged; the old one kept in the row) and CNNShift runs again. CNNShift points at the residue, it never guides the assignment (author 2026-11-27, R4-pH3 E51) |
| 6. NOE (autoNOE: template; torsions and H-bonds from CNNShift) | < 5 restraints per residue or < 1 long-range per residue (T) | 5-10 per residue (T) |
| 7. structure (5a or 5b, 200 ps) | precision of the ordered region > 3 A (T, "play and see") | Ramachandran favoured < 90 % (T) |

Counted residues: all residues minus Pro, the marked tag and the ends with no peaks. The agreement with the template (TM, RMSD) is reported, never a gate: the
template is an input of S2CS, autoNOE and 5a, so agreeing with it is not independent evidence.

## 3. Where the results go

To their usual places : the job's
UCSF and autoProcess record, the job's peak table, the project's SpinWeave result, autoNOE result, a new 5a run; each page shows them as if the button had been pressed.
What a step replaces is kept first, once per run: `peaks.before-autopilot-<run>.json` in the job, `autoassign.before-autopilot-<run>.json` and
`autonoe.before-autopilot-<run>.json` in the project (a UCSF is replaced as the autoProcess button does; a UCSF that is a link is never written through). The run's own
record: `PheasantNMR/autopilot/run-<date>-<time>/` (setup, state with the findings, verdicts and backups, log).

## 4. Running

**A hold** : the run stops at the gate and stays on hold (its state saved, the GPU freed).
A message pops up on every Pheasant page of the project (any tab, also after a reload or when the page is opened later) and the autoPilot menu item (Automation) carries a
mark: which step, why, the numbers; buttons **Open the step** (fix it by hand), **Resume from this step**, **Continue anyway** (recorded) and **Stop the run**.
The A / B sign question is shown the same way.


In the background with the GPU queue; the page shows the step, a progress bar and the gates so far; a reload or a closed browser does not stop it. **Stop** is
there at any time (checking, running, on hold): it interrupts the current step at once (a cube or a structure calculation is cancelled; nothing half-done is
adopted); the finished steps are kept and the run can be resumed from them. A run can be resumed from any finished step with changed choices.

**After the run: autoRelax** (; "go ahead with option A in
autoPilot"). When a run that included the backbone (level c or higher) is done and the write-back question is answered, the panel looks for R1 (T1), R2 (T2)
and hetNOE jobs in the project (the job detection of autoRelax, `/api/rx/jobs`). If there are any, it shows **Relaxation data found: run autoRelax?** with the
jobs and one button, **Open autoRelax**, which opens Automation > autoRelax with those jobs chosen; nothing runs until Start is pressed there. Without a 2D peak
table with assigned backbone amides (write-back skipped) it says to save the assignment first. autoRelax is not a step of the run and has no gate; its code is
not changed. R1 / R2 / hetNOE are not used in the structure (author 2026-12-09: no RDC or relaxation restraints).

## 5. Open (for the author)

* the final numbers of the (T) gates;

## 6. As built (2026-11-25)

* `pheasant_nmr/autopilot/service.py` (setup, pre-analysis, the run and its gates, `GATES` with the trial values), `autopilot/picking.py` (step b, the Track 2 chain),
  `autoprocess/headless.py` (autoProcess 2D / 3D without the page). Results in their usual places, backups `*.before-autopilot-<run>.json` (a first version worked in a project copy; dropped the same day, author).
* Changes from the design after the first ICV68 runs: the HSQC gate holds only when there are too few amides (< 0.7 of the expected); too many only warns (ICV68: 134 for
  81, SpinWeave assigned 74 / 77). "Confident" for the backbone gate = SpinWeave p >= 0.9 (ICV68 / ICV84 / Ub 93-96 %, a crowded protein 65 % on the Track 2 runs).
* Not yet: the A / B sign question inside a run (a spectrum that needs it holds the run: process it on its page and use
  "mine"), 4D autoProcess (a 4D without a reconstructed spectrum is left out of the run with a warning and is not ticked by default: reconstruct it on the 4D
  page to use it), backups replacing a spectrum that fails after processing (picking or later).

## NOEmatch amide priors (optional)

The setup has the box **Use NOEmatch-derived amide priors** (off by default). It gives SpinWeave's backbone pass the amide placements of NOEmatch as soft labels, as in the SpinWeave tab
(`docs/SPINWEAVE.md`, section *NOEmatch amide priors*). It needs a level with the side-chain step (the NOESY tables are picked there), a 13C-HSQC, a 15N-NOESY-HSQC, a 13C-NOESY-HSQC and a template
structure; what is missing is said when the run is started, and a failing NOEmatch stops the step with a message. The state of the run records how many labels were used and how many were kept,
overruled by the spectra or not placed.
