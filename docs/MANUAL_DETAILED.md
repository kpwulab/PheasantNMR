![Pheasant NMR](../pheasant_nmr/assets/banner.png)

# Pheasant NMR — detailed manual (every option, methods, checks)

> The short manual is [MANUAL.md](MANUAL.md). This long version keeps the details: options, methods, what was checked, and the history of each part (some numbers refer to older versions).


Pheasant NMR processes Bruker 2D NMR data in pure Python (numpy + scipy) and writes `.ucsf` files that open in Poky and
Sparky. It follows the NMRPipe way of working (window, zero-fill, FT, phase, extract, transpose, baseline) but is
easy to install on a Mac or a recent Linux machine, and comes with a browser-based phasing tool and 2D viewer.

## 1. Scope and limits

| Supported | Not supported yet |
|---|---|
| Bruker `ser`/`fid` read directly (int32, float32, float64; either byte order) | NUS in 4D; NUS 3D with echo-antiecho in the 13C / 1H dimension (echo-antiecho in the 15N dimension and NUS 2D work: sections 2j-1 and 2n) |
| 1D slices and **2D** phase-sensitive data: echo-antiecho (`FnMODE` 6) and States/TPPI rows; uniform **3D** (HN-detected, States / States-TPPI) | 4D and higher |
| Functions: SP, EM, ZF, FT, PS, DI, EXT, TP, POLY, LP (indirect) | Varian/Agilent, JEOL data |
| Output: UCSF (Sparky/Poky) | NMRPipe `.ft2` output (only read in tests) |
| Browser app: phasing, 2D view, flip check | 13C-indirect experiments are untested |

Validated on one 15N-HSQC family (ubiquitin, 600 MHz NEO console, `hsqcetfpf3gpsi`). See section 8 for exactly what
was checked and what was not.

## 2. Installation

Needs Python 3.9 or newer with numpy and scipy. Nothing is compiled.

```bash
python3 -m venv ~/pheasant-env
source ~/pheasant-env/bin/activate
pip install pheasant_nmr-<version>-py3-none-any.whl        # pulls in numpy and scipy
pheasant --version                                  # -> Pheasant NMR <version> (Mikado)
```

**Why a virtual environment.** The `venv` folder holds its own Python and its own numpy and scipy, so Pheasant NMR does not change the system Python or other programs, needs no administrator rights, and is removed with `rm -rf ~/pheasant-env`. Two versions can live side by side in two environments (for example `~/pheasant-env` and a test one). On Ubuntu / Debian `python3 -m venv` needs `sudo apt install python3-venv` once.

* **Activate or not.** `source ~/pheasant-env/bin/activate` puts the environment first on the PATH of that terminal (`deactivate` leaves it). It is not needed: `~/pheasant-env/bin/pheasant /path/to/project` runs the program of the environment directly, also from a script or a desktop launcher; a link in a folder of the PATH (`ln -s ~/pheasant-env/bin/pheasant ~/.local/bin/pheasant`) gives the short command.
* **From a source folder or a git clone**: `~/pheasant-env/bin/pip install /path/to/PheasantNMR` (with `-e` for a clone, so that `git pull` is the update; restart the server and reload the page afterwards). Without installing Pheasant NMR itself, `PHEASANT_PYTHON=~/pheasant-env/bin/python /path/to/PheasantNMR/bin/pheasant` uses the environment's numpy and scipy.
* **Update or remove**: `pip install --upgrade /path/to/new/folder` in the environment, or a new environment next to the old one; remove by deleting the folder. The settings in `~/.config/pheasant/` and the `PheasantNMR` folders in the experiments are not in the environment and stay.
* **Conda**: `conda create -n pheasant python=3.11 numpy scipy`, `conda activate pheasant`, `pip install /path/to/PheasantNMR` works the same way (not tried here).
* **Checked**: a new venv, installation of the source folder, `pheasant --version`, and `PHEASANT_PYTHON` with `bin/pheasant`.

Without installing, from an unpacked source tree:

```bash
export PYTHONPATH=/path/to/PheasantNMR
python3 -m pheasant_nmr.cli --version
```

## 2-L. License and registration (voluntary)

**Registration is voluntary: every function, including the command line, works the same
without it**, and an expired code changes nothing but a reminder.

- **License** (top bar) shows the state, the code's type, institution, group, license ID, dates and terms version, and has *Free academic registration*,
  *I have a license code* (paste the code from the email or import the attached `.pheasant-license` file; a summary is shown before saving), *Renew (free)*,
  *Send my code again* and *Remove the code from this computer*.
- **Registration form**: applicant (name, email, title), institution (name, country; department and address optional), the web page of the group leader,
  laboratory, department or institution, personal or research group use (group name, leader name or "I am the group leader", group size), use, and three
  confirmations. A personal code is for the applicant on all their computers; a group code may be shared within one research group, on any number of
  computers. Codes are valid for one year; renewal is free.
- **Reminders**: a welcome the first time, then at most one small reminder a day (dismissible; none while a calculation runs, none for 48 hours after a
  request, renewal 30 days before expiry).
- **Privacy**: nothing about spectra, sequences, structures, paths or usage is collected or sent; the program contacts the registration service only when
  you send a registration, a renewal or a resend. The code itself holds no name or email.
- **CLI**: `pheasant license show`, `pheasant license activate CODE`, `pheasant license import FILE`, `pheasant license remove`.
- Files: `~/.config/pheasant/license.key` and `registration.json` (or under `$XDG_CONFIG_HOME/pheasant`).

## 2-0. autoProcess: automatic phases

One button per spectrum: **autoProcess** on the Phase tab (2D, stacked / interleaved series, hetNOE, IPAP) and **autoProcess 3D** (on a 3D job the same button on the Process 2D tab, from the slice preview, and on the Process 3D tab). The manual way on a 3D: phase the planes, *Process plane & view 2D*, then **Process 3D →**. It does what a
person does on the major peaks, without a person: the phases of **every** dimension are found first without LP / POLY, then the spectrum is processed with LP and POLY
and written. If you want a different choice (no LP / POLY, other phases), process by hand: autoProcess has no options.

* **How the phases are found (2D).** Up to 60 strong, isolated peaks (3 in each of 20 bins over the 1H range); the phase of each is read at its line centre along each
  dimension (from two spectra, the current phases and the same + 90 degrees), without regard to its sign (positive and negative peaks both count). An indirect dimension
  starts from the case that its peaks agree with: 0 / 0, or -90 / 180 (half-dwell first increment).
* **The 1H phase: p0 first, p1 only as far as the peaks need it** (since 2026-11-26; the way a person phases: tune p0, touch p1 only when a group of peaks cannot be
  brought into phase by p0). A peak is *in sync* when its phase is within 25 degrees of the common one.
  1. For every total p1 within a small window (15N spectra +-10 degrees, 13C spectra +-20 degrees) the best p0 is found; the smallest |p1| that is as good as the best
     of the window is taken.
  2. Only when fewer than 95 % (15N) / 85 % (13C) of the peaks are then in sync is a larger p1 tried (up to +-60 / +-150 degrees), and it is taken only if it brings at
     least 5 % more of the peaks into sync and raises the weighted agreement clearly; a best p1 at the end of the range is not taken.
  A few peaks (about 5 %) that no common phase fits are left out: they are usually the odd ones a person ignores too. Why: in a 15N-HSQC the amides cover only 7-30 %
  of the 1H width, so p1 is poorly determined there and drifted to 30-40 degrees with the earlier free fit (ICV84: p1 -40.5; now 0, as phased by hand).
* **13C-HSQC: the aliphatic side chains decide the 1H phase.** Only the peaks with 1H <= 3.2 ppm (the methyl / CH2 region) are used; the HA region (3.6-5.5 ppm) is
  given up (it is close to the water and is not what one judges a 13C-HSQC by). A wide p1 search with whole-spectrum scores (the sum of |real|, or the share of
  negative intensity) was tried and rejected: on four 13C-HSQC both preferred a p1 of -60 to -180 degrees even where 0 is right. In the narrow 0-3 ppm range p0 and p1
  trade off (ICV68: 194.6 / -99 by hand and 102.2 / 0 automatic differ by 6 degrees or less at 0-1.3 ppm), so the smallest p1 is taken.
* **How the phases are found (3D).** One dimension at a time: the detected 1H first, then F2, then F1. For a dimension, the cube at the current phases and the cube with
  that dimension + 90 degrees give the spectrum at any p0 / p1 of that dimension; the phase chosen makes the lines most compact (the smallest sum of |intensity| over
  the signal, which counts positive and negative peaks alike; the water is left out). F2 and F1 are searched around both Bruker cases (0 / 0 and -90 / 180). Reading
  the phase of single peaks was not reliable in a 13C dimension (few points per line, NUS, strong diagonal peaks).
  **The detected 1H (F3) is scored on high-passed cubes** (a 0.4 ppm running mean along 1H removed first: a broad tail - urea's wing in 8 M urea, a rolling baseline - does not pull the phase) and **follows the 2D rule** (since 2026-11-26): an HN-detected 3D (a 15N dimension) keeps the total p1 within +-10 degrees, like the 15N-HSQC; a
  13C-edited 3D (13C-NOESY-HSQC, HCCH-TOCSY, (H)CCH-TOCSY) within +-20 degrees and is scored on the aliphatic 1H (<= 3.2 ppm), like the 13C-HSQC. Before, the F3 p1
  of HN 3D drifted to 10-49 degrees (ICV84 HNCACB 28, another protein HNCACB 49); a person leaves it at 0. The F2 / F1 search is unchanged.
* **When it stops.** A 2D: up to 3 rounds while the last correction still moves the chosen peaks by 1.5 degrees or more, then 2 more rounds at 3 degrees. A 3D: the same
  rule for each dimension in turn (the correction measured over the signal). If it still moves, the best phases found are used and you are warned to check them. It
  **gives up** (nothing is written; the reason is shown) when there is no signal or fewer than 3 usable peaks, or (2D) the 1H phases of the peaks do not agree (median
  residual above 15 degrees). In a 2D an indirect dimension that cannot be read keeps the theoretical value (0 / 0, or -90 / 180 with a half-dwell first point; set by the sampling, not by TopSpin), with a warning (a constant-time 13C HSQC: its truncated 13C lines).
* **Always:** the temperature-dependent water referencing (TE of acqus; a warning if acqus has no temperature) and LP and POLY in the final processing. The 1H region:
  the one you set; if none, for an HN-detected experiment the downfield half from 0.3 ppm left of the carrier (4.7 -> 5.0 ppm), else the whole width.
* **The overall sign.** HNCACB-type experiments: CA positive, CB negative. HN(CA)NNH: when the F3-F2 projection shows positive and negative peaks mixed, the diagonal (own 15N) is negative; when it shows one sign only, the major peaks are positive. Other experiments: the major peaks positive.
  When an experiment without a rule has both positive and negative peaks (the minority holds at least 30 % of the height of the strongest peaks), autoProcess stops
  and shows two previews: **A** (major peaks positive) and **B** (flipped); choose one (optionally remembered for this pulse program) or Cancel (nothing is written).
* **Series.** A stacked / interleaved pseudo-3D: the phases of the first plane, used for every plane. hetNOE: phased on the reference. IPAP: phased on the in-phase
  part; the anti-phase part follows with its own offsets.
* **Files.** The one UCSF of the job (its header says "autoProcess"); the record of autoProcess is `PheasantNMR.autoprocess.json` (2D) or
  `PheasantNMR-3D.autoprocess.json` (3D): the phases, the rounds, the peaks used, the temperature, the warnings or the reason it gave up. Your own parameter files are
  not changed. The status line shows the phases of each dimension, the rounds and the warnings.
* **Time.** A 2D: a second or two. A 3D: about 10 full cubes (a NUS 3D is reconstructed each time), about 1-5 min on a GPU; the price of not adjusting by hand.

## 2-1. autoPilot: from spectra to structure

Menu **autoPilot**. Fill in the sequence (the first residue, the tag residues that are not counted), check the template (Project settings), tick the spectra and confirm
their type; for each choose **mine** (your processed spectrum / your peak table) or **autoProcess** / **pick**; choose where to stop (a processing … f structure with 5a,
200 ps). **Start autoPilot** first checks the spectra (types, temperatures, duplicates, what the level needs) and asks when something must be decided (the primary of
duplicates, a spectrum at another temperature); then the steps run one after another. After each step a gate says pass, warn or **hold**: on hold the run waits and a
message appears on every page of the project (*Retry this step*, *Continue anyway* (written into the run), *Stop*). **Stop** works at any time. The results go to
their usual pages (spectra, peak tables, SpinWeave, autoNOE, structures), as if you had pressed each button; what they replace is kept first as
`*.before-autopilot-<run>.json`. Without a template the run stops after the backbone. The gate values are trial values for now (docs/AUTOPILOT.md).

* **Peak lists after the run.** SpinWeave and autoNOE pages show the run's assignment at once; the peak lists of the spectra get the labels only when you press **Save to the
  peak lists** (or *Skip*) in the box that appears when the run is finished - the same as the Write back buttons (each list is copied first).
* **Template with several chains.** The chain that matches the project sequence is used (identical chains of a homo-oligomer: the first), extracted to a file of its own
  (`<name>_chain<X>`) so that no program sees the other chains; *Project settings* shows the chains with their identity to the sequence and lets you choose one.
* **HN 1H region** (start page): the 1H range processed and phased for the HN-detected spectra, e.g. `6.5-12` when a strong line sits near the water (urea at 5.9 ppm);
  empty = automatic.
* **Cores (spectra processed at a time).** Each spectrum runs in its own process, so 8 means 8 spectra on 8 cores (since 2026-11-26; before, the spectra shared about 2
  cores). At most half of the physical cores run spectra (one core each); the other half reconstructs the NUS spectra (IST), shared by those running at the same time
  (16 cores: 8 spectra + 8 for IST; a laptop with 8 cores: 4 + 4). One spectrum at a time gets all cores. The number is also kept within what the free memory holds
  (about 4 GB per 3D); the log says when it was lowered. The longest spectra (NOESY, HCCH-TOCSY) start first.
* **Calibration between spectra (how one spectrum is laid onto another; since 2026-11-26).** Every spectrum is laid onto the reference HSQC (an HN 3D by its (15N, HN)
  projection onto the 15N-HSQC; a 13C 3D by its diagonal onto the 13C-HSQC) the way a person does it: with isolated peaks at very different places.
  1. The isolated peaks of the reference (no other peak within 0.5 ppm heavy atom / 0.05 ppm 1H; ICV84: 130 of 310 15N-HSQC peaks) vote: every peak of the other
     spectrum within the search window (15N +-1.5, 1H +-0.1 ppm; 13C +-5 ppm) gives the offset it would need.
  2. The offset that most isolated peaks agree on (within a third of the matching tolerance) is taken; the known referencing differences (0, and nominal vs DSS 13C
     2.70 / 1H 0.035 ppm) are preferred when as many isolated peaks agree on them.
  3. It is refined on all peaks by the median of the matched differences, repeated until it no longer moves.
  4. Fewer than 3 (and 20 % of the isolated peaks) agreeing: the earlier grid search over all peaks, with the same repeated refinement.
  The change of the offset across the spectrum is computed too (a constant offset has none; a referencing or spectral-width error has). Why: in a crowded HSQC the count of
  matched peaks has two maxima on either side of the true offset, one tolerance apart, and one refinement step can stop half way: ICV84 HNCACB got +0.36 ppm 15N
  (68 matched) where the other HN 3D got +0.24-0.28; with the isolated peaks +0.27 (117 matched), and the HN 3D of ICV84 fall into two tight groups (+0.26-0.27 and
  0.00 +- 0.01 ppm, two sets of experiments). Used everywhere spectra are aligned (`autoassign.sidechain13c.align_offset`: autoPilot picking, SpinWeave side chains,
  autoNOE, rescue).

## 2a. Projects

Pheasant NMR works on **projects**. Start it with `pheasant` (no folder): the page always opens on the **Projects** screen. It also lists the external **Programs** (POKY, Xplor-NIH, CYANA, a Python with OpenMM): found automatically, or *Choose…* the program or its installation folder.

* **New project…**: a name, where the project folder is made, optionally the sequence and a template structure; *Choose…* opens the folder window, where *+ New folder…* makes a folder for your projects. The Projects screen also shows **This computer** (cores, memory, GPU, disk space, Python) (also later: project menu > *Project settings*; the pages start with them) (*Choose…* opens a folder window), and the data folders (*+ Add a data folder…*: click through the folders; a folder that holds experiment folders shows how many). Tick the experiments to use. The project folder is new; the experiments are linked into it as **A-10, A-11, B-32 …** (A, B: the data folders, at most ten; the number is the experiment's own) and shown in the sidebar with a coloured letter. **The data folders are only read**: everything Pheasant makes (processed spectra, peak tables, SpinWeave, autoNOE, structures, exports) is written into the project. What Pheasant made of an experiment before is copied in.
* **Later** (a new measurement, months later): the project menu (top left, the project's name) > *+ Add experiments*.
* **Use a data folder as a project…**: a folder of experiments that you used with Pheasant before becomes a project as it is (its results stay where they were).
* **Moving a project** (2026-12-13): a project made of several data folders keeps its raw files as links to the data folders. When you open it and a data
  folder is not where the project saw it last, Pheasant asks for each such folder: give the folder that holds its experiments now (checked: same experiment
  numbers, pulse programs, dates and field; a folder found nearby is offered but must be confirmed), or **Remove** the folder from the project (its jobs move to
  `PheasantNMR/removed/`; the raw data are not touched; its letter is not used again). Nothing changes until you press **Relink**. When only the project folder
  moved (every data folder still where it was), the links and the paths written in the project are updated without asking.
* **Export… / Import a project…** (Projects page; also the project menu > *Export this project…*): one `.pheasant.tar` file, kept in `<project>/export/` or a
  folder you choose. *With the raw data*: the experiments of the project are packed in `_raw/` of the project, and the import needs nothing else. *Results only*:
  the raw data stay out; after the import you give where the data folders are (as above). A data folder used as a project is exported whole. The archive never
  holds links to places outside the project; the import makes a new folder named as the project and refuses an existing one.
* **Projects** (project menu): the list of your projects; open another one. *Remove from list* forgets a project without touching its files. *Info*: the data folders, where each job comes from, and what differs between them (spectrometer field, temperature, dates: spectra are calibrated against each other before they are compared, but a temperature difference moves amide peaks unevenly).

The row of menus at the top holds everything else (inside a project there is no banner, so the spectra keep the whole width): **Data** (processing 1D / 2D / 3D, series, DOSY, 4D, experiment information), **Peaks** (2D view and picking, 3D picking and strips, the peak table), **Assignment** (SpinWeave, CNNShift, S2CS), **NOE and structure**, **Automation** (autoPilot, autoNOE and structure, autoRelax, autoCSP-Kd, auto-HDX, auto-dδ/dT), **Analysis** (overlay, CSP, Kd, relaxation, ModelFree, ratios, IPAP, 1D stack, results) and **Export** (Sparky / POKY, peak lists, Table 1 and deposition). Long explanations are folded to one line with a **?** in front; **Help / about** at the top right opens them all.

**Export to POKY**: `poky/` in the project folder, one `.save` per processed spectrum (with its peaks and assignments) and a `.list`; with the project file `.proj`, POKY opens everything at once (File > Open the `.proj`).

## 2b. Analysis tab (overlay of spectra)

For titrations and temperature / time series: **Analysis** shows several `.ucsf` spectra on top of each other. Tick the spectra to overlay (the list
contains every `.ucsf` in the project folder and its experiment folders; any other file can be added by its full path), put them in order with the
arrows (the order sets the colours: first = start of the colour scheme), choose a **colour scheme** (Red → Blue, Rainbow, Viridis, Plasma, Light → dark
blue, Orange → purple, Green ↔ magenta; *reverse* flips it; the colour box of a spectrum overrides it) and the contour settings. *Levels are relative to
each spectrum's noise* compares peak positions; *absolute* uses the same level for all spectra (noise of the first), which also shows intensity changes.
Zoom with the wheel, pan by dragging, double-click to reset. **Save PNG** exports the picture; **Save analysis** stores the set and the view in
`<job>/PheasantNMR/analysis.json` (one per experiment). Spectra of different nuclei can be added but are drawn on the axes of the first one (a note is shown).

**Figures.** *Save PNG* and *Save PDF* (2D view and Analysis) write a clean figure of the spectrum (the PDF is vector, suitable for editing in a drawing program; text uses Helvetica, special
characters such as δ or → are replaced by plain letters). The figure always uses light colours.

### Titration and relaxation (peak tracking)

Switch *Analysis* from *Overlay* to **Titration** or **Relaxation**. Order the spectra (the first is the reference: the free state, or the shortest delay), type the
ligand concentration (µM) or the delay (ms) of each, then click a peak. Each spectrum gets a small box with the tracked position; if a peak is traced
to a wrong neighbour, click its true position inside that box. For titrations the plot shows the CSP against the ligand concentration with the 1:1 fast-exchange fit
(Kd and Δδmax, errors from the fit; give the protein concentration, dilution is ignored); for one shared Kd of several peaks use the **Global fit** (section *CSP and Kd*). For relaxation the plot is intensity against delay with
I0 exp(-t/T). **Pick & fit all peaks** picks every peak above a threshold (× noise) in the first spectrum, traces them all and fits each: the table lists the results (click a header to sort) and the bar plot shows one
result for all peaks (e.g. CSP max or Kd against peak number); *Export table* writes a CSV. Peaks are identified by position only (no assignments). Check the rows marked "lost" or "⚠ fit" in their boxes before using the numbers.
Peaks that move a lot (more than a few times the search radius per step): give the end position of the peak — **shift+click** it in the last spectrum of the overlay, or click it inside the last small box, or press **Auto tail**
(it takes the nearest peak that is new in the last spectrum, i.e. absent at that place in the first). The spectra in between are then traced along the straight line between the first and the last position, which is the path of a peak in fast exchange. *match first <-> last* in
*Pick & fit all peaks* does this pairing for every peak that vanished from the first spectrum and appeared in the last. A peak moving through a crowded region can still be mis-traced: look at its boxes (centred on the traced position, with the trajectory) and at "⚠ fit".
Limits: tracking follows the nearest maximum, so it fails for slow or intermediate exchange (broadening, disappearing or splitting peaks) and for crowded regions —
watch the warnings and the boxes; the fits assume the same sample concentration in all spectra (use the intensity plot to see dilution or broadening). α = 0.14
is the consensus weighting of 15N against 1H for amides (Williamson, Prog. NMR Spectrosc. 2013); the prefactor of the formula differs between papers (option provided); a glycine-specific weight is not applied.

### CSP and Kd: the equations

The chemical shift perturbation of a peak is its distance from the first (free) spectrum, the shift of the heteronucleus weighted against 1H:

`CSP = sqrt( dH^2 + (alpha * dX)^2 )`   (ppm; X = 15N or 13C; with the *1/2 prefactor*: `sqrt( (dH^2 + (alpha * dX)^2) / 2 )`, the 1/N of `sqrt( sum (alpha_i d_i)^2 / N )` with N = 2 nuclei: it changes the scale of the CSP, not the ranking and not Kd)

* **alpha follows the indirect nucleus of the spectra.** **15N: 0.14**, the consensus value for amide 1H-15N (Williamson, Prog. NMR Spectrosc. 73, 1-16 (2013); some proteins fit better with 0.2 to 0.21). **13C: about 0.2** for methyl 13C and 1H-alpha / 13C-alpha peaks (manual of CCPN Analysis, *Titrations*: "for 13C methyl titrations you might expect an alpha value of around 0.2"). For aromatic or carbonyl 13C and other nuclei **no value was found in a source**: Pheasant NMR gives no default and you set it. The same sources say that no value is theoretically justifiable. A value you type (or a saved one that is not the default of the nucleus) is kept.
* **Kd** is the same for 15N and 13C: the CSP of each peak is fitted to a 1:1 complex in fast exchange, `CSP = CSPmax * [PL] / [P]`, `[PL] = ( (P + L + Kd) - sqrt( (P + L + Kd)^2 - 4 P L ) ) / 2`, P and L the **total** concentrations of protein (the box *[protein]*, **empty until you enter it**: it is not in the data and no Kd is fitted without it; the value used is written with the result) and ligand (the box of each spectrum); the same P is used for every spectrum, dilution is ignored. Only alpha, and so the CSP and CSPmax, depends on the nucleus.
* **Global fit** (the button beside *Fit all again*, titration mode; *Select all* / *Unselect all* check the peaks that take part). The **1H shift change and the heteronucleus shift change of every checked peak are fitted together to one Kd**, each with its own maximum shift (of either sign): `delta_i(L) = delta_max_i * [PL]/[P]` for every series i. This is the method that gave the smallest error in Hobbs, Drant and Williamson, J Biomol NMR 76, 153 (2022) (all shifts fitted simultaneously to a single Kd; fitting each nucleus alone and averaging gave a larger Kd and needed arbitrary filtering). The shifts are the positions in the spectra relative to the first one, in ppm; a point where the peak was not found is left out. *Weights*: **N x alpha** (default: the heteronucleus residuals are multiplied by alpha, so that both nuclei weigh alike, as in the combined CSP) or **ppm** (as measured: the 15N shifts, which are several times larger, then dominate); the paper does not say which weighting its fit used, both are offered. The error of Kd is from the fit, scaled by the residual variance (there is no uncertainty of the single positions). The result box gives Kd, the number of peaks and shifts, **alpha from the data** (the median of |delta_max 1H| / |delta_max X|, the way the paper determined it) and the peaks that fit worst; **the global curve is drawn dashed in the plot of every peak** and, with all the data divided by their maximum shift, in the box below the fit text; *Uncheck the worst and fit again* drops the peaks whose relative rms is above median + 3 MAD. It needs [protein]. One Kd for all the peaks assumes that they report the same binding event: the paper found that residues do differ (a likelihood-ratio test preferred a Kd per residue), so the global Kd is the common value and the worst-fitting peaks are the ones to look at.
* **Not checked:** the global fit against a reference Kd (the known-Kd check is on synthetic data: 25 peaks, Kd recovered within 8 %, signs found; since then the author has run 3 CSP titrations and 1 Kd on real data, see section 8); the 13C value against a real 13C titration; the weight for aromatic and carbonyl 13C; one alpha for a 13C-HSQC with both methyl and other 13C peaks.

### Fits and what is saved

The fits of all peaks (the table, the results plot) are made by themselves: when the peaks are tracked, when you change a delay or a concentration, add or remove a spectrum, or change the model (after a short pause), and again when a saved analysis is opened. With *Auto-save* ticked a finished fit is saved at once; *Save analysis* saves the same. `analysis.json` of the job holds the selection, the delays, the peaks (positions, corrections, labels), the **fit model** and the **fit result of each peak**; the saved values are shown when the analysis is opened and replaced by the fit that is run again on the data, which must give the same numbers unless something changed.

### Figures of the analysis, part by part

**Figure dialog (2026-12-13).** Every *Save figure…* / figure button opens the same dialog: format **PNG** (300 dpi), **PDF** or **SVG** (vector; SVG keeps
the text editable); **width** as on screen, single column 85 mm, 1.5 column 120 mm, double column 180 mm, slide (16:9) or custom mm; **height** the plot's
proportions or custom mm. A plot (spectrum, overlay, curves) is drawn again at the chosen size; a layout of many panels (insets, fit-curve grids) is scaled
to the width. The sizes are the real sizes on paper (12 px text on the screen is 9 pt in the figure). Figures are drawn on white. Strips (3D picking and
strips) are saved as PNG.

**Strips in sequence order (2026-12-13).** On the strip page, *sequence order + connectivity* puts the strips in the order of the sequence (from the
project's SpinWeave assignment) and draws the walk: residue i-1's CA / CB / CO / HA (as the spectrum shows them) from its strip to the next residue's strip.
A solid line joins two picked peaks; a dashed one has the assigned shift at one end (no peak there in this spectrum); "gap" marks a break in the sequence.

The **Figures** block of the Analysis tab writes each part of an analysis as its own file, in the light theme:

* **Overlay**: the overlaid spectra as drawn (zoom and contour levels of the screen). *size*: as on screen (proportions of the plot, PNG at twice the screen size), single column (85 mm), double column (180 mm; both with the proportions of the 2D view) or a 16:9 slide; the PNG of the fixed sizes is 300 dpi.
* **Insets**: the small windows around a peak, one per spectrum, in the colour of that spectrum, with the trajectory of the peak (dots), the position in the first spectrum (dashed cross), the label, the delay / concentration and the shifts. *peaks*: the selected peak (up to 6 per row), or all peaks (a row per peak, up to 30 peaks and 12 spectra).
* **Fit curves** (titration and relaxation modes): the data points with the fit curve of the selected peak or of all peaks (3 per row, up to 30), with Kd (± error, uM, dmax) or R (± error, s^-1); the fit is run again for each peak when the figure is made, as in the table.
* **Results**: the plot of all peaks (bars, dots or line, as set above it).

*format*: PNG, or PDF (vector, one page). Tables stay as CSV (*Export CSV*, *Export table*) and the peaks as a Poky `.list`. Not done: a composite figure (overlay with insets and the fit curves in one layout).

## 2c. Modes, 1D, solvent, series, peak lists

* **Mode bar**: *Process* (Phase and 2D view tabs; 1D spectra are processed in the Phase tab), *Series* (Process with the *Series* block opened: stacks of planes; IPAP and hetNOE parts appear in the 2D view menu),
  *Overlay*, *CSP*, *Kd*, *Relaxation*, *Ratios* (was *hetNOE*), *Peaks* (Analysis presets: see 2b; *CSP*, *Kd* and *Peaks* are the same analysis and will be merged, see `TODO.md`).
* **Home folder** (header): choose a folder of experiments or of `.ucsf` files; the sidebar lists its experiments or files.
* **1D**: open a 1D experiment; the Phase tab shows the spectrum. *Auto phase* (ACME) is a starting point: check it, and phase by hand for spectra that are almost only solvent. Tick POLY direct for a baseline (*Show baseline* previews it),
  *Save 1D* writes `<job>/PheasantNMR/<n>-1D-PheasantNMR.txt` (ppm, intensity) and `PheasantNMR.params`; PNG / PDF give a figure. Window: exponential (lb, default 0.3 Hz) or sine bell; the first point is scaled by 0.5.
* **Solvent**: the header shows the declared solvent (a warning mark when the spectrum contradicts it; hover for the details). The solvent is only reported; to reference on a residual solvent signal type where it is seen and where it should be in the Referencing panel.
  literature shift and moves the axes (and 15N / 13C) accordingly. `pheasant solvent EXP` prints the evidence. A weak residual signal in a highly deuterated solvent is normal and is not an error.
* **hetNOE**: an interleaved experiment (`ser` has 2 x TD1 rows) holds a saturated and a reference spectrum. *Process* makes both; **which recorded FID class is the saturated one is decided from the data** (the saturated spectrum has the lower peaks; phase-independent, peaks picked on the higher spectrum) and can be **set by you** in *Heteronuclear NOE (interleaved)* (`auto` / `even` / `odd`; `pheasant process --noe-sat`). The status line says what was decided and why, and warns when the NOE ratio is above 1 (unphysical for backbone amides). A plain experiment of the same pulse program (for example one of the two files written by TopSpin's `split`) is an ordinary 2D data set. In *hetNOE* mode choose the two spectra; the **reference and saturated roles are assigned explicitly** (boxes *reference* / *saturated* with a *Swap* button): from the file names (`-REF-` / `-NOE-`, `reference` / `sat`), else from the peak heights, else the first is the reference; the page says which basis was used. Pick all peaks and read the ratio and its error (from the noise of the two spectra). Values below 0.3 or negative indicate flexible regions or low signal-to-noise.
* **Series of planes** (pseudo-3D, e.g. `hsqct1etf3gptcwg3d` / `hsqct2etf3gptcwg3d`): the plane count is found from the delay list in use (`lists/vd/<VDLIST>`, `lists/vc/<VCLIST>`, or a `vdlist` / `vclist` file in the experiment folder) or from the size of the third dimension (`acqu3s` TD), and the **row layout** (one after the other, or **interleaved**: plane k = rows k, k+n, k+2n ...; the T1 / T2 relaxation experiments are interleaved) is found in this order: `NBL` in `acqus` equal to the number of planes means interleaved (certain); else the layout whose plane intensities follow the delay values wins (Spearman correlation with the delay list: the physical test); else, for `hsqct1 / hsqct2 ... 3d` relaxation programs with `TD` of `acqu3s` equal to the number of planes, interleaved; else `NBL` 1 with `TD` of `acqu3s` equal to the number of planes means one after the other (a real 3D). `TD` of `acqu3s` = planes is not a rule of its own: the relaxation experiments have `TD3` = 12, `NBL` = 1 and are interleaved (delay test rho -0.8 to -1.00 for the interleaved layout). The *Series* block shows what was found and on what basis, and you can change the layout and press *Apply*. A found delay list is checked against the number of planes and the page says so. Loop counters (`vclist`) are converted to ms with a two-column `*time*` file in the experiment folder (counter, seconds; for example `T2-time`), else they stay counts. **Phase on plane 1: *Process* applies the same parameters to every plane.** In the 2D view look at the planes **one by one** with the *Spectrum* list, the ◀ slider ▶ or the left / right arrow keys (the label shows the delay); *same contour levels for all planes* (default) keeps the levels of plane 1, so the intensity change with the delay is visible. See `SERIES.md`.
* **What *Save* (Analysis tab) keeps**: the selected spectra with their delays / concentrations and colours, the display settings and mode, and the peaks: positions (after any move), assignments, residue numbers, the name of the loaded list, the original positions of the file, the applied shift and the x-axis choice. It is written to `<job>/PheasantNMR/analysis.json` of the open experiment when you press *Save*, and **automatically** when a peak list is loaded or moved (*Move list*, *Undo move*; other edits such as labels or hand-moved peaks need *Save*). It is restored when the experiment is opened again. An analysis saved in the project folder by older versions is read when the experiment has none.
* **Plot of all peaks** (below the table, for relaxation, peak ratios, CSP and Kd; bars, dots + line or dots, see 2h): *x axis* = *peak number*, *residue number*, or the peaks sorted by 15N / 1H shift. By residue, each bar sits at its residue number (gaps stay visible, several peaks of one residue are drawn side by side, peaks without a residue number are listed in a note); this is the default when at least half of a loaded list has residue numbers (the first number of the assignment: `M1N-H` -> 1, `Thr23N-H` -> 23). Clicking a bar selects that peak.
* **Batch processing** (*Process selected…*, under the 2D view next to *Copy parameters…*; `pheasant batch PROJECT --exps 31-40 --from 30`, also `--like EXP` for the same pulse program, `--params FILE`, `--overwrite`): for a series of the same experiment recorded one after the other (time, temperature, titration). Choose the parameters (the Phase-tab settings now, or the saved parameters of an experiment: these are used for **every** selected experiment, so phase one spectrum first) and the experiments. Each is processed like *Process* + *Save .ucsf* and gets its spectrum and a `PheasantNMR.params`; an older `PheasantNMR.params` is kept as `PheasantNMR.params.previous`. Recognised from the files: plain 2D (`<n>-PheasantNMR.ucsf`), stacks of planes (plane count and row layout detected per experiment, `<n>-pNN-PheasantNMR.ucsf`), hetNOE (NOE and reference) and IPAP (IP, AP, upfield, downfield); 1D is skipped. An experiment that already has a spectrum is skipped unless *overwrite* is ticked; a failing experiment is reported and does not stop the others. The progress is shown while it runs.
* **Transfer assignments from job (experiment) xx to this spectrum**: in the peaks box choose *assignments from* **the job** and press *Transfer to this spectrum*; the assignments of that job are put on the spectrum that is selected (the first one if several) and snapped to the **nearest** maximum within ±0.04 ppm 1H / ±0.4 ppm 15N. A report says how many peaks found a maximum, which did not, and which pairs share one maximum (close peaks that merge in the target). A job *has assignments* when you pressed *Save assignments of this job* (writes `PheasantNMR-assignments.list` in its folder), or when the saved Analysis (*Save* in the Analysis tab) was made on its spectra and its peaks carry assignments; the menu then lists it as "job 12: 59 assigned of 62 peaks". Peak list files in the folder are listed after the jobs. If the target is offset from the source job (referencing, temperature, pH) use *Check for a systematic shift* and *Move list by these values* (2e). Nothing is moved automatically. Example: one spectrum was offset from another by -0.054 ppm (1H) and -0.078 ppm (15N).
* **Peak lists**: *Choose peak list…* opens the system file window (Sparky / POKY `.list`, CSV / TSV with 15N / 1H or w1 / w2 columns; "or type a path on the server" is the fallback) and snaps the list positions to the maxima of the first spectrum; an optional shift check follows (2e); *Export .list* writes the picked peaks for Poky.

## 2d. Relaxation models, hetNOE ratio (interleaved data and peaks: see 2e)

* **Relaxation** (Analysis, mode Relaxation): the *model* menu offers `a*exp(b*t)`, `a*exp(-R*t)+c`, saturation recovery `a*(1-exp(-R*t))` and inversion recovery `a*(1-k*exp(-R*t))`. Every spectrum with a delay is fitted (0 ms included); the result lists the points used.
* **hetNOE ratio**: mode *Ratios* (*Peak ratios: experimental / reference*), select the two spectra (any order; check or set *reference* / *experimental*, the saturated one for the NOE), pick or load a peak list, press *Compute* (or `pheasant noe REF.ucsf NOE.ucsf LIST`; `--auto` accepts the two files in any order and decides which is the reference). The position is found in the reference and the same point is read in the NOE spectrum.

## 2e. How Pheasant NMR handles interleaved data, hetNOE, IPAP and peaks

The rule behind all of it: **the order of FIDs in a `ser` is not taken from the pulse program text; it is checked against the data, and what was
assumed is shown to the user** (status line, Series block, `PheasantNMR.params`). Everything below can be overridden by hand.

### Pseudo-3D stacks (T1 / T2 relaxation, `hsqct1etf3gptcwg3d`, `hsqct2etf3gptcwg3d`, ...)

* **Plane count.** From the delay list in use (`VDLIST` / `VCLIST` in `acqus` -> `lists/vd/<name>` or `lists/vc/<name>`, or a `vdlist` / `vclist` file in the
  experiment folder), or from the size of the third dimension (`acqu3s` `TD`) when `ser` has exactly `TD(F2) x TD(F3)` rows.
* **Delays.** `vdlist` / `vplist` values carry `m` / `u` / `s` and are read in ms; **a value without a suffix is read as seconds** (a T1 list `0.010 0.960 1.200` is seconds; the pages say when a list has such values, and the Relaxation tab lets you change the delays and choose ms or s for typing them). `vclist` holds loop counters: they are converted to ms with a two-column
  file whose name contains `time` in the experiment folder (counter, seconds; for example `T2-time`: 1 0.01568 ...), else they are converted with the loop delay that the pulse program documents (`;d31: length of single cpmg loop`, marked *derived*; if there is none they stay counts). For the T2
  program the factor is the length of one CPMG block (`D31` in `acqus`, 15.68 ms on the NEO 850). A list file in the folder whose number of values differs from the number of planes (for example 10 values, 12 planes) is **not** used. For a relaxation-type stack Pheasant NMR says what it found: *found, N values for N planes* (green line under the plane selector of the 2D view and in the Series text), or a **warning** when the list does not fit, when `acqus` names a list that the folder does not hold (older TopSpin does not always keep it with the data) or when there is none; *Process* repeats the warning in its status line. The delays are then not known and the planes get no time. The delays are **detected, not guaranteed: check the
  labels** (`plane 6  (94.08 ms)`).
* **Row layout.** One after the other (plane k = rows k*m ... (k+1)*m-1) or **interleaved** (plane k = rows k, k+n, k+2n ...). The temperature-compensated relaxation
  experiments are interleaved: the loop runs through all delays for every t1 increment. Read with the wrong layout every plane contains the first few t1 points
  of all delays (all delays overlapped, many replica peaks). **The layout is read from the acquisition:** `NBL` in `acqus` equal to the number of planes means interleaved (every t1 increment stores NBL FIDs, one per list value); `NBL` 1 with `TD` of `acqu3s` equal to the number of planes (a real 3D) means one after the other. All 25 stacks of the test data are decided this way. Only when neither applies, with a delay list the layout whose plane intensities (energy of the first FID points) follow the
  list values (Spearman rho) is chosen: on the two real experiments rho = -1.00 and -0.83 for the true layout, +0.24 and +0.02 for the other. Without a list a
  weaker test (peak count and signal-to-noise) is used and reported as less reliable; layout 1 is the default when nothing is convincing.
* **One set of phases.** The Phase tab works on plane 1; *Process* applies the same parameters (phases, window, extract region, POLY, LP) to every plane.
* **One by one.** In the 2D view: the *Spectrum* list, the arrow slider, or the left / right arrow keys. *Same contour levels for all planes* (default) keeps the
  lowest contour of plane 1 (in the noise of plane 1), so the decay with the delay is visible. Plane 1 is often the weakest or inverted one: judge phases on a later plane.
* Not automated: fitting R1 / R2 of both experiments in one go; stacks without a delay list (the layout is then a weak guess).

### Heteronuclear NOE (`hsqcnoef3gpsi`)

* **Interleaved or not.** An interleaved experiment has 2 x TD1 rows (a saturated and a reference FID for each echo / antiecho state). An experiment of the same
  pulse program with TD1 rows (for example the two spectra TopSpin's `split` writes) is an ordinary 2D data set.
* **Which class is saturated.** The recorded even and odd FIDs are processed as two echo-antiecho data sets with the same parameters. The saturated spectrum has the
  *lower* peaks (1H-15N NOE of backbone amides is below 1). The decision uses phase-independent magnitudes, picks the peaks on the higher of the two spectra
  (> 30 x noise, 5 x 5 local maxima) and takes the share of peaks that are higher in the even class: >= 80 % or <= 20 % is "clear", 65-80 % "probable"; with less evidence, or
  fewer than 8 peaks, the default of this lab is used (even = reference). On 7 real sessions it was "clear" every time (97-100 %), NOE / reference 0.73 (600 MHz) to 0.86 (850 MHz).
  The setting *saturated FIDs* (`auto` / `even` / `odd`, `pheasant process --noe-sat`) overrides it, and the status line says what was decided and why.
* **Ratio of a peak list (Analysis, mode *Ratios*).** The *reference* and the *experimental* (for the NOE: saturated) spectrum are assigned explicitly (never by list order): from the file names
  (`-REF-` / `-NOE-`, `reference`, `sat`), else from the peak heights (the lower one is saturated; assumes equal scans and receiver gain), else the first is the
  reference; *Swap* exchanges them and the page names the basis (and flags a conflict between names and data). Each peak is looked up in the reference
  spectrum (strongest point within +-0.3 ppm 15N and +-0.03 ppm 1H of the list position) and the *same point* is read in the saturated spectrum; ratio = saturated / reference,
  error from the noise of both spectra (median |x| / 0.6745). A median above 1 is reported as probably swapped (unphysical for backbone amides).
* Not checked: a real assigned peak list, sessions where the even class is the saturated one (none seen), R1 / R2 interleaved with hetNOE.

### IPAP (`hsqcf3gpiaphsiwg`)

* **Processing.** `ser` holds groups of four rows [X_cos, Y_cos, X_sin, Y_sin]. X + Y and X - Y are the in-phase (IP) and anti-phase (AP) data; the one that is strong at t1 = 0 is IP.
  IP is processed with your phases, AP with the same phases plus offsets (default -90 deg in F2 and +90 deg in F1, because an AP spectrum is 90 deg away from IP in both
  dimensions; adjustable). The two components of the doublet are IP + k*AP and IP - k*AP (k = 1 by default); they are named *upfield* / *downfield* by the mean 15N
  position of their strongest points. Saved as `<n>-IP|AP|up|down-PheasantNMR.ucsf`.
* Not checked: the saved IPAP `.ucsf` files in Poky; the adjustable offsets and k depend on the pulse program.

### Found peaks

* **Where peaks come from.** (1) *Click* in the first spectrum: the strongest point within +-0.06 ppm 1H and +-0.6 ppm 15N of the click, refined with a parabola. (2) *Pick all*: every point that is higher than all 24
  neighbours of its 5 x 5 window and above N x noise (N = 20 by default, noise = median |x| / 0.6745), sorted by height, at most 400, optionally only in the visible window.
  (3) *Choose peak list…*: a Sparky / POKY `.list` or a CSV / TSV chosen in the system file window (the browser reads the small file and sends its text to the server, so the file does not have to be on the server); positions are snapped to the strongest maximum within +-0.04 ppm 1H / +-0.4 ppm 15N of each list position and the assignments are kept (residue numbers are parsed from them).
  (4) For IPAP and hetNOE the partner point is derived from the first one as described above.
* **Following a peak through a series** (titration, temperature, relaxation). Spectrum by spectrum: the search window (0.05 ppm 1H x radius, 0.5 ppm 15N x radius; *radius* setting, default 1) is
  centred on the previous position plus 0.6 of the last step, so a drifting peak is followed; a peak that is not found keeps its last position and is flagged as lost. If you also place the *last*
  position (shift-click), the peak is followed along the straight line between first and last position (fast exchange). *Pick all* with *match* pairs peaks that vanished from the first spectrum with
  peaks that appeared in the last one (nearest first, within 20 normalised units of 0.05 ppm / 0.5 ppm).
* **A list from another spectrum can be offset (optional check).** After a list is loaded a box shows its name and size and a button **Check for a systematic shift**. Nothing is moved by the check. It compares the list with the first
  selected spectrum: local maxima of the spectrum (5 x 5, above 10 x noise, parabola-refined) are paired with every list peak within +-0.15 ppm (1H) / +-2 ppm (15N); the displacement on which the largest number of *different* list peaks agree
  (within 0.02 / 0.2 ppm) is taken and refined as the median displacement of the peaks that find a maximum. It is reported as a shift only if it matches at least 25 % of the peaks (and 5), more than 3 above the best of 300
  random shifts in the same window, and at least 10 % of the peaks more than at zero shift; otherwise the page says so ("no clear systematic shift", "the list already fits"). If a shift is proposed, the two boxes
  &Delta;1H / &Delta;15N hold it (edit them if you like) and **Move list by these values** applies it to every list position, then snaps the peaks again; **Undo move** restores the positions of the file. The shift is one common translation (referencing,
  temperature, pH ...), not a scaling and not a per-peak correction, so peaks that move individually between two states are left to the tracking. Command line: `pheasant peakshift SPECTRUM.ucsf LIST [-o MOVED.list]`.
  When the offset is smaller than the snapping window the peaks usually find their own maximum anyway; the check matters for larger offsets (test: 0.05 ppm / 1.0 ppm: 0 of 60 peaks on their own maximum before, 58 after).
* **What a peak is here.** A height read from the processed real data at the grid point (not a volume, not a fit of the line shape). Noise ridges, t1 noise streaks and the water ridge give peaks too: **check the picked peaks**; overlapped peaks are not resolved; assignments are not made by the program.
* **Peaks outside the program.** The hetNOE command (`pheasant noe`) take any Poky / CSV list; `Export .list` writes the picked peaks back for Poky.

## 2f. Where Pheasant NMR keeps its files, and the peak list (0.4)

For every experiment (job), e.g. `12`, everything Pheasant NMR writes is in `12/PheasantNMR/`:

| File | Content |
|---|---|
| `12-PheasantNMR.ucsf`, `12-NOE-PheasantNMR.ucsf`, `12-IP-PheasantNMR.ucsf`, `12-p01-PheasantNMR.ucsf` ... | processed spectra (UCSF, open in Poky) |
| `PheasantNMR.params` | processing parameters and display settings, readable `key = value` text |
| `PheasantNMR-assignments.list` | assignments saved for the job (Poky list) |
| `index.json` | what each spectrum is (plane and delay, NOE / REF, IP / AP ...), Pheasant NMR version, parameters it came from |

The Analysis of the project folder is `<project>/PheasantNMR/analysis.json`. Raw Bruker files are not touched. Files that older versions left loose in the
experiment folder are still read; a bar in the 2D view tab (or `pheasant migrate PROJECT --dry-run`, then without `--dry-run`) moves them.

**Peaks in the 2D view.** A cross marks every peak of the list, with optional labels (assignment, or residue number only); *show peaks* and *labels* are
remembered in the browser. Hover for the assignment; click a cross for the position, the intensity, the highest point within ±2 points and close neighbours.
There is **one peak list for the 2D view and the Analysis / Relaxation tab**: when a spectrum is shown, the Analysis starts in the background (it restores
the analysis saved for this experiment, loads the processed spectra of the experiment from its `PheasantNMR` folder, and fits), and the 2D view draws exactly
the positions the Analysis uses. If the experiment has no saved analysis, **its own** assignment list is used. **Peaks are never copied from another experiment by themselves** (other experiments have other peaks); to use the peaks of another experiment, take them yourself: *assignments from ...* in the peaks box (or the Peaks tab, section 2p).
*Peak list…* reads a Sparky / POKY list or CSV into that list. **Systematic shift** (referencing, temperature, pH): *Check for a systematic shift* compares
the list with the spectrum shown (also an unsaved one), tries several noise thresholds so that noise maxima do not hide a real shift, and only proposes a
value; nothing moves until *Move list*; *Undo move* restores the file positions. The shift is saved with the experiment. Re-processing with a different
referencing can move the spectrum against a saved list: check the shift again.

**Opening the Analysis tab** loads the processed spectra of the open experiment by itself when no saved analysis supplies them (planes with their delays).
A saved analysis that belongs to other spectra is not loaded over them, and **neither are its peaks** ; the message says that it exists and how to take its peaks.

**Water for the ppm referencing.** The water is taken at the carrier, which is normally the centre of the spectrum (O1 is set on the water), and moved to its shift at the temperature of the experiment. No peak is searched for: if the carrier is not on the water, type where the water is seen. For anything other than water (another solvent, an internal standard) type *peak seen at* and *peak should be*.

## 2g. Uniform 3D, auto-save, info line and marks

**3D (uniform, HN-detected).** An experiment whose `ser` holds the full TD2 x TD3 grid (rows = `i3 * TD2 + i2`, cos / sin rows in both indirect dimensions) opens with two tabs, *Process 2D* and *Process 3D*. Processing follows the NMRPipe recipe
(1H: SOL SP ZF FT PS EXT; 15N: LP SP ZF FT PS REV; 13C: LP SP ZF FT PS; then, if POLY is on, the baseline of every line of the finished cube in 1H, 15N and 13C), with the group delay of the 1H dimension kept in the FID and removed by a phase after the FT, as NMRPipe does.

1. *Process 2D*: choose the plane to phase, with the ordinary phasing tools: **1H x 15N** (first 13C point; 1H and 15N phases and the orientation) or **1H x 13C** (first 15N point; the 13C phase). The 1H settings (p0, p1, range, SOL) are **shared** by the two planes:
   what you set on one is there on the other and is what the cube uses.
2. *Process 3D*: *Process 3D* makes the cube (about a second with LP and POLY off; a minute or two with them on, with a progress bar). The three projections (largest value along an axis) are shown side by side; a click opens one in the large view. Planes are available afterwards: the **Plane** slider under the two contour sliders browses the F3-F1 planes (1H x 13C at a 15N shift; the 15N ppm is written beside the slider and on the spectrum); step with the slider, the arrow buttons or the left / right keys (PgUp / PgDn: 10 planes). Other plane types (F3-F2, F2-F1) are chosen in the *3D cube* menu; a plane opens at the strongest one. The contour level, the level spacing and the zoom stay as set while you move through the planes. All planes use one contour scale (noise and maximum of the whole cube). Click a point for its row and column traces.
   *Phase on slices...* works on the 1H x 15N and 1H x 13C views: click a peak, set p0 / p1, *Process*, and the cube is processed again. For a **NUS** cube there is a second way to lengthen the 15N and 13C time domains: the **time domain** setting next to the IST settings (x1.5, x2) uses the time domain of the reconstructed sparse spectrum beyond the data and needs no LP; use it instead of LP, and prefer it for spectra with many peaks per line (HCCH-TOCSY), where LP of order 8 produces ringing. Neither LP nor the extension adds information: both extend the signal by a model, so a spectrum with too few sampled points stays poor and only looks sharper. Compare with *as acquired* (zero fill), and acquire more points rather than rely on the extension. Peak widths and heights change with it, which matters for quantitative use (NOE intensities). Tested so far on synthetic planes and on one real 3D only. After processing a NUS 3D the page also tells you when the sampled points look too few for the number of peaks (a note below 6 sampled points per peak, a red warning below 3; the count of peaks is an estimate, a wrong phase or ringing raises it): in that case the cube cannot be rescued by LP or by the extension, compare with *as acquired* and acquire more points. Check everything with **LP and POLY off**, then switch them on for the final cube. **POLY** is the last step, done on the finished cube along 1H, 15N and 13C (as `POLY -auto` after the last FT in NMRPipe); choose its order (1 = a straight line, the default; 2; 4) next to the check box. A higher order follows a curved baseline but needs more baseline points: on the short indirect dimensions (64-256 points) use 1 or 2.
3. The cube is **not saved by itself**: when processing is done *Save cube* turns blue and the line says it is not saved. It writes `<job>/PheasantNMR/<n>-3D-PheasantNMR.ucsf` (13C x 15N x 1H) and `PheasantNMR-3D.params.json` (both planes, REV / LP / POLY); *Save parameters* writes only the latter, and the parameters come back when the job is opened again.
   `pheasant process EXP -o cube.ucsf` does the same from the command line.

*15N orientation (REV).* Nothing in the acquisition files says whether the 15N dimension comes out mirrored, and it differs between experiments, so *auto* decides it from the data: the H-N plane of the first 13C point is scored with protein 15N statistics (amide shifts around 120 ppm) in both orientations;
the finished cube is checked again and a warning shows if it looks mirrored. It can be set by hand. The first 15N window point is halved (`c = 0.5`); with 1.0 every strong peak gets a pedestal along 15N that only POLY removes.

*NUS.* A non-uniformly sampled 3D (`ser` has only the sampled points, `TD` of the third dimension is 1, a `nuslist`) is recognised and flagged on the Phase tab; it cannot be processed yet (the sampled points would have to be reconstructed, for example by IST).

**Auto-save (2D).** Every *Process* of a 2D (also IPAP, NOE, plane sets) writes the spectrum and the parameters to `<job>/PheasantNMR/` ("Auto-saved 14:32" in the info bar); the display settings (contour, spacing, signs, zoom) follow a moment after you change them. *Auto-save* in the info bar turns it off. *Save parameters as...* and *Save .ucsf as...* write a copy to a path you type.
A save button flashes green ("Saved") or red ("Not saved") when you press it.

**Info line.** One line above the spectrum: `hsqcetgpsi · NUS no · TD 630 × 1024 · H2O+D2O_salt`: the pulse program, whether the experiment was non-uniformly sampled, the TD (points) of the processed spectrum, direct dimension first (the acquired TD, marked *(acquired)*, while nothing is processed), and the solvent (red with a warning sign when the declared solvent does not fit the data). The experiment number is not in this line: it is the tag **Job xx** over the spectrum, just inside the top left corner of the plot frame (Phase tab and 2D view; not in the figures). The acquired TD and SW, the processed ppm range and the solvent note are in the tooltip; everything else is on the Info tab (section 2l).

**Marks on jobs.** In the left panel each experiment has a symbol: open circle undetermined, filled circle keep, cross hide (click to cycle). Hidden jobs are listed only with *show hidden*; the mark is stored in `<job>/PheasantNMR/job.json`. The job list shows the pulse program and the dimensions when TopSpin left no title (`hncogpwg3d  3D 1H / 15N / 13C`, `3D NUS` for sampled data).

**Referencing** is water-based only: the water is taken at the carrier (the centre of the spectrum) and moved to its shift at the temperature (formula without a primary source, see section 7); for anything else type "peak seen at" and "peak should be".

**The projections show the plane.** Above the plane in the 2D view (one copy only, in the Process 3D tab; the *Plane* slider is on the right) the three projections are drawn: F3-F2 (the HSQC), F3-F1 and F2-F1. A dashed line marks the plane that is shown, on each projection that contains the axis you scroll: a plane at a 15N shift (F3-F1) is a horizontal line on the F3-F2 projection (and a vertical one on F2-F1), the planes at a 13C shift (F3-F2) draw the line on the F3-F1 projection (and on F2-F1). The line moves with the plane slider; click or drag on a projection to move the plane to that point. Each projection has a *level* slider (its lowest contour in times the noise) and there is one *spacing* box; the settings are saved with the job (`PheasantNMR/PheasantNMR-3D.display.json`) and restored when it is opened, so the projections stay readable while the line moves.

**Click a peak to see its plane.** Open the H-N projection in the large view and click a peak: the 1H x 13C plane at that peak's 15N shift is shown at once, with a cross on the 1H column of the click and on the strongest 13C signal of that column. The other two projections work the same way (a click in the 1H x 13C projection gives the 1H x 15N plane at the clicked 13C shift; in the 15N x 13C projection the 1H x 13C plane at the clicked 15N shift). The button *back to the projection* under the plane slider goes back.

**The 3D is checked against the HSQC.** After a 3D (uniform or NUS) is processed, its H-X plane (X = 15N when the cube has a 15N axis, else 13C) is compared with the saved peak table of the 15N- or 13C-HSQC of the project, as it is and with X mirrored (a wrong REV gives a mirror image about the middle of the window). With REV *auto* a 15N axis that is mirrored against the HSQC is reversed; a REV chosen by hand is kept and the page warns in red; no match in either orientation is a warning too (referencing, another sample, the wrong HSQC). Without a saved HSQC peak table nothing is checked. The result is in the summary of the 3D (`hsqc_check`).

## 2h. Peak plots, errors and peak ratios

**All-peaks plot** (relaxation R and T, peak ratios, and the titration results): the *style* menu draws the values of all peaks as *bars*, *dots + line* or *dots*. The line joins neighbours and breaks at a missing value (and, ordered by residue number, at a gap in the numbering). Dots use a y axis that follows the values (a J of 92 +- 2 Hz is not a flat line on a zero-based axis); bars start at zero.
Every style has error bars.

**Errors are standard deviations from the signal-to-noise** of the spectra (noise = median |x| / 0.6745 of each spectrum):
* *peak ratios*: `ratio * sqrt((noise_exp / I_exp)^2 + (noise_ref / I_ref)^2)`;
* *relaxation*: the fit is weighted with the noise of each spectrum as the standard deviation of its peak height, and the errors of R and T come from the covariance of the fit (not rescaled by the residuals);
These are **noise-limited** errors: they do not contain overlap, line-shape distortion or real differences between residues. Checked on the IPAP-HSQC of ubiquitin by adding noise to the real spectra 40 times: the scatter of J (median 0.061 Hz) agreed with the predicted error (median 0.060 Hz); on synthetic doublets it agreed to about 15 % at a signal-to-noise of 20 and underestimated by about 25 % at 10 (the three-point estimate is non-linear at low S/N).
For the same data the spread of J over the peaks is 1.2 Hz: the noise is not what limits the precision of J there.

**Peak ratios** (was *hetNOE* in the Analysis): any ratio *experimental / reference* of two spectra at the positions of the peaks, for example the heteronuclear NOE (experimental = the saturated spectrum). The roles are chosen explicitly (*reference* and *experimental*); for the NOE the program still guesses which spectrum is which from the file names and the peak heights. The *expected J* field belongs to IPAP only. The data processing of interleaved hetNOE experiments (*saturated FIDs* on the Phase tab) is unchanged.

**Fit all again** is a button under the peak list (it stays in view when the list is long): it fits all peaks again (relaxation, titration), recomputes the ratios or the splittings.

## 2i. 1D series: batch processing and the 1D stack

**Batch for 1D.** In a project of 1D experiments *Copy parameters...* and *Process selected...* are at the top of the Phase tab. The batch processes each 1D experiment with the same settings (window, phase, baseline, referencing) and writes `<job>/PheasantNMR/<n>-1D-PheasantNMR.txt` (columns ppm and intensity) and `PheasantNMR.params`; *Save 1D* writes the same file for the open experiment.
Opening a processed job asks, as for 2D, whether to use its saved parameters.

**1D stack** (mode *1D stack*): overlay 10-50 1D spectra with a vertical offset and a skew that gives a 3D look (the lines behind are hidden), to see changes of intensity and position through a series (temperature, titration, time, ...).
1. Tick the experiments (all, none, or a range such as `11-30, 35`) and press **Process and show**. They are processed with the settings of the Phase tab (the p0 / p1 shown there, baseline, window ...), or with an automatic phase for each one (ACME); the spectra are kept at **full resolution** in the browser. Nothing is written to the data.
2. **Process many, choose later**: the spectra stay in the browser, so you can process a whole series at once and untick some later: **a tick or an untick shows or hides the experiment at once** (no processing). *Process and show* processes only the ticked experiments that are not processed yet; if the settings of the Phase tab or the auto-phase option changed it processes the ticked ones again (the status line says so).
   **Range, peak height, offset, skew, intensity, colours, order and the labels only draw again**: change them freely, no new processing. The ppm range comes from the two boxes or the mouse wheel (double-click: the whole spectrum). Intensity: as processed, each spectrum to its maximum within the range shown, or divided by the number of scans.
3. **Click a peak** to follow it: in each spectrum the maximum within a window around the click (default +- 0.3 ppm, adjustable; parabola refined) is found, and its intensity and position are plotted against the order, the experiment number, the temperature (from `TE` of `acqus`) or NS; a table and *Save CSV* follow. The window must not reach a neighbouring peak, and in a spectrum without the peak it picks noise: look at the dots on the stack.
4. *Save PNG* saves the picture; *Save each in its job* writes the processed spectra into their own jobs (as *Process selected*).

## 2j-1. NUS 3D (echo-antiecho and Stop)

The full story (data layout, how the hmsIST workflow was analysed, algorithm, validation, limits) is in [`NUS.md`](NUS.md).

**In the browser**: a NUS job opens like a 3D (the job list shows `NUS`). *Process 2D* shows the **sparse** planes (1H x 15N at the first 13C point, 1H x 13C at the first 15N point; zero where nothing was measured): use them for the **1H phase** and the 1H region. The 15N and 13C phases of such sparse planes are not reliable, so take them from a processed uniform 3D of the same kind: *Process 3D* tab, **copy 3D parameters from job ...** (lists the jobs of the project that have saved 3D parameters; it replaces the phases and options of this job, nothing is processed). Set *iterations* (default 500) and *threshold factor* (default 0.99) of IST, REV, LP and POLY as for a uniform 3D, then **Reconstruct & process 3D**. The progress bar shows the reconstruction first (the longest step, on all workers), then the 15N and 13C stages. The cube appears with projections, planes and the plane slider like a uniform 3D; *Save cube* and *Save parameters* work the same, and the saved parameters include the IST settings. Reconstructing 20 x 40 points at 5 % takes about 1 min with 4 workers (41 s with 8).

echo-antiecho in the 15N dimension (`FnMODE` 6 in `acqu2s`, States / States-TPPI in `acqu3s`) is read as well (the E / A rows of a sampled point become cos and sin as in the uniform reader; 8 of the ubiquitin jobs that could not be read before can now); echo-antiecho in the other indirect dimension is refused with a message. *Process 3D* becomes *Stop* while it runs.

A non-uniformly sampled 3D (a `nuslist` in the experiment folder, `NusTD` in `acqu2s` / `acqu3s`, four rows of `ser` per line of the list) is reconstructed by **iterative soft thresholding (IST)** and then processed like a uniform 3D. The same from the command line:

```bash
pheasant --workers 8 process /path/to/NUS-job --threed-params /path/to/uniform-job/PheasantNMR/PheasantNMR-3D.params.json -o cube.ucsf
```

`--threed-params` is the file *Save parameters* of the Process 3D tab writes for a uniform 3D of the same kind (same sample and nuclei): the phases of 1H, 15N and 13C, the windows, REV, LP and POLY. Set them on the uniform job (or on a plane of an earlier NUS-free test), then reuse them. `--ist-iter` (default 500) and `--ist-gamma` (default 0.99) change the iterations and the fall of the threshold per iteration.

What happens: the 1H dimension of the sampled rows is processed; then **every 1H point is reconstructed separately** (they are independent, so they run on the worker processes), finding the sparse 2D spectrum in 15N and 13C that fits the sampled points; the full time grid of the reconstruction is then window-ed, zero-filled and transformed in 15N and 13C as for a uniform 3D. Only States and States-TPPI data are supported (not echo-antiecho). The experiment must record a complete set of four rows for every sampled point.

How well it works (HNCO of ubiquitin, 10 % and 5 % sampled, against the uniform HNCO of the same sample): the reconstructed spectra of single 1H planes correlate with the uniform ones at 0.98 and 0.99; the strongest 200 peaks of the whole cube at 0.99. The reconstruction keeps the signal amplitude of the experiment at 5 % and loses about 15 % at 10 % (see the CHANGELOG for the numbers). Against the `hmsIST` result of an HN(CA)CO (10 %) the cube correlates at 0.97, the strongest peaks agree in position and height (heights at 0.99), and the signal-to-noise of the strongest peak is the same (the cubes were processed with the same LP and windows). Weak peaks are what a sparse reconstruction may lose or distort: compare with a uniform spectrum when you can.

## 2j. Several cores and memory in long steps

Long processing steps run on **several worker processes** (not threads) at the same time. This is used by the uniform 3D transform now and is meant for NUS reconstruction later.

* **What is split.** The cube is cut into slabs. For the 1H and 15N stages a slab is a group of 13C increments (all their lines are independent). For the 13C stage a slab is a block of 1H points. Every worker takes slabs one after the other: it copies its slab out of the big array, runs the normal steps on it (window, zero fill, FFT, phase, LP, POLY ...) and writes the result to its place in the next array. A stage ends when all its slabs are done; the next stage starts then. The slabs are many more than the workers (at least 8, about 4 per worker) so that no core waits at the end.
* **Where the big arrays live.** In shared memory (`multiprocessing.shared_memory`): the workers read and write the same arrays in place, so nothing is copied between processes and the memory is counted once. The raw cube is copied there once; the arrays between stages are freed as soon as the next stage has used them. The zero-filled complex cube never exists as a whole; only the slabs being worked on do.
* **What is not parallel.** Reading the experiment, the first slab of each stage (it gives the size and axes; for 15N it also decides whether the axis is mirrored, REV), and writing the final cube are done by the main process. Each worker uses one core: FFT and linear algebra libraries are set to one thread per worker, so the workers do not compete with each other.
* **How many workers.** The **physical** cores by default, at most 16 (the hyperthreads stay free for the browser and other programs); any number is kept within 1 ... the physical cores, because more workers than physical cores do not make it faster. NUS 3D: a worker reconstructs 2 planes at a time (see `NUS.md`, section 9b: an HCCH-TOCSY of 1260 planes takes 17 s on 16 cores). Change with `pheasant --workers 8 phase ...` / `pheasant --workers 8 process ...` or with the environment variable `PHEASANT_WORKERS`. `1` runs everything in the main process with ordinary arrays (no extra processes); the work is still done slab by slab, so the memory stays low. The 3D job in the browser shows the number of workers in use.
* **Precision.** The arrays between the stages are kept in 32 bit by default (about 1e-7 of the tallest point different from 64 bit; the saved `.ucsf` is 32 bit anyway). `process_3d(spec, params, workers=None, precision="double")` in Python keeps 64 bit and gives exactly the numbers of the old single-core code.
* **Measured** (CBCA(CO)NH, 2048 x 50 x 28 points, LP and POLY on, a 32-core Linux machine): one worker 67 s, 4 workers 20.6 s, 8 workers 11.0 s, 16 workers 6.7 s; the old code took 65 s and 1.6 GB, now the process stays near 0.5 GB. Without LP and POLY the whole transform takes about 0.6 s, because the FFTs are cheap; the time is in the line-by-line steps. Not measured: a Mac, and NUS.
* **Notes.** Worker processes are started with `spawn` (also on Linux), which takes a second or two the first time a 3D is processed after the server starts. A process killed in the middle can leave a block in `/dev/shm`; it is removed when the machine restarts.

## 2k. DOSY

An experiment of the DOSY kind (`ledbpgp2s`, `ledbpgppr2s`, `stebpgp1s` ..., a file `difflist`, several FIDs in `ser`) is listed as *DOSY, n gradients* and opens as a 1D spectrum: the **first FID** (the least attenuated), to phase with the 1D controls (or *auto phase*). The **DOSY** box in the controls shows what the experiment provides and what the fit will use:

* **gradient strengths**: the `difflist`, in G/cm. (On the checked data set `difflist` is the ramp `Difframp` times the strength at 100 %, 48.15 G/cm: the console's calibration is already in the list.)
* **δ** (little delta) = 2 x P30, **Δ'** (big delta) = D20 - D16/2, **γ** = 4257.7 Hz/G for 1H. These are the values TopSpin's `setdiffparm` writes for the same pulse program family; they are filled in but should be checked, and can be typed over.

*Run DOSY* processes every FID with the same window and phase, picks peaks above the chosen multiple of the noise in the first spectrum, and fits I = I0 exp(-D (γ g δ)^2 (Δ' - δ/3)) to the height of each peak (nonlinear least squares; D with its error and R^2). The same fit is done with a fast weighted log-linear regression at every point above the threshold for the **map**. The result window shows the map (ppm against log10 D, the fitted peaks as rings), the decay of the selected table row (intensity / I0 against g^2 with the fit), the table, and buttons for a CSV and a PNG. Only the heights are used: overlapped signals (a mixture) give one D for the sum; select clean peaks.

**PNG for a figure.** *PNG map + spectrum* saves the map with the first spectrum above it, in light colours, at the zoom shown. The boxes *mark selected peak* and *peak ticks* under the map switch the ring / ticks on or off (also in the PNG): untick both for a clean map with no highlight. *PNG fit* and *PNG all fits* save the decays.

The buttons *×2*, *÷2* and *auto* at the top right of the spectrum above the map expand or reduce its intensity, to make small signals visible next to large ones.

**Range of log D.** Under the map, the boxes *log D from / to* set the window of the diffusion axis and the scroll bar next to them moves that window up and down at its present width; they follow the wheel zoom and the dragging. *Reset zoom* shows the whole map.

**Zoom.** The mouse wheel zooms the map around the pointer (with shift only along ppm), dragging moves it, a double click or *Reset zoom* shows the whole map again. The first spectrum is drawn above the map with the same ppm range and a tick at each fitted peak; click a tick, a point of the map or a table row to select a peak.

The ring on the map marks the peak selected in the table; the *intensity cutoff* slider hides the weaker points of the map, *brightness* makes the points brighter or fainter.

**Weak peaks.** The box *peaks >* is the threshold (times the noise of the first spectrum, default 8) for the peaks that are fitted; a signal that is only 5 times the noise can still be fitted because each peak is followed through the series as the sum of 7 points around its maximum. Lower the threshold to include more (the table then has more rows; a weak fit is shown in grey italics, the *S/N* column gives the signal-to-noise in the first and the last spectrum). **Shift + click** on the spectrum above the map adds a peak at that ppm by hand. A signal whose last spectra are at the noise level (S/N below 1) is fitted from the first few gradients only, so its D has a larger error.

**Exports**: *Save table (CSV)* has the peaks (ppm, log10 D, D, error, I0, R^2, height); *Save decays (CSV)* has one row per gradient with g, g^2, B and the intensity of every peak (the fitted D of each peak is in a comment line); *PNG map*, *PNG fit* (the decay and fit of the selected peak) and *PNG all fits* (a figure with one small plot per peak). Click a ring on the map or a row of the table to select a peak. Both CSV files are also written to the job's `PheasantNMR` folder by every run (`dosy-peaks.csv`, `dosy-decays.csv`).

The results are shown in a **DOSY** tab next to *Phase* (the log10 D axis has the more negative values at the bottom; the tab is marked with a tick when there are results). **Every run is saved** in the job's `PheasantNMR` folder: `dosy.json` (the settings used, the phase, the fitted peaks and the map) and `dosy-peaks.csv`. When the job is opened again the settings and the results are restored, and the job is listed as saved.

Absolute D depends on the gradient calibration and on Δ' / δ being right (D scales with the square of the calibration): check with a sample of known D (for example HDO in D2O, about 1.9e-9 m2/s at 25 C). Checked on a metabolite mixture: log10 D from -9.33 to -8.76 m2/s, the range TopSpin shows for the same sample. Other nuclei use their own gamma (19F, 31P, 13C, 2H are in the table); only 1H was tested.

**Intensity expansion.** In the Phase tab the spectrum is autoscaled to its tallest signal. The buttons *×2*, *÷2* and *auto* at the top right of the plot multiply or divide the displayed intensity (the factor is shown beside them), so a small signal beside a large one can be enlarged without changing the phase. Parts that become taller than the plot are cut off.

**The plot stays in view.** In the Phase tab, the 2D view, the Analysis and the 1D stack the plot card is pinned under the top bar while you scroll the controls or the job list next to it. The plot is made a little shorter on a small window so that it fits. A card that is taller than the window (the 2D view with the slice panel open) scrolls with the page instead. Untick *pin the plot* in the info bar to turn it off.

## 2l. Info tab: what was recorded, how it was processed

Read only; nothing is written. Sections, from the top:

* **Experiment**: pulse program, date, instrument and probe, solvent, temperature (TE), NS / DS, receiver gain, D1, the **TopSpin version** that wrote the files (first line of `acqus`), the **start and end of the acquisition** and the **experiment time** (see below).
* **Nuclei and frequencies**: every channel that was used (a nucleus set to `off` is not listed; 1H, 13C, 15N and 31P are shown when they were set): nucleus, base frequency BF, frequency at the carrier SFO, offset O in Hz and ppm.
* **Dimensions**: per dimension nucleus, frequency, carrier, SW (ppm, Hz), TD, complex points, mode (echo-antiecho, States-TPPI ...), the NUS grid and the acquisition time; and for a NUS experiment the sampled points of the grid.
* **Mixing times and spin-lock**: only parameters whose description in the pulse program names a mixing time, spin-lock, diffusion time ... (for example `d15 TOCSY mixing time = 12 ms`), with the value from `acqus` and where it came from. A pulse program that does not document one shows *none*: nothing is guessed. *All documented delays, pulses, loops and constants* lists every parameter the pulse program describes.
* **Lists**: `vdlist`, `vclist`, `vplist`, `vtlist`, `valist`, `fq1list` to `fq3list`. Each is searched in the experiment folder (older TopSpin saves it there) and in `lists/<type>/<name>` with the name `acqus` gives; the place is shown, other files of `lists/<type>/` are named but not used. A `vclist` holds loop counters, not times: the times come from a time file in the folder (two columns, counter and seconds, the file name contains `time`) or, marked **derived**, from one loop delay that the pulse program documents (for the T2 program `d31`, "length of single cpmg loop", times the counter); check that against your pulse program.
* **Processing now**: the parameters of this session, the size of the result on screen, the axis offsets (section 2m) and the SR notes; and **Saved results**: what Pheasant NMR wrote for this experiment and when. The two can differ until you process again.

**Experiment time.** It is `DATE` minus `DATE_START` in `acqus` (wall clock: a pause counts). `DATE_START` is written by newer TopSpin only: in the data of this laboratory every job of TopSpin 3.6.4, 4.1.3, 4.2.0 and 4.3.0 has it and none of 3.6.2 or older (4.0.7 and 4.4.0: one job each, without it, too few to say). Without it the page says *not recorded* and why; **it does not estimate**: the simple estimate TD1 x NS x (D1 + AQ), tried on 948 uniform 2D jobs with a measured time, was 5 to 9 % below the measured time for plain HSQC, but the measured time was 1.29 times the estimate at the median and up to 3.1 times for others, because the delays of the pulse program are missing. An exact value would need the pulse program to be run through a TopSpin-like interpreter (loops, `lo to`, lists), which Pheasant NMR does not do.

## 2m. Dimension calibration

A confirmed offset (ppm or Hz) per dimension, added to the ppm axis. The panel is above the Phase tab (2D, series: F1 indirect, F2 direct) and the Process 3D tab (3D: F1 = acqu3s, F2 = acqu2s, F3 = direct). Only the axis changes (carrier and range), not the data, not the phase and nothing is wrapped.

* **Pulse-program notes.** The pulse program is searched for comments such as `;SR(F1): 1/4 SWH(F1)`. They are only read (never executed) and shown with their source line; for the two forms the program understands, `1/4 SWH(Fn)` and `SWH(Fn)/4`, the suggested offset is **minus SW/4** (a positive TopSpin SR raises SF and lowers ppm; for jobs with SW 7.5 ppm that is -1.875 ppm). A note the program does not understand stays visible for you to read. **Nothing is applied by itself.**
* **Use.** Tick the dimension, type the value (typing a non-zero value ticks the box), choose ppm or Hz, *Apply selected offsets & save*, then process again (3D: plane and cube). *Dismiss pulse-program suggestions* records that you decided against them; *Reset all offsets* clears everything. The offsets are saved with the parameters (`calibration.offset_f1`, `.decision_f1`, `.unit_f1` ... in the params file; with the 3D parameters for a cube) and come back when the job is opened; saved spectra stay as they were until you process and save again.
* **What was and was not checked.** The offsets move the axes as intended (checked on a real 2D and in the 3D pipeline). **Whether the suggested SW/4 is right is not established**: two spectra (HBHA(CO)NH and H(CC)(CO)NH), both with the same SR note, disagree by exactly SW/4 in the 1H F1 position when both get the same offset (154 HN peaks compared); one without the offset lines up with the other with it (correlation 0.92). Which of the two is right in absolute terms needs one peak of known shift; the pulse-program note alone cannot say it, because it does not know whether the carrier was moved by hand (3.5 ppm in one, on the water in the other).

## 2n. NUS 2D

A 2D with a `nuslist` (`NusTD` of `acqu2s` larger than `TD`, no third dimension; echo-antiecho, States or States-TPPI; the job list says `NUS`) is processed like any 2D: the sampled t1 increments are put at their places on the full grid, and after the 1H transform the missing ones are filled in by **IST** (the 3D algorithm in one dimension; section 2j-1 and `NUS.md`). Phasing, windows, zero-filling, LP, referencing, calibration, batch and the command line then work as for a uniform 2D.

* **Settings** (Phase tab, shown for NUS 2D only): *iterations* (500) and *decay* (0.99), saved as `ist.itr` and `ist.gamma`. A change of the 1H settings (window, zero-fill, referencing, solvent) runs the reconstruction again, about 6 s for the whole 1H range of a 128-point grid; the phase and the indirect settings do not (the phase of a trace does not change the reconstruction).
* **Checked** on a real 15N-HSQC (echo-antiecho): a fully sampled job was masked with the schedule of the NUS experiment (76 of 128 increments) and reconstructed: the peak heights come back to 98 % of the fully sampled ones (MAD 0.9 %; zero-filling alone 64 %); the real NUS experiment (NS 4) against the uniform one ( NS 8, same receiver gain): peak heights 0.482 of the uniform ones (0.5 expected), the strongest 80 peaks at the same positions (median distance 0 points, 71 within 3).
* **Not checked**: against TopSpin's or hmsIST's reconstruction of the same data; other sampling schedules than the one used; weak peaks (a sparse reconstruction can lose or invent them, as in the 3D).

## 2o. Relaxation (R1, R2): how a delay series is fitted, and looking at one peak

This section says what Pheasant NMR does with a relaxation series, step by step, and what its numbers do and do not mean. The code is `analysis.fit_relax` (the fit) and the *Analysis* tab of `phaser.html` (picking, tracking, the single-peak view).

**1. The spectra.** Process the series (a stack of planes, section 2e: *Process* writes one `.ucsf` per plane, `<n>-p01-PheasantNMR.ucsf` ...). Each plane has its delay in `<job>/PheasantNMR/index.json` (`x`, in ms), found from the delay list (section 2e: `vdlist` / `vplist` in ms, a `vclist` times the loop delay of the pulse program, derived). In *Analysis* choose the mode **Relaxation**, tick the planes: the delays are filled in and can be changed (type them in ms, or choose s). Check them: a wrong delay is a wrong rate.

**2. The peaks.** The Relaxation page does not pick: make the peak list first in **2D analysis > Peak picking** (section 2t: threshold and contrast, the fit, cleaning), on the first spectrum or on the strongest one. The list is the peak list of the experiment (`peaks.json`); you can also load one (Sparky, POKY, CSV) or click a peak (*edit peaks*).

**3. The heights in the other spectra: two ways.**
* **Series fit (advanced, recommended; Peak picking > Series > *Fit the series*).** The strongest spectrum (the shortest delay) is fitted with line shapes (overlapped peaks together); every spectrum then gets only the **height** of every peak at those positions and widths, by a least squares per overlap group, **with an error**. Nothing is searched, so nothing jumps to a neighbour; a peak whose signal is gone at a long delay comes out as **about zero (also slightly negative) with its error**, not as the noise level; the fit of step 4 weighs every point by its **own error**, so a long delay with little signal counts less. On a T1 series (84 peaks, delays 10 - 1200 ms) the median rate is the same as with the highest points (2.07 per second), the rates differ by 1 - 1.5 % in the median and by up to 0.59 per second in overlap groups, and when the signal is made to vanish (0.8 % left at 1200 ms) the fit gives the true rate and the highest points a rate 4.5 % too low (the noise floor is read as signal).
* **Tracing the highest point (the first way, used when no series fit has been made; *Use the highest points again* goes back to it).** For every peak and every following spectrum Pheasant NMR looks for the highest point in a small window around where the peak was in the previous spectrum (the window is +-0.05 ppm in 1H and +-0.5 ppm in 15N times the *radius* setting; it is centred on where the trend of the last two positions points). The maximum is refined to a sub-point position with a parabola (**the intensity used is the value at the maximum point, the peak height, not an integral**). A peak below 4 x noise counts as *not found*: it keeps the position of the previous spectrum, its height is read there and it is counted as *lost*. At a long delay this height is the noise maximum, always positive, and a neighbour that is higher in the window can take over.

**4. The fit.** For each peak the points (delay, height) of all planes that have a delay are fitted, the plane with delay 0 included, with one of the models of the *model* menu:

| model | equation | use | rate |
|---|---|---|---|
| `a*exp(b*t)` | I = a exp(b t) | R2, R1rho, decay to zero (default) | R = -b |
| `a*exp(-R*t)+c` | I = a exp(-R t) + c | decay to an offset | R |
| saturation | I = a (1 - exp(-R t)) | R1 by saturation recovery | R |
| inversion | I = a (1 - k exp(-R t)) | R1 by inversion recovery (k about 2) | R |

The fit is a least-squares fit (`scipy.optimize.least_squares`) in which each point is weighted by 1 / sigma, **sigma = the noise of its own spectrum** (the median of the absolute values of the whole processed spectrum / 0.6745, the usual robust estimate) for the highest points, **the error of the height of that peak in that spectrum** for the series fit. The start values come from a straight-line fit of log I for the exponential model, else from the span of the data. The rate is shown in **s^-1** and T = 1 / R in ms. The **error** of R is the standard error from the Jacobian of the fit with these weights, T's error follows from it (sigma_R / R^2). A fit needs at least 3 delays (4 for the offset and inversion models).

**5. What the numbers mean.** The errors are **noise-limited**: they describe how well the noise of the spectra allows the rate to be known if the peak is a clean single exponential, and they contain nothing else (no overlap with a neighbour, no peak that moved, no wrong delay, no temperature drift, no sampling error). The same noise is used for all peaks of a spectrum. A peak is marked **poor fit** (red in the results plot, a warning in the table) when the rms residual is more than 10 % of its first height; **lost** counts the spectra in which the peak was not found. Look at those peaks first. Peaks of the same residue seen twice (side-chain NH2) and overlapped peaks need to be judged by eye; a peak that is a noise ridge gives a rate near 0 or a negative one for the first model.

**6. The single-peak view.** Select a peak in the table, the bar plot or by clicking it in the spectrum, and Pheasant NMR shows everything about it in one place, which is what a peak-list program does not give you:
* **one small window per spectrum**, centred on the traced position, with the contours in the colour of the spectrum (the same lowest contour for all), a **dashed cross at the position in the first spectrum**, small dots for the whole trajectory and a ring on the traced point; under it the spectrum, the delay and the height as a percentage of the first;
* the **decay plot**: the heights against the delay, one dot per spectrum in the colour of the spectrum, the fitted curve, and the numbers: model, a, b, **R and T with their errors**;
* **correct it on the spot**: if the trace jumped to a neighbour, click the true peak inside the small window of that spectrum; the later spectra are traced again from there and the fit is made again by itself a moment later; *Auto tail* does this for the last spectrum of a titration;
* every part can be saved as a figure (*Figures*: insets, fit curves, results; PNG or PDF, section 2b) and the table as CSV.

**7. The whole set.** The **table** lists all peaks (click a header to sort; position, assignment, R, T, errors, the number of lost spectra, the warning), the **results plot** shows one value for all peaks against the peak number, the residue number (when the peaks have assignments), the 15N or the 1H shift, as bars, dots with error bars or a line. The fits of all peaks are redone by themselves whenever something they depend on changes, and saved (section 'Fits and what is saved').

**8. Limits.** The height is not the volume: a peak that broadens as it relaxes is measured by its height like any other; overlapped peaks are separated only by the series fit (Peak picking > Series), not by the tracing of the highest point; the noise is one number per spectrum; the 'exp' model does not restrict the sign of the rate; the fit does not know about temperature compensation, off-resonance effects or the ordering of the planes: if the planes were assembled in the wrong order (section 2e), the layout and the delays say so first. T1rho with a spin-lock series is fitted like R2 with the delays you type; CPMG dispersion is not fitted. Not checked against a reference program (such as Poky's or NMRPipe's `nlinLS` on the same peaks); the numbers of one job (a T2 series) were looked at for being sensible, not compared with a second method.

## 2p. Peaks tab: the peak table, assignments, import and export

The **Peaks** tab (next to *Info*) holds the peak table of the experiment, `<job>/PheasantNMR/peaks.json`. It is made from the saved Analysis of the job the first time you open it, or from an import.

* **Table.** One row per peak: the assignment (type it in the box: `M1N-H`, `A15N-HN`, `G10N-G10HN`, `Thr23N-H`, `W62NE1-HE1`; empty or `?-?` = unassigned), the residue and atoms that were read from it, the shift in each dimension, the height, the volume, the line widths and where the position and the peak came from. The Peaks tab has **no rates, Kd or other results**: they are in the analysis table (section 2r). The Analysis tab and the 2D view use these same peaks (1H / 15N tables): they are traced through the spectra you select in the Analysis. An experiment that has no table yet but a saved Analysis shows the Analysis peaks, and *Save* writes them as the table.
* **Import** (*add* keeps the peaks that are there and does not add a peak within 0.01 ppm (1H) / 0.1 ppm (15N) of one that exists; *replace* starts again) and **Export** for: **Sparky / POKY** `.list` (2D and 3D: `Assignment w1 w2 w3 Data Height`, w1 = the first axis of the spectrum and w3 = the direct dimension, a label with one part for each axis, `?-?-?` where there is no assignment; 4D is not done yet and is refused with a message; the labels are written back as they were typed), **CSV** (ppm per dimension, atoms, height, fit; the fit is not read back), **NEF 1.1**, **BMRB NMR-STAR assigned chemical shifts**, and the **Pheasant NMR table** (JSON). **Converter**: any of them to any other, without touching the table.
* **NEF** (NMR Exchange Format): a data block with the meta data, the molecular system (the **sequence**: type it in the Sequence box, else it is made from the assigned residues, which is reported when it has gaps), the chemical shift list (the mean of the peaks that carry an atom, the spread as its uncertainty) and the spectrum with its dimensions and peaks, positions in ppm, the assignment of each dimension. Reading takes the first spectrum (the others are named in the message), the sequence and the shifts.
* **BMRB**: the `_Atom_chem_shift` loop of BMRB's chemical shift file: shifts, not peaks. A BMRB entry needs more than that (entities, experiments, shift references): use BMRB's deposition tools; the table is for the shifts part. An atom on one peak gets BMRB's example uncertainty (0.02 ppm for 1H, 0.30 for 13C / 15N), which the message says.
* **Edit.** Tick peaks and press *Delete selected* to remove them (ids of the other peaks do not change). **Height**, **volume** and the **line width (Hz)** of each dimension are boxes in the table: type a number, empty = unknown. No peak is added or moved here (there is no spectrum in this tab). The table describes the peaks of **one spectrum** (for a relaxation series: the first plane); the intensities of the other planes are in the Analysis (its CSV table), not in `peaks.json`. **Select all** and **Unselect all** tick the peaks of the table (the box in the header does the same); **Read peaks**, **Optimize positions** and **Delete selected** act on the ticked peaks only, so tick the peaks first (*Select all* for every peak). There are no buttons to take peaks from the Analysis or to send them to it: the 2D view, the Analysis and this table are one list.

**Read peaks** fills the empty height, volume and line-width boxes from the processed 2D of this experiment, when you press it: the highest point near each peak (+-0.03 ppm in 1H, +-0.4 ppm in 15N / 13C) is the height, the noise of the spectrum is its error, and the line width in Hz is the full width at half height along each axis (an estimate from the points of the spectrum, not a lineshape fit; the digital resolution limits narrow lines). What you typed is kept, positions are not moved, and the message lists peaks outside the spectrum and maxima at the edge of the window (a neighbour may be nearer than the peak: check). The volume is the sum of the points in a box 3 x the full width at half height wide around the maximum (no baseline subtracted, a close neighbour adds to it): an estimate, not an integration you chose; type it when you integrate by hand.

**Where a position comes from.** The *position* column says it: *picked* (clicked on the highest point), *imported* (read from a file), *optimized* (the centre of the fit below) or *manual* (you dragged it, the program does not move it again). A peak you add in the 2D view or the Analysis is optimized by itself when it is saved in the table (about a second later); an imported list is not: the Analysis tab and the 2D view show how many peaks are not optimized and a button *Optimize now* for them. Optimize the positions before the analysis so that every spectrum of a series is traced from the centre of the peak.

**Optimize positions** moves every peak to the centre of a lineshape fit around its maximum (a product of two Lorentzians plus a constant fitted to the points around it, centre limited to 2 points from the maximum): the centre falls between the points of the spectrum, so a position picked on the highest point or typed from a list gets closer to the true one. A peak whose fit does not hold (a close neighbour, a very low signal) is not moved and the message gives the reason. Heights, volumes and widths are kept; if peaks moved by more than a point, press *Read peaks* again after clearing the boxes you want renewed. On a line only 2-3 points wide the centre is good, the fitted width is not used.

**Edit peaks in the 2D view.** Tick *edit peaks* (next to *show peaks* in the 2D view): a left click on an empty place adds a peak (it snaps to the highest point nearby), dragging a peak moves it, a right click on a peak deletes it at once; *Undo edit* takes back the last 20 changes. There is **one list of peaks per experiment, the peak table (`peaks.json`)**: the marks of the 2D view, the peaks of the Analysis and the rows of the Peaks tab are the same peaks. A change in the view is in the Peaks tab about a second later, with the heights, volumes and line widths of the peaks that did not move; a peak you move loses its height, volume and line widths (read them again), a deleted peak is gone from the table, and *Undo edit* of a deletion brings back the peak without what was read for it. Untick the box and the clicks do what they did (slices, pan).
* **Sample and conditions are not in the peak table.** The peak table holds peaks (position, height, volume, label) and the shifts made from them, nothing about the sample. What you say about the sample is in the **Info** tab, card *Sample and conditions* (section 2q).
* **Not checked.** The files were read back by Pheasant NMR's own reader and by the tests; **they have not been opened in CCPN, Poky, the NEF validator or BMRB's tools**. Do that with a real file before relying on them for a deposition.

## 2q. Sample and conditions, and the cores

**Sample and conditions** (Info tab): sample, construct, labelling, protein and ligand concentration (uM), ligand, buffer, pH, salt, temperature (K), referencing, notes. These are things the data do not say, so you type them; nothing is filled from the data (the experiment's own temperature, field and so on are in the sections above the card). They are kept **apart from the peaks**, in `sample.json`, in two places: **Whole project** (`<project>/PheasantNMR/sample.json`, true for every experiment: one sample, one buffer) and **This experiment** (`<job>/PheasantNMR/sample.json`, only for this one). *Applies to* chooses which one you are editing. A value of the experiment **wins** over the same field of the project; the project value is shown in grey in the box of the experiment; an empty box in the experiment gives the project value back. Nothing is copied from one place or one experiment to another by itself: with *Whole project* selected, the boxes show what this experiment has in grey, and the button *Use the values of this experiment for the whole project* copies the fields the project does not have yet (fields it has are kept), when you press it. A word in a number box is refused. *Use for Kd in the Analysis* (next to the protein concentration) puts it into the `[protein]` box only when you press it. The values go as comment lines above the BMRB shift loop; they are not in the peak files (Poky, CSV, NEF, JSON), which hold peaks.

**Cores** (3D tab, next to *Process 3D*): the number of worker processes for the 3D transform and the NUS 3D reconstruction. The box shows what is saved, else the default (the physical cores, at most 16); the number you start with is saved in `settings.json` (next to `session.json`) and is the default the next time, for every project. `--workers` / `PHEASANT_WORKERS` on the command line still set the default of a session that has no saved number. More cores are faster and use more memory, and leave less for the browser and the rest of the machine. The reconstruction of a **NUS 2D** runs in one process and does not use this setting.


## 2q. IPAP tab: J from two peak lists

*Analysis → IPAP.* The splitting J of the 1J(NH) doublets of an IPAP-HSQC is the distance of the signal in the **up** and in the **down** spectrum of the experiment (`<job>-up-PheasantNMR.ucsf`, `<job>-down-...`). **Nothing is searched**: the positions come from two peak lists that you make and move.

1. **Reference HSQC.** Select the reference (an ordinary 15N-HSQC of the same sample with its own peak list, Peaks tab), the up and the down spectrum. The three lists in the first box are filled from the file names; you may change them. A reference without peaks stops the page.
2. **Up.** *Transfer reference peaks* copies the peaks (positions, assignments) to the up spectrum. *Find shift* looks for a common offset of the list against the spectrum (the same check as in the 2D view), *Move* applies *move by 1H / 15N*, *Snap to maxima* puts each peak on the nearest maximum. One peak: click it in the small spectrum, then click where it belongs.
3. **Down.** The same for the down spectrum.
4. **Calculation.** *Calculate J*: J = |15N(up) - 15N(down)| x the 15N frequency (MHz) in Hz; the 1H difference is shown as a check (more than 20 Hz is flagged). *Add to analysis table* stores J (name *J*, Hz) in the results of the **reference** experiment; *Delete peaks* removes the ticked peaks (or the selected one) from both lists; *Save CSV*.

The two lists are saved with the experiment as ordinary peak tables: `<job>/PheasantNMR/peaks-up.json`, `peaks-down.json` (and `ipap.json`: which spectra, which reference). They differ in position only. The **Peaks tab** (*Peak list of*) and the **2D view** (the displayed spectrum *up* / *down*) show and edit them; for IP / AP the job's own `peaks.json` is shown. Selecting a peak (table, spectrum or plot) shows an **inset**: the up and the down spectrum on top of each other, drawn like the overlay (contour settings and colours of the right panel; window width in 1H and height in 15N adjustable, default 0.4 x 2.5 ppm). *J of all peaks* plots J by residue number or peak number.

**Peak lists of the up and the down spectrum elsewhere.** The *Peaks* tab shows one card for each (Export, Import and Sequence have their own *List* choice; the exported file is named `12-up-peaks.list` / `12-down-peaks.list`). The **2D view** (Process tab) owns the list of the spectrum it shows (`VPL`): it reads it when a spectrum is shown and saves every change at once (*edit peaks*: click adds a peak exactly there, drag moves it, right click deletes it, Undo edit; *Move list*; *Peak list…*); a position you click, pick or move is kept as it is (*Snap to maxima* and *Optimize positions* are the ways to a maximum or a fitted centre). The Analysis reads the same table when its page is shown.

**Negative peaks.** *Negative peaks: show and trace* (Analysis, right panel) draws the negative contours in every picture of the analysis (overlay, small boxes, IPAP spectra and inset, figures) at full strength, black by default (white on a dark page); every spectrum has a second colour box for its negative contours. A peak is traced to the strongest signal whatever its sign. The setting, the colours and the contour settings are saved with the analysis a moment after you change them (Auto-save on). *Read peaks* and *Optimize positions* (Peaks tab) still look for the highest point: positive peaks only.

**Figures on the IPAP page.** *Insets* saves the overlay inset of the selected peak (scope *all peaks*: the first 30), *Results* the plot of J of all peaks.

**Simulating the position first.** The list of the up and the down spectrum is the reference list (made in 2D analysis > Peak picking, section 2t) moved to where the signals of that spectrum are, which is about +-J/2 away along 15N, more than the snap window. Each of the two steps now has a **simulation** so that the position is found by looking:
* **Find the best position** adds up the signal of the spectrum at the positions of the list for every shift along 15N (and then along 1H) and draws the curve under the box: the highest point is the best shift, the dashed line is the shift in the boxes, a click on the curve puts that shift into the box; the estimated J (|best up - best down| x the 15N frequency) is shown once both are done. *Use the best* puts the shift into the boxes. Nothing is moved by this.
* **Simulate on the spectrum**: the spectra show, for the shift in the boxes and the *snap window* (+-1H, +-15N, now adjustable), where every peak of the list would stand (dashed ring) and where *Snap to maxima* would put it (dot and line; a red cross: no maximum in the window; an orange ring: two peaks would land on the same maximum, one of them is the wrong one). The text under the curve counts them and gives the median distance of the maxima from the list (near 0 means the shift is right).
* **Best position for both, move and snap** does the two steps for the up and the down list in one click; then *Calculate J*.
Checked on an IPAP spectrum (113 peaks, with a reference list): the best shifts are -0.707 ppm (up) and +0.816 ppm (down), J = 92.6 Hz from the two numbers; after one click and *Calculate J* the median J is 93.8 Hz (yours, placed by hand: 93.8); J of 90 of the 113 peaks is identical to the saved result, 100 are within 3 Hz, and the 13 that differ by more than 3 Hz are the peaks that the simulation marks as landing on the same maximum as another one (the ones you had moved by hand).

Not checked: aligned (RDC) data; J of one peak is as good as its two positions (noise-limited errors are not given, the position of a snapped peak is a parabola through three points). RDC = J(aligned) - J(isotropic) is planned (`TODO.md`).

## 2r. The analysis table: what the analyses found

The peak table holds peaks. What the analyses find is added, **with a name of your own**, to the results of the experiment it was measured in (`<job>/PheasantNMR/results.json`, saved at once; the peaks need **no assignment**):

* In **Data analysis**, under the peak list, the blue button **Add to analysis table** (with a name, a unit and, where there is a choice, which result): *Peak ratios* the ratio (named *hetNOE* when the two spectra are a heteronuclear NOE), *Relaxation* the rate R (s^-1) or the time T (ms) (proposed *R1* for a T1 experiment, *R2* for a T2 or CPMG, *R1rho*, else *R*; change it as you like), *CSP / Kd* the CSP max, the Kd of the peak or the Kd of the global fit. A name that is there asks whether to replace it.
* The **Results** tab is a pool: it collects the results of all experiments of the project side by side. Every result is a group of four columns: **the peak the value comes from (job:number), its 1H and its 15N, and the value with its error**, so that a value always stays with the position it was measured at. Values of different experiments are on one row **only when the assignment is the same and the position is identical** (1H and 15N within 0.005 and 0.05 ppm, which you can change; two unassigned peaks with the same position count as the same); a peak that moved a little or is assigned differently has a row of its own. Nothing is attached by closeness and nothing in the peak lists or the assignments is changed: whether two peaks are the same residue is for you to decide.
* **Export CSV (one row per assignment and position)**: the assignment and position, then for every result `<name>_peak`, `<name>_1H`, `<name>_15N`, the value and its error; **(one row per value)** for plotting (result, experiment, peak, assignment, position, value, error, unit). The details of every result (experiment, spectra, model, unit, date) are comment lines at the top.
* Rename or delete a result in the Results tab; a result is kept with the experiment, so deleting is for that experiment only.

## 2u. CNNShift (chemical shift to secondary structure; experimental)

The **CNNShift** button next to *Open…* (top left) opens a page of the project, not of one experiment; its panel *From this project* offers the shift lists of the SpinWeave result and of the jobs with assigned peaks (the sequence is filled in). CNNShift predicts the **secondary structure and phi / psi** of a protein from its sequence and its backbone shifts (H, HA, N, C, CA, CB) with a 5-network CNN ensemble (numpy only, no GPU; `pheasant_nmr/structure/cnnshift`, `docs/STRUCTURE.md`), and checks the **referencing**, the **assignment** (are the shifts of a residue typical for its residue type?) and, if you give one, a **structure** (do the shifts fit the model?). A run for a protein of 80 to 150 residues takes a few seconds at most.

**You choose everything; nothing is taken from an experiment by itself.**
1. **Shift lists**: *Add file(s)* or *Paste text*; several lists (HSQC, HNCA, HNCACB, CBCA(CO)NH, HNCO ...) are merged, the median of each atom. Formats: Sparky / Poky `.list` (also 3D labels such as `A5N-A5HN-A4CA`), BMRB NMR-STAR, NEF, **NMRPipe / TALOS table** (`.tab`), XEASY / CYANA `.prot`, CSV / TSV; *detect from the file* by default, or choose it for each list.
2. **Sequence (required)**: one-letter codes, FASTA or a sequence file, with the number of its first residue. **A FASTA header (`>name ...`) is not loaded**: from a file or a paste only the sequence of the *first* record goes into the box (a note under the box names the header that was left out and says if the file held more sequences); the stop mark `*`, gaps, spaces, line breaks and digits are dropped. The server does the same for a text sent to it. **A file with several sequences** (several FASTA records) is kept whole in the box; when you press *Run*, Pheasant NMR makes a quick match: each sequence is compared with the **residue names of the shift lists** (the numbering offset is searched from -150 to +150, so a list numbered from 101 still matches), the sequence for which at least 75 % of the named residues agree, and which is better than the next by at least 20 %, is **used and the others are discarded** (the page and the saved result say which one, with the share that agrees and the discarded names). It **stops** when no sequence reaches 75 % (the shares are listed), when two sequences match about equally (a wild type and a mutant: give the one that was used), and when the shift lists carry no residue names to compare (an XEASY `.prot` alone, fewer than 5 named residues). Checked with synthetic shifts of ubiquitin and a decoy sequence, in the browser and in tests; a real two-chain FASTA with real shifts was not tried. The run does not start without it. If you load a TALOS table with a `DATA SEQUENCE`, the button *Use the sequence of the TALOS table* puts it in the box (it is not used by itself).
3. **Structure (optional)**: PDB or mmCIF of any source (experimental or AF2 / AF3 / Boltz), the chain, and *B-factor is pLDDT* for predicted models.
4. **Correct the 13C referencing**: subtracts the estimated offset when it is an alarm.
*Save as TALOS table* writes the shifts of the lists (with your sequence) in the NMRPipe / TALOS format, to run TALOS-N with.

**The page uses the whole window**: the experiment list and the file bar on the left are hidden while it is open (it works on shifts, not on spectra) and come back when you open another page. **Click a residue** in any plot (its x in the by-residue plots, the nearest point in the Ramachandran plot, 14 pixels at most) and it is marked in all of them (a box in the by-residue plots, a ring and, in the Ramachandran plot, a ring and the name of the residue at its predicted and its structure point, joined by a dashed line; **the values are in the card on the left of the plot**: the predicted class and probabilities, phi, psi and the confidence, the structure's phi, psi, pLDDT and verdict, the difference between the two angles, whether each angle lies in the favored, allowed or outlier region, and the assignment check; the other residues are **faded** by default, or **hidden** or **shown** with the box above the plot; in the hidden mode only the chosen residue is clickable there, a second click on it brings the others back) and described on a line above the plots in large type (the name and number at 26 px, the rest at 17 px): the name and number, the predicted class and probabilities, phi / psi and their confidence, the structure's angles, pLDDT and verdict, the assignment score; a second click on the same residue clears it.

**Long proteins**: the plots along the sequence (propensity, phi / psi, assignment, structure check, shifts per residue) share one **window of residues**: the boxes *Residues shown … to …*, the buttons *All* and the arrows, the **mouse wheel** on any of these plots (zoom around the pointer), **dragging** (move) and a **double click** (all). The names of the residues appear on the axis when there are at least 7 pixels per residue (a window of about 100 residues at the usual width); the plots, the cartoon of the suggested structure and the PNG follow the window. Tested with a synthetic protein of 420 residues; the Ramachandran plot always shows all residues.

**The plots** (residue number on the x axis, all in one PNG; the Ramachandran plot is large: the plot itself 600 x 600 pixels, with a panel on its left that holds the legend and, under it, a card with the values of the residue you click (name and class, a table of phi, psi and region for the prediction, the structure and their difference, the probabilities as bars, the assignment check), so that nothing is drawn over the plot):
* **Secondary structure propensity**, the standard plot: helix probability up (red, 0 to +1), strand probability down (blue, 0 to -1), on a scale of -1.2 to +1.2 with dashed lines at +1 and -1; on top, **the suggested secondary structure**: a coil for each predicted helix and an arrow for each predicted strand (segments of 4 residues or more); **when you gave a structure**, a second row (*PDB*, in darker shades of red and blue than the first row, *shifts*) shows the helices and strands of the structure in the same drawing, and a line above the plots says for how many residues the prediction agrees with the structure (three states). The structure's secondary structure is calculated by Pheasant NMR itself from the backbone atoms (`pheasant_nmr/structure/dssp.py`: the hydrogen-bond rules of Kabsch and Sander, 1983; helix = H, G, I, strand = E, B, segments of 4 or more residues; the chain you named or the first one); compared with `mkdssp` 4.4.5 on six structures (1060 residues, `tests/check_dssp_vs_mkdssp.py`) it gives the same state for 95.7 % of the residues (three states; 98.8 / 100 / 97.5 / 94.3 / 94.1 and 81.8 % in the six: the differences are at the ends of helices and strands). Not checked: NMR ensembles (the first model is used), structures with chain breaks or missing atoms in the middle, and how it compares with the DSSP used to train CNNShift (not known); residues without shifts are dots on the axis.
* **phi / psi predicted** along the sequence (opacity = the confidence), and the **Ramachandran plot** of the prediction (colour = predicted structure class); with a structure, the phi / psi of the structure are drawn open on top of both, to see where they disagree. The plots of the angles carry **no conflict marks** (they were tried and were too busy): the verdict of each residue is in the structure-check plot and in the line that describes the residue you click.
* **Assignment check** (the score of each residue with the three levels *atypical / strongly / very strongly atypical*), **structure check** (the verdict of each residue and the pLDDT), the **number of backbone shifts per residue**, and a **referencing table** (13C, 1H, 15N).
* **Saving the plots**: *PNG (one file for each plot)* writes six PNG files (propensity, phi / psi, Ramachandran, assignment, structure check, shifts per residue; five when there is no structure check), each on a white page with its title and a footer (Pheasant NMR version, the lists, the date); the browser may ask to allow several downloads. *PDF report (summary, plots, values)* writes `cnnshift-report.pdf` into `<project>/export/`: the summary text (as `cnnshift.txt`), every plot (pictures, JPEG) and the table of every residue (as the TSV, real text that can be searched and copied). The S2CS page (*Report: PDF*, `s2cs-report.pdf`: summary, the three plots, the backbone shifts by residue and every side-chain shift with the model SD) and the SpinWeave tab (*Report: PDF*, `spinweave-report.pdf`: the two plots and the full report text, which lists every residue) do the same (2026-12-14). Without an open project the plots alone are downloaded. The Ramachandran picture carries its legend. Exports: TSV (one line per residue: probabilities, phi / psi with the confidence, the checks), the text report, JSON, PNG. The last run of the project is kept in `<project>/PheasantNMR/structure/cnnshift.json` (only the names of the inputs are stored, not their contents) and is shown again when the page is opened.

**Contours of the Ramachandran plot**: the favored (solid, 98 % of the reference residues) and allowed (dashed, 99.95 %) regions of the residue class, from **ifacekit's own reference** (`pheasant_nmr/assets/rama_ifacekit.npz`, 390 KB, made by the author's program ifacekit, MIT licence: PDB X-ray entries of 1.8 A or better with R-free 0.23 or lower, one entry per 30 % sequence identity, 3.7 million residues; kernel density of 4 degrees on a 2 degree grid; its README is `pheasant_nmr/assets/rama_ifacekit.README.txt`). It is **not** the MolProbity (Top8000) table: the regions are close to it but not the same (ifacekit's own comparison with `phenix.ramalyze`: 98.3 % of the residues get the same category in a small test, the differences are at the boundary of favored and allowed). The six classes follow MolProbity: glycine, trans-proline, cis-proline, pre-proline (the next residue is Pro), Ile / Val and general; the class is that of the residue you click (general when none), or chosen in the box above the plot; a proline is taken as *trans* (the angles cannot tell). When you click a residue, the description also says whether its predicted and its structure angles lie in the favored or allowed region or outside (*Ramachandran (class): prediction: …, structure: …*). Checked: the contour code on a circle and across +-180 degrees, three known points of the general class (alpha helix and beta strand favored, (0, 0) outlier), the page with a synthetic protein. Not checked: against the MolProbity regions, the cis-proline class (no residue is called cis).

**The model is `cs_bundle3.npz`, version V2h of the CNNShift report 0.1 (2026-11-05)**: five CNNs (2.7 million parameters each) trained on crystal labels and on Boltz-2 labels (pLDDT >= 70), with the 521 NMR groups that calibrate the structure check held out of the training (so that the calibration is not circular; the plain V2, which had seen them, could not be used). On the test set (241 pairs, 85 groups): Q3 0.846, phi / psi within 60 degrees 0.864 and within 30 degrees 0.789, against V0 (`cs_bundle2.npz`, crystal labels only) 0.837, 0.850 and 0.768; the Q3 difference is +0.010 (95 % interval 0.006 to 0.014), the negative log-likelihood is 0.165 bits lower. The thresholds of the assignment check were set on held-out groups (false positive rates 0.49 / 0.87 / 2.09 % against the targets 0.5 / 1 / 2 %). Not redone for V2h: the AUC of the residue-type score for swapped residues (0.97 / 0.97 / 0.91, measured with V0). **The model is not part of Pheasant NMR**: the file `cs_bundle*.npz` (about 51 MB) is not in git or in the distributions. Pheasant NMR looks for it in `$PHEASANT_CS_BUNDLE`, `$PHEASANT_MODELS`, `~/.pheasant/models/` and `<Pheasant NMR folder>/data/models/`; without it the page says *Not installed* and where it looked, and nothing else is affected. When the folder holds both, the newest file is used (`cs_bundle3.npz`). **CNNShift from an assignment**: the *AutoAssign* tab has a button *Secondary structure (CNNShift)* that hands the assigned N, H, CA, CB and CO shifts (the residues of at least the chosen probability) to this page, with the sequence of the assignment, and shows the result here.

**What it can and cannot do** (also on the page): calibrated on crystal chains and on Boltz-2 models against NMR data; AF3 was tested on two cases only and the real data are from one laboratory. The assignment check cannot find a swap of two residues of the same type, referencing errors or subtle mistakes. Only the 13C referencing is estimated reliably (1H and 15N are shown, not corrected), and lists with H and N only are not validated. **phi and psi are the best point of a grid** (the centre of the disc of 60 degrees that holds most of the probability) with the confidence of that disc: they are not a mean with an uncertainty as TALOS gives, so there is no angle-restraint table. The structure check marks *places worth a look* (about 50 / 70 / 90 % precision for possible conflict / conflict / strong conflict on held-out data), not proof.

**Checked**: the package's 18 tests and its 7 real cases (the numbers are the same on this Linux machine as on the Mac), the model self-test; the server part (`tests/test_structure_service.py`: TALOS table read / write and round trip, sequence required, a list without usable shifts refused, no model = a status not an error, the stored result and the exports); the whole path over HTTP with the real model on a private port; the page in the browser with synthetic shifts (the plots, the *Not installed* state, leaving and re-opening the page, the exports). **Not checked**: the page with the author's real structures in the browser (the real data were run through the HTTP path only), compressed (`.gz`) structure files (the page reads text only), SVG export, other browsers. A 3D viewer (Mol*) was tried next to the Ramachandran plot and taken out again (too big for the page); the Ramachandran plot is now large instead.

## 2n-0. 3D analysis: overview and workflow

**3D analysis** (top row, greyed unless a 3D experiment is open) looks at **processed 3D data**: the cube a job has saved (`<job>/PheasantNMR/<job>-3D-PheasantNMR.ucsf`, written by *Process 3D* with *Auto-save* on, or *Save cube*). It has three pages, **Cube** (2n-1), **Strips** (2n-2) and **Peak picking** (2n-3). None changes the data, the axes or the calibration.

*Words used.* An **axis** of a cube is F1, F2 or F3 with its nucleus (the direct dimension is the last one, F3). A **position** is a pair of ppm values, normally the 1H and the 15N (or 13C) of an HSQC peak. A **strip** is the plane of a cube at the *slice* ppm of a position, cut to a narrow window of the *x* axis (the 1H) around the position and the long *vertical* axis. The **roles** x / slice / vertical of the three axes are decided for each experiment from the nuclei of its cube, never from the name of the experiment, and can be changed in the box of the experiment.

*Typical use.*
1. Process each 3D (Process tab, *Process 3D*; NUS experiments are reconstructed first, see 2j-1) and let it save its cube. Process and save an HSQC and pick its peaks (2D view, *Peaks*) in the same project, or have its peak list at hand.
2. **Cube**: open the experiment, lower the threshold until the peaks stand out, turn the box, look at a slice. Good for seeing whether a 3D is fine (a missing plane, a strong artefact, the sign of the peaks), and for the figure of a cube.
3. **Strips**: tick the experiments to compare (the HSQC-based ones: HNCO, HN(CA)CO, HNCA, HNCACB, CBCA(CO)NH ...), choose the peak list, tick some peaks, and read the same peak in all the experiments side by side: which signals are positive, which negative, where the strip of one experiment has a peak that the other lacks. Raise or lower the *level* of an experiment on its own; use *shift* when one experiment is offset against the HSQC; *rotate* and *fit width* decide how the strips are laid out.
4. Save the picture (*Save PNG* / *Save PDF*) for a note or a figure.

*What to keep in mind.*
* **Coordinates**: everything is read in the processed ppm of each cube. Experiments of one sample can differ by a referencing offset (the pulse-program notes `SR(F1)` of the HBHA(CO)NH and H(CC)(CO)NH are an example); Pheasant NMR lists the offsets and the notes (*Calibration of the axes* on the Strips page) and never applies them by itself. A *shift* of a strip is only a way of looking and does not change a cube.
* **Memory**: a cube is 100-350 MB. The Cube page shows a reduced copy; the Strips page keeps the last three cubes it read in the memory of the server.
* **One server, one open job**: the pages of 3D analysis read the saved cubes by job name, but the Cube page and the plane viewer follow the open job. With two browsers on one server, change the open job in one of them only.

## 2n-1. 3D analysis: the cube

The top row has **3D analysis** (greyed when no 3D experiment is open); its first page is **Cube**: the processed 3D cube as a rotatable box with the **isosurface** of the signals inside (not the three projections pasted on the sides). The cube must be processed (Process tab, *Process 3D*, or the saved cube of the job, which is read when the job is opened).

* **View**: drag to rotate, wheel to zoom, double-click or *Reset view* to start again. The box has the axes **F1, F2, F3 with the nucleus and the ppm**. **Orientation**: for an **HN-based experiment** (1H, 15N and 13C) the H-15N plane is the horizontal plane (1H along x with the ppm falling from left to right as in every spectrum here, 15N in depth) and **13C is the vertical axis**; for any other 3D (for example 13C, 13C, 1H) x = F3, vertical = F2, depth = F1. *Vertical axis* (automatic by default) lets you choose F1, F2 or F3 instead.
* **Threshold** (slider, log scale, and a number box): the lowest signal that is shown. Unit: **x noise** (default; the noise is the one of the whole cube) or **% of the maximum**. Typed values are kept between 1 x noise and the maximum. The first value is 2 % of the maximum (or 10 x noise if that is lower).
* **Positive / negative signals**: two switches, each alone or both, with a **colour box** for each (blue and orange to start with; click the box to choose another colour, *Default colours* brings them back). The colours are used by the surfaces, the slices, the PNG and the PDF, and are remembered in the browser (`localStorage`, for every cube). **Levels**: one for now (the box says more later). **Opacity**: 10 to 100 %; below 98 % the surfaces are transparent.
* **Region** (ppm, high to low, F1 F2 F3; empty = all): *Show this region* loads only that part of the cube (and therefore with a finer preview); *Whole cube* goes back. Fewer signals in the box, a lighter drawing.
* **Slices**: three orthogonal planes (outlined purple F1, green F2, red F3) with three sliders and their ppm. **They are synchronised with the plane viewer of the Process 3D tab**: moving a slice sets that plane in the plane viewer (the viewer shows it when you go back), and the slices start where the plane viewer is when the page is opened. The plane indices are those of the processed cube (a slice of the preview is the block middle). **On the slice the signals are drawn in full colour** (from the threshold up; fading out below it, nothing where there is no signal), like a plane of the plane viewer. **The near side of a slice is faded**: the part of the surfaces that lies between the camera and the chosen slice is drawn with only 20 % of its opacity (*Fade the near side of a slice*: the slice moved last, off, or F1 / F2 / F3; the slider sets how much stays visible), so that the signals on the plane are not hidden by the peaks in front of it while the surroundings stay in view; turning the cube changes which side is the near one. The far side of the slice is drawn as usual.
* **Preview**: a cube of 256 x 256 x 1260 points is 330 MB, so the browser gets a **reduced copy** (2 million points at most; *Preview size* chooses 0.5 / 2 / 6 million). Along each axis a block of points is replaced by its **value of largest magnitude** (the sign is kept), so a narrow peak keeps its height and does not vanish (an average would lower it). The page says so ("PREVIEW at reduced resolution: ... factors ...") whenever the copy is reduced. **The spectrum is not changed**: the plane viewer, the peaks and every later analysis use the processed cube as it is. The server does the reduction (`cube3d.py`, `GET /api/3d/volume` and `/api/3d/volume/data`), the browser the isosurface (naive surface nets: a smooth, closed surface, no tables) and the drawing (WebGL).
* **Limits**: the surface is cut at 900 000 triangles per sign (the page says so; raise the threshold or choose a region); at a very low threshold the noise makes a mass of small surfaces. The surface is open where it meets the edge of the region. **Save PNG / Save PDF** (right panel): the picture on a white background at twice the size of the screen, with dark axis labels and a line with the job, the threshold and a note when it is a reduced preview; the PDF is one page with the same picture (a JPEG, not vector: an isosurface of 100 000 triangles would be a very large vector file). Not done yet: several levels, saving the view and the threshold per job, picking a peak in the cube, strips. Tested on the HCCH-TOCSY (NUS, 256 x 256 x 1260): the preview 86 x 128 x 126, 17 000 triangles in 0.1 s at the first threshold, 98 000 at 300 x noise.


## 2n-2. 3D analysis: strips

*3D analysis > Strips* puts narrow windows of several processed 3D cubes side by side. A **strip** is the plane of a cube at one position of a *slice* axis, cut to a narrow *x* window (about 0.6 ppm of 1H) and the long *vertical* axis (13C of an HNCO).

* **Experiments.** Every experiment of the project that has a saved cube is listed; tick the ones to show. For each, the three axes get their roles (x, slice, vertical) **from the nuclei of the cube**: x = the direct 1H, slice = a 15N axis if there is one (else the first non-1H axis; of two alike axes F2, but F1 for the two 13C axes of an HCCH-TOCSY; it is only a start: every experiment has its own *slice* box, and a new experiment may follow other rules), vertical = the rest. Nothing depends on the name of the experiment, so an HCCH-TOCSY (13C, 13C, 1H) does not inherit HNCO roles. Change the roles with the two boxes if you want something else. Each experiment has its own contour level (in times the noise) and a *linked* box.
* **Positions.** Choose a peak list (the `peaks.json` of any job of the project, e.g. an HSQC): its peaks fill the table, none ticked at first. Tick the peaks to show (*Select all*, *Select none*, a tick per peak); the labels and ppm values can be edited, *x* removes a row, *Remove all* empties the table. Without a peak list, type the two ppm values (and a label) and *Add*: no peak list and no spectrum are needed for that. **A 13C HSQC list works the same way**: its positions are (1H, 13C), and they fit the experiments that have a 13C axis to slice at (an HCCH-TOCSY: 1H on F3, the 13C of the attached carbon on F2 or F1 - set it in the roles of that experiment); an HN experiment has no such axis and says so. Unassigned peaks are shown as #id. A strip whose experiment has no axis with the nucleus of the position says so (and shows nothing) instead of cutting a wrong plane.
* **Shift for a systematic difference to the HSQC.** Every experiment has two boxes *shift*, one for its x axis (1H) and one for its slice axis (15N), in ppm, and a *0* button. The shift only moves **the place where that experiment is looked at**: the cube and its calibration are not touched, the axis ticks stay in the real ppm of the cube, the dashed line marks the centre of the strip, i.e. the HSQC position plus the shift, and the small number in the strip is the plane really cut. *Shift+click* on a strip puts the clicked x position at the centre (the 1H shift is read from the click; the 15N shift is typed, since the slice axis is not seen in a strip). With *details* on, a strip with a shift says so.
* **Rotate (H-C-H strips).** When the long axis of a strip is 1H (the H-C-H version of the HCCH-TOCSY: 1H, 13C, 1H), the strip is laid **horizontal** by default: the long 1H axis runs left to right (large ppm on the left) and the narrow window of the detected 1H is the vertical axis. The box *rotate* of each experiment switches it either way. Zoom, drag and the cursor of the long axis follow the rotation; PNG and PDF too.
* **More strips on the screen.** The button *hide the panel* above the strips folds the side panel away, so the strips get the whole width (*show the panel* brings it back). *fit width to the window* (on by default) puts as many strips in a line as fit at the chosen *width* (now the narrowest strip), makes them as wide as the line allows (up to 300 px), and when a group (all experiments of one peak, or all peaks of one experiment) has more than fit, it goes on to a second line with the lines made equally long: there is no long row to scroll. A horizontal (rotated) strip stands alone in a line of its own, as wide as the window allows. Without *fit width* the strips keep the chosen width and the row can be wider than the window. PNG and PDF keep the layout of the screen.
* **Layouts.** *Same peak, experiments side by side*, or *same experiment, peaks side by side*. The order of the experiments is set with the up / down buttons of the experiment list. The page grows as tall as the strips need and scrolls (no inner scroll bar).
* **Vertical axis labels.** Only the first strip of each row has the numbers and the name of the vertical axis (the others only keep the grid lines and are narrower, so the plot boxes all have the same width and sit close together; the vertical zoom is linked anyway). The box *y axis on every strip* restores them. PNG and PDF follow the same choice.
* **Positive and negative signals, per experiment.** In the box of each experiment: a tick and a colour for the positive signals (+) and the same for the negative ones (-), and *default*, which takes the blue / orange of the Cube page again. So one experiment can show both signs, another only the positive ones, and each can have its own colours. *details* gives the largest positive and negative signal of each strip, so a sign that is present in one experiment and missing in another is seen at once (for example CA positive and CB negative in an HNCACB).
* **What a strip says**: one small number inside the strip, the ppm of the plane actually cut (in red with *outside* if the position is beyond the spectrum), and a title line with the peak label and the experiment with its job number; the title line starts at the left edge of the strip box; the text under the strip (*x title*) is the axis name (F3 1H), the peak label or the peak number, as chosen; the *show* boxes hide the peak label, the experiment / job, or add *details* (asked ppm, level, the largest positive and negative signal in times the noise). Axis names (F1/F2/F3 and nucleus) with ppm ticks, positive and negative contours in the colours of the Cube page.
* **Linked view.** The wheel zooms and a drag moves the vertical range of all strips with the same nucleus (a strip with *linked* off keeps its own); a double-click or *Reset view* returns to the whole axis. A red cursor line with its ppm and the intensity (in times the noise) follows the pointer in every strip of that nucleus.
* **Calibration.** The positions are read in the processed ppm scale of each cube. The list *Calibration of the axes* shows the offset applied and the pulse-program notes (for example `SR(F1): 1/4 SWH(F1)` of the HBHA(CO)NH and H(CC)(CO)NH, which the processing does not apply) of every experiment, and a flag marks them. Nothing is moved to make strips agree; a difference between two experiments of one sample is shown, not hidden.
* *Save PNG* and *Save PDF* write **all strips as they are on the screen** (layout, order, vertical zoom, shifts, shown / hidden labels, colours) on a white background, twice the screen size, with one footer line (project, date, x window, levels). File name `<project folder>-strips.png` / `.pdf`; the PDF is one page holding the same picture. Strips not shown (experiments not ticked) are not saved. The settings (positions, roles, levels) are remembered in the browser for the project.
* **Picked peaks on the strips** (*show: picked peaks*, the mark *circle / cross / both*, *numbers*, *± planes*): a circle, a cross or both (with the peak number) at the peaks of each experiment's own 3D peak list (picked in 3D analysis > Peak picking, section 2n-3; the `peaks.json` of the experiment) that lie on the plane of the strip, within the chosen number of planes (default 1) of its slice position and inside the window; it is for judging the picking (a ring on a signal that is not there, a signal without a ring) and is also in the saved PNG / PDF. Nothing is edited on the strips. Checked on the HNCO of ubiquitin (97 peaks): the rings sit on the peaks of the strip.
* Only **saved cubes** are used (the cube of the open experiment is read from its saved file; a cube processed but not saved is not listed). The size of a cube is 100-350 MB in memory: the last three used are kept.

## 2n-3. 3D analysis: peak picking

The same method as the 2D peak picking (2t; inspired by PINT and iPick), applied to the saved cube of an experiment (*3D analysis > Peak picking*). The noise comes from the quietest blocks of the cube, a peak is a local maximum above *threshold* x noise (positions refined by a parabola along each of the three axes, so they are between points), maxima that are one peak are merged, and the **contrast** removes what is not a peak: the height of the maximum divided by the largest of the median |value| of the three planes **and** of the three lines through it (a t1-noise ridge is a line, which the median of a plane does not see). The peaks are the peak list of the 3D experiment, `<job>/PheasantNMR/peaks.json` (the peak table with three dimensions, the direct dimension first: 1H, 15N, 13C), so the **Peaks tab** shows and edits it (assignments, delete, export; *Read peaks* and *Optimize positions* are 2D and are hidden).

1. Process the 3D and keep its cube (Auto-save, or *Save cube*). Open **3D analysis > Peak picking** and choose the experiment.
2. *Find the settings* searches the cube once (a few seconds for a 256 x 128 x 839 cube) for every candidate down to 3 x noise (the 20 000 highest are kept). From then on the numbers act at once: the count, a histogram of the signal-to-noise (grey: below the threshold; rose: removed by the contrast; green: kept), and **rings on the plane** that is shown (solid: the list; dashed: what the settings would add; a peak appears on the planes within 1.5 planes of its position). Choose the plane axis and move the slider; a click on a row of the list goes to that peak's plane.
3. *Suggest*: a cube has no clear gap between noise and peaks (t1 noise and the wiggles around strong peaks make a continuum), so it looks at the **number of peaks against the contrast**: it falls steeply while the contrast removes artefacts and becomes flat where only peaks are left; the contrast is put at the start of the flat part (threshold 6 x noise). Look at the rings and change the numbers when it is not right.
4. *Pick peaks* adds the peaks (a peak that is in the list is not added twice) and, with *fit the line shapes after picking* ticked (the default, as in 2D), fits them (with more than 300 peaks it asks first: the fit takes about 1-5 minutes; OK fits, Cancel skips); tick the ones that are not peaks and *Delete selected*, or *Clear all*.
5. **Line shape fit** (*Fit line shapes*: the ticked peaks, all when none is ticked; `fitting3d.py`): the 2D fit of 2t with three dimensions. A peak is height x line(F1) x line(F2) x line(F3), Gaussian, Lorentzian or pseudo-Voigt; peaks that overlap are fitted together (one group, one fit, on a box of the cube around the group, so the cube is never copied); the widths are shared in a group, free for every peak, or fixed; *move to the fit* puts the peaks at the fitted centres. The table gets height, **volume with its error** (percent), and the line widths (Hz) and misfit are kept with each peak. The Jacobian is sparse (each peak within +-8 widths), the residual exact.
6. **The plane**: the wheel zooms (around the pointer), a drag moves, a double click shows the whole plane; the colours of the positive and negative signals are chosen in the panel (default red / blue; they are remembered in the browser), and *show from* sets the level where the colour starts (times the noise; the colour is full at 8 times that).

* **Checked**: HNCO of ubiquitin (NUS, 256 x 128 x 839, a copy of the data): the contrast against the planes alone leaves 478 peaks at contrast 100 (the count keeps falling), with the lines too the count has a flat part at 80-90 peaks (contrast 100 to 300) and *Suggest* gives contrast 94: 97 peaks in the list (ubiquitin has 72 backbone HNCO peaks; what the others are, side chains or artefacts, was not checked, and the list was not compared with an assigned one). A synthetic cube (three peaks between points and a ridge) gives the three positions to 0.25 points (`test_picking_a_3d_cube`).
* **The fit was checked** on synthetic cubes (four peaks, two of them overlapped, one negative, noise 1): heights within 1 of the truth (300, 200, 250, -150), positions to 0.05 points, widths to 0.1, and the reported height errors equal the scatter of 12 noise realisations within a factor of two (`test_3d_line_shape_fit_recovers_the_truth_and_calibrates_its_errors`); on the HNCO of ubiquitin 97 peaks are fitted in 3.4 s (largest group 4 peaks), median misfit 0.9 % of the highest point, volume errors 0.3-0.5 % for the strong peaks. Not checked: against another program's volumes, weak and crowded cubes (HCCH-TOCSY), the speed on groups of more than 60 peaks.
* **Compared with a plain threshold and with iPick** (same HNCO, the 106 peaks of the 15N-HSQC as the reference, see `docs/PICKING.md`): local maxima above 6 x noise give 36 083 peaks (26 181 not on an HSQC peak), iPick at 8.5 x its noise 32 011 (22 552 not on one); Pheasant NMR with the suggested settings gives 97 (78 on an HSQC peak, 75 of the 106 covered) and iPick's highest 100 give 79 and 75: at the same number the two choose about the same, and Pheasant NMR finds the number itself. One cube, no hand-picked HNCO list.
* **Memory and crowded groups** (a laptop with 8 - 16 GB): *Find the settings* / *Pick* need about 3.6 x the size of the cube during the search and are refused, with the numbers, if that is more than 60 % of the free memory; the fit of a group of **more than 20 peaks is for the heights only** (positions and widths as picked: a linear fit, the page says how many peaks); *fit the line shapes after picking* is not done when more than 300 peaks were picked (press *Fit line shapes* after deleting what is not a peak). Measured on the NUS HNCO of the laboratory with 1484 picked peaks (groups of 433 and 316 peaks): 0.8 GB and 78 s; the first version of the fit needed more than 9 GB for the same peaks. `PHEASANT_MEM_GB` tells Pheasant NMR how much memory to count on (README, *Hardware and memory*).
* **Not done**: picking in 4D, and the use of the 3D list to assign.

* **Suggest by decoys (since 2026-11-26; `autopick.py`; the method in full: `docs/CLIP_DECOY.md`).** *Suggest* first asks the server for a contrast chosen by **decoys**: in a 3D, a real peak sits on a peak of
  the HSQC by (heavy atom, the 1H attached to it) - the 15N-HSQC for an HN 3D, the 13C-HSQC for a 13C 3D (in the HCCH-TOCSY the 13C belongs to the indirect 1H) - so the
  maxima on no HSQC peak of the project's table measure how many false peaks pass a contrast (the HSQC is calibrated first, the diagonal is not counted). The contrast
  is the lowest one with at most 1 % false peaks (10 % for TOCSY and NOESY, which have many weak peaks per strip). *Pick peaks* with these numbers keeps a peak that is on
  no HSQC peak only at the 1 % contrast and gives every peak its probability (1 - the local false rate; SpinWeave uses it for NOESY peaks). Without an HSQC table, and in a
  2D, the decoys are the maxima of the other sign when the strong peaks have one sign; when neither works, the flat-part rule above. The message says which was used.
  On ICV68 / ICV84 the old rule left contrast 10 on 2/3 of the cubes (4 000 - 17 000 peaks); with decoys HNCO 149-168, HNCACB 405-416, 15N-NOESY 1 125-1 348 peaks.

## 2m-3. The cursor of the 1D view

The spectrum of a 1D experiment (Phase tab) has a cursor like the 2D view. **Move the pointer**: a dashed line follows it and the line under the plot gives the position (ppm and Hz = ppm x spectrometer frequency) and the intensity of the real part (absolute, and as a fraction of the strongest point). **Click**: the strongest local maximum within about 8 pixels is taken as the peak, marked with a triangle and its ppm on the plot, and the line under the plot gives its **position** (parabola through the three highest points), **height**, **line width** (width at half height, linear interpolation, in Hz and ppm; "not found" when the peak does not fall to half height within the shown range) and **signal-to-noise** (height above the median of the spectrum divided by the median absolute deviation / 0.6745 of the shown spectrum). The numbers follow the phase: change p0 / p1 and they change. A drag still pans, the wheel zooms, **shift+click** still sets the pivot; the button **Reset view** (top right of the plot, next to ×2 / ÷2 / auto) or a double-click shows the whole spectrum again, and the button also takes the intensity back to automatic. A click on a flat region (no maximum nearby) says so. The same readout works on the 2D projections of the Phase tab (the row shown is then not a spectrum of one peak: read it as a cursor only). Not done: integrals, a list of picked peaks, multiplet analysis; the signal-to-noise assumes the shown region is mostly baseline (a crowded region gives a low value).

## 2m-2. The TopSpin title in the Info tab

TopSpin keeps what was typed at the spectrometer in `pdata/<n>/title` (the lowest processing number that has one). What people write there is not predictable (experiment, sample, concentrations, temperature, anything), so Pheasant NMR **does not interpret it**: all lines are read as they were typed (`expinfo.title_lines`) and shown (1) in the *Experiment* row of the Info tab (joined with " · ") and (2) as the **Notes** of the *Sample and conditions* card, in italics, as long as you have not written notes for this experiment (or the project). Nothing is saved by showing it. When you edit the text, your text is saved as the notes of this experiment (`PheasantNMR/sample.json`) and the title is no longer shown there; clearing the notes brings the title back. The other sample fields stay empty for you to fill. Test `test_topspin_title_is_read_whole`.

## 2m-1. Axis ticks

All spectrum plots (2D view, overlay of the 2D analysis, 1D phase view, slices, 1D stack, DOSY map, 3D projections) draw their axes with the same two functions of `phaser.html`: `axisTicks(a, b, lengthPx, minPx)` computes the ticks and `drawAxes(g, {l, t, w, h, x, y, ...})` draws them. **Major ticks** are at steps of 1, 2 or 5 x 10^k (the smallest step that leaves room for the labels, about 4 character widths in x); **minor ticks** divide a major step of 1 by 5 (0.2), of 2 by 4 (0.5), of 5 by 5 (1); the marks point outwards (6 and 3 px); the number of decimals of a label follows from the step (0.5: 1, 0.05: 2, 2: 0); grid lines run through the major ticks. Zooming changes the step and the decimals by itself. This is display only: a new plot or module calls `drawAxes` with the values at the edges of its rectangle and needs nothing else.

*the CNNShift tab (formerly Chemical shift) also saves the secondary structure by residue number (button "Secondary structure (H / E / L by residue)"): resnum, resname, ss = H / E / L, p_helix, p_strand, p_loop.*

## 2v. S2CS: structure to chemical shift (experimental)

The **S2CS** button (next to CNNShift). A structure goes in, the chemical shifts of its atoms come out. The model is S2CS GNN_1.0M v2.2 (the weights of v2.1, with the validation added in v2.2; a graph network over the residues of the structure, five networks as an ensemble; 47 atoms; heavy atoms only are read, no hydrogens or protonation are needed). It is a **numpy-only** program: no PyTorch. The model file `S2CS_GNN_1.0M_v2r.npz` (19 MB) is looked for like the CNNShift bundle (`$PHEASANT_MODELS`, `~/.pheasant/models`, `<repo>/data/models`, or `$PHEASANT_S2CS_MODEL`). The sigma of the output is a relative measure of the uncertainty: for the crystal and Boltz-2 test sets the error is about 1.0 to 1.2 times sigma, for the NMR models up to 1.5 times (CA, CB).

1. **Structure**: PDB or mmCIF, experimental or predicted. Other molecules in the file and hydrogens are ignored (said in a note).
2. **Chain**: if the file has more than one protein chain (a complex) the page asks which one; one chain is predicted, the others do not enter the calculation. Chains longer than 1500 residues are refused.
3. **Kind of structure**: crystal, predicted model (the B-factor column is taken as pLDDT) or NMR model (the first model is used); guessed from the file, change it if the guess is wrong.
4. **Atoms**: all, or the backbone (H, HA, N, C, CA, CB).
5. **Sample**: pH and temperature (optional; shifts of Asp, Glu, His, Cys side chains follow the pH a little, the backbone amide hardly). **Cysteines**: the oxidation state changes Cys CB by about 10 ppm (about 29 reduced, 40 oxidised): leave it "not told", or choose "oxidised if bonded (S–S) in the structure" (the usual case for a structure with disulfides), "all reduced" or "all oxidised". The fields are disabled for a model that does not take them.

The result: the by-residue plot (helix +1 red, strand -1 blue, sequence on the axis); the sequence coloured by the DSSP secondary structure of the structure; the simulated 15N-HSQC (one peak for each backbone NH, with the side-chain NH of Asn, Gln and Trp (not His) when all atoms are predicted; click a peak or a residue to mark it everywhere); the Ramachandran plot of the structure (the reference contours of the class of the chosen residue); the table (shift and sigma: the spread of the five networks and their own error estimate together, in ppm). **Save CSV** (chain, residue, resname, atom, shift, sigma) and **Save NEF** (a NEF chemical shift list; methyl groups with the `%` wildcard and CH2 pairs as x / y: the model gives no stereo-specific assignment) and **Save Sparky / Poky** (the resonance list of Sparky / Poky, `Group Atom Nuc Shift SDev Assignments`: a methyl group is one atom, for example `A5  HB  1H`; the one HA of a Gly is HA2 and HA3; SDev is the sigma).

Limits: the shifts of one rigid structure (no exchange, flexibility, ligands or other chains); the two protons of a CH2 are not told apart; side-chain values are less accurate than the backbone ones (see the S2CS documentation).

## 2w. SpinWeave (AutoAssign): automatic assignment (experimental)

The *SpinWeave* button, next to *S2CS*. A page without a spectrum: it takes the **peak tables that the experiments of the project already have** (*Peaks* tab, saved as `peaks.json`) and tells, for every peak of the 15N-HSQC, which residue of the sequence it belongs to, with a **probability**. The method and its numbers are in `docs/SPINWEAVE.md`; the command line version is `pheasant autoassign backbone FOLDER --sequence SEQ`.

1. **Sequence**: letters or FASTA, and the number of the first residue. Empty is fine when you give a structure (below): the sequence of its chain is used.
2. **Peak tables**: the experiments of the project that have a saved peak table, with the kind of experiment guessed from the experiment type (15N-HSQC = the roots; HNCA, HN(CO)CA, HNCACB, CBCA(CO)NH, HNCO, HN(CA)CO; optional: (H)N(CA)NNH, C(CO)NH, 15N-TOCSY-HSQC, HBHA(CO)NH, H(CCO)NH, 15N-NOESY-HSQC). Tick the ones to use and **correct the kind where the guess is wrong: it is remembered** (the kind goes into the experiment's own Pheasant NMR folder, the ticks and the other choices into the project), so it does not have to be set again. Exactly one 15N-HSQC and one table of each kind (two HNN tables are fine).
3. **Expected shifts**: random coil statistics (no structure needed, the weakest), **a structure you upload (PDB / mmCIF; the S2CS model predicts CA, CB and CO of every residue and their width in the background)**, the S2CS run of the project, or a NEF shift list. With a structure the assignment is clearly surer (ubiquitin: 73 against 59 certain residues).
4. **Options**: the 15N-NOESY for the links, unfolding of the HNN lists, the sign of the CB peaks.
5. **Run SpinWeave** (the large blue button; a few seconds).

**The result.** The success numbers (residues assigned of those that can have an HN, the **success rate first** (the residues that can have an HN assigned with p >= 80 %), the **completeness** (residues with an assignment at all, and the share of the backbone shifts found), certain at p >= 98 %, >= 80 %, 10 to 50 %, failed (below 10 %: a root was placed, the assignment is not claimed and counted as not assigned), N / H / CA / CB / CO found; the confidence plot has the axis from 0 to 1.1 so that a bar of 1.0 is seen), the **confidence by residue** (a bar for every residue; the stretches to look at, not assigned or p < 80 %, are shaded and listed), a **FLYA-like overview** (a column for every residue and a row for every atom N, H, CA, CB, C'; colour = probability of the root behind the shift, grey = expected but not found, blank = cannot exist; the CA, CB and CO of a **proline** are taken from the next residue, which sees them as i-1; the side-chain atoms will be rows of it), a colour map of the sequence, a table (N, H, CA, CB, CO, probability, class, consensus; click a residue) and the calibration. **Save**: CSV; a Sparky / Poky list of the assigned HSQC peaks (`M1N-H`; importable in the *Peaks* tab and in Poky); a report text (numbers, stretches to look at, residues assigned but not certain); the confidence plot and the overview as PNG or PDF (white pages, title, numbers); and **Secondary structure (CNNShift)**, which hands the assigned shifts to CNNShift and opens the *CNNShift* tab with the helix / strand propensity, phi / psi and the Ramachandran plot of your assignment.



* **A tag before the protein**: type the whole construct (e.g. GSGGS + the protein) and give the first residue the number that keeps the protein's numbering (GSGGS + ubiquitin: *first residue* -4, so M1 stays 1 and the tag is G-4 ... S0). A structure (S2CS, autoNOE, structure calculation) that lacks the tag is placed on the sequence by itself; the tag simply has no atoms there.
* **Two amides in one HSQC peak**: an amide that at least three triple-resonance spectra show where the HSQC has no peak of its own (two amides picked as one HSQC peak, 0.01-0.02 ppm apart in 1H) becomes a root of its own (a warning lists them), and a 3D peak goes only to the nearest root. Two residues **exactly** on one amide position (no 3D separates them) are recognised by two CA(i-1) values, each confirmed by a second spectrum, and the root is used for both residues; their CA / CB / CO are split by the neighbours. The writeback labels a 3D peak at such a position with the residue whose shifts it matches, and the HSQC peak with one residue plus `also` = the other.
* **Side-chain NH2 of Asn / Gln**: pairs of HSQC peaks with the same 15N and two 1H shifts (0.25-1.3 ppm apart) that no backbone residue took, confirmed by the cross peak between the two protons in the 15N-TOCSY / 15N-NOESY, are put on the Asn / Gln whose side-chain shifts (HB / HA of Asn, HG / HB of Gln, and their carbons) the NH2 strips show; **only confident ones (p >= 0.8) are given a residue**, the others are listed with their candidates (a residue that two pairs fit nearly equally is given to neither: *contested*). In NH-selective triple-resonance spectra the NH2 protons often sit 0.3-0.8 ppm upfield in 15N (the NHD isotopomer); this offset is measured per spectrum and applied to the NH2 only, and the backbone amides of the same spectrum are checked: if they are off too, the warnings say the whole spectrum needs calibration. The writeback labels them `N25ND2-N25HD21` (downfield H?21, upfield H?22: not stereo-specific).
* **NOESY rescue** (on by default when a 15N-NOESY is ticked): with a structure (the one given for the expected shifts, else the latest structure calculation of the project), the 15N- and 13C-NOESY check the confident placements and place free HSQC peaks on residues the triple-resonance spectra could not place (p >= 0.8). A placement the NOESY doubts is changed only when the rescue puts the residue elsewhere; otherwise it stays with a note. The first and last two residues of the structure are left alone (flexible ends). The warnings say what was placed, moved or doubted. A rescued residue is **tentative** (*NOESY?* in the table) until a structure calculation confirms it: the calculation checks it with its final ensemble (`FINAL/assignment_check.json`) and the next SpinWeave run marks it *NOESY ✓* (confirmed) or does not place it there again (rejected). Tentative residues are not written into the peak tables unless *also the tentative ones* is ticked.



* **Three numbers**: at the top, the backbone and the side chains as *confident / probable / assigned* (p >= 0.8 / p >= 0.5 / assigned at all). The *Assignment summary* under them shows the same three numbers for every class of atom (N, H, CA, CB, C', HA, HB, side-chain C and H beyond CB / HB, NH2) with a bar in three shades; *Return the assignment to the spectra* is right under it. The table of the peaks of every spectrum (below the residue map and the table) sorts them into **explained** (every dimension on an assigned atom), **unused** (a real peak: it sits on a peak of the 15N- or 13C-HSQC, assigned or not; the assignment did not use it) and **noise** (on no HSQC peak).
* **Side chains v2** (`docs/SIDECHAIN_V2.md`): the residue's own strips come first (C(CO)NH carbons, H(CCO)NH / HBHA(CO)NH protons of the next amide, 15N-TOCSY protons of its own amide), the CCH / HCCH-TOCSY confirm them at the places of the residue's other groups, and the TOCSY is walked for atoms without HN evidence. Every atom has **Pf** (the peak is real) and **Pa** (it is this atom's), p = min(Pf, Pa), the spectra that show it and a status (*hn*, *tocsy*, *shared* = an overlapped peak with two atoms, *ambiguous* = a peak that two or three atoms share between them, *prior*). An atom seen in one spectrum only can still be confident. Option `sidechain_method`: `v3` (default: HN pairs first, then the TOCSY, then v2 for the rest; `docs/SIDECHAIN_V3.md`), `v2` or `v1`. Before any matching every axis is synced to the 13C-HSQC, including the 1H of the 15N-edited strips (a warning when it is off by 0.02 ppm or more).
* **NH2 offsets**: in NH-selective triple-resonance spectra the NH2 protons often sit 0.3-0.8 ppm upfield in 15N (the NHD isotopomer); the offset is measured per spectrum and proton and applied to the NH2 only; when the backbone amides of the spectrum are off too, the warning says the spectrum needs calibration.

**the 13C baseline.** The shifts are reported on the data's own 13C reference (after the calibration between the spectra); the expected shifts are only used to score, so the tables do not move with the predictor, and the side chains sit on the same 13C baseline as the backbone (the 13C-HSQC is placed onto the measured CA / CB). Under the result, **13C reference check** shows, for every run, a LACS-like estimate of a possible 13C offset of the assigned CA / CB and CO (measured − expected, with a 95 % interval) and the residues whose CA / CB are far from the lines (worth a look). Even when your spectra were referenced to DSS or water, read it; **Apply** moves every carbon of the result (and the 13C offsets of its spectra) by the suggested amount, **Undo** puts it back. Whether to apply it is your decision; nothing is applied by itself. An offset within about ±0.2 ppm is within the uncertainty of the check.

**Writing the labels.** *Write the assignment into the peak tables* puts the residue and atom labels of the last run into the peak tables of the experiments that took part (backbone, NH2; `preserve` keeps labels of another source); nothing is written by itself. The tables are copied to `<job>/PheasantNMR/before-spinweave/` the first time.

**What it does not do.** The **side-chain 13C / 1H assignment** (13C-HSQC, HCCH-TOCSY, 13C-NOESY diagonal; see `docs/SPINWEAVE.md`) needs a structure (S2CS) as the source of the expected shifts; the NOESY assignment itself is not done yet. Without an HNCACB (or CBCA(CO)NH) or an HNCO the result is weaker; the page and the command say so. **The diagonal of the HNN** needs no setting: a peak whose origin 15N equals the 15N of its strip is the diagonal and is not used for the links, the other peaks are partners (see `docs/SPINWEAVE.md`). The result is saved in the project (`PheasantNMR/autoassign.json`).

## 2x. auto NOE & Structure: NOESY assignment and structure from a template (new in 0.6, experimental)

The top-level tab **auto NOE & Structure** is one page. Inputs: the **assigned atoms** (the last SpinWeave result, or a shift table with the sequence), the **NOESY tables** of the 15N- and 13C-NOESY-HSQC (the saved peak tables, or the processed 3D cubes picked at a chosen depth: strong peaks only, standard, weak, very weak peaks included) and a **template structure** (PDB / mmCIF; required). The button **Run autoNOE** only guesses the NOESY assignment (probabilities per peak, completeness, self-check, write-back into the peak tables): `docs/AUTONOE.md`. Below it, **5. Structure** has the button **Calculate structure**: it takes the same inputs and calculates the structure in steps, with the **template** guessing the NOE assignment (nothing is compared with any other structure, because a user has none).

0. **5a or 5b**: *5a template-based refinement* starts from the coordinates of the template; *5b ab initio folding and refinement* (experimental) starts from a stretched chain and uses the template only to propose the NOE candidates (torsions from CNNShift, H-bonds once the secondary structure agrees, 1000 K, 20, 50, 200 or 700 ps per conformer, GPU only; `docs/STRUCTURE3D.md`).
1. **Choices**: *device* GPU (default) or CPU (then the number of CPUs); *size* = number of conformers (quick 10 / 20, standard 20 / 50, full 50 / 100); on a GPU the annealing of a conformer lasts 700 ps (default) or 50 ps (5a; 5b: 200 ps by default, or 20, 50 or 700 ps), on the CPU 20 ps (5a only); *water refinement (GPU only)*; torsions from the template and / or from CNNShift.
2. **Steps** (shown as columns, the latest on the left): **Anchor, Backbone, Methyl, Side chains, Ambiguous** (rounds that, in 5a, assign the NOEs again from the ensemble of the round before and start from it, from the clearest contacts to the ambiguous ones; in 5b every round starts from a stretched chain and the template proposes the NOE candidates), **Screen** (intensity classes, every NOE checked by its violation, by a hold-out fold and by a reverse assignment), **Clean** (the NOEs that fail two of the three checks are left out; the 20 lowest-energy conformers) and **Water** (refinement in explicit water, no annealing, no water or ions in the output).
3. **Running it**: the calculation is a separate worker process (OpenMM), so the page can be reloaded; *Stop* ends it (a second press at once); the page shows the step, the time left, the status table, a quick view of the ensemble and a CYANA-style table. **Runs** lists the earlier runs of the project (they open with their results and *Parameters of this run*).
4. **Output** (per step): `<step>-all.pdb` and `<step>-select_ensemble.pdb`; the **NOE restraints** (the NOEs Clean used, and all NOEs with their class) in **NEF, CYANA `.upl` and XPLOR-NIH `.tbl`**; the final **torsion** (`.aco` / `.tbl`) and **H-bond** (`.upl` / `.tbl`) tables and `final_restraints.nef` (all restraints in one file). A group NOE (methyl, CH2, ring) is a r^-6 sum over the proton pairs of the two groups.
5. **Needs** OpenMM and PDBFixer in a Python of their own (`PHEASANT_OPENMM_PYTHON`); a GPU is strongly advised: on one CPU thread a standard conformer takes hours.



* **Intensity classes with wider bounds**: the class of an NOE still comes from its calibrated distance (strong <= 2.7, medium <= 3.5, weak <= 5.0 A, very weak above), but the upper bounds are 3.0, 4.0, 5.5 and 6.0 A (lower bound 1.8 A), because the intensities give the distance only roughly.
* **NOEs on overlapping strips**: one peak is one volume; when its strip (the amide, or the C-H group) overlaps another assigned strip, the volume belongs to more than one strip and says nothing about one distance: such an NOE is 1.8-6.0 A (class *overlap*) in every step and is not used to calibrate the classes.
* **Torsion windows and H-bonds are checked like the NOEs** (on by default; `check_geometry: false` in the setup switches it off): a window or H-bond that is violated in Screen (more than 5 degrees outside / H...O over 2.9 A), more than 20 degrees outside when its hold-out fold leaves it out, or that belongs to a residue whose assignment is not trusted (p < 0.1) is left out of Clean and Water with two of the three flags (`FINAL/torsion_hbond_table.csv`). Ubiquitin: Ramachandran outliers of Clean 0.34 % (1.08 % without the checks).
* **The cycle table** has rows for the torsion windows and H-bonds in every step: used, violated by more than 5 / 20 degrees (torsions) or 0.5 A (H-bonds), and left out after Screen.

**Table 1 and deposition files.** When a run is finished, *Table 1 and deposition files* (among the downloads of the run) writes `<run>/deposition/` and downloads it as a zip: Table 1 (txt, md, csv, html for Word), the chemical shifts as NMR-STAR 3.1 (BMRB), one NEF with the shifts and the final restraints (wwPDB OneDep), the ensemble as mmCIF, and `checks.txt` (what to look at before deposition). Rules and contents: `docs/DEPOSITION.md`.

autoNOE weighs an assigned shift by its probability p (p on the assigned shift, 1 - p on the predicted one) instead of taking every shift with p >= 0.5 as exact, and every NOE says where its atoms' shifts came from (assigned p >= 0.8, probable 0.5-0.8, predicted); the autoNOE table shows explained / unused / noise per experiment. *Table 1 and deposition files* opens a window: Table 1 (copy it into Word or Excel), the checks, and the files to download one by one or as a zip (made once, kept in `<run>/deposition/`; *Make again*). Table 1 has a third RMSD to the mean, over the **helix + strand residues by CNNShift** from the assigned shifts, and counts the NOEs by the source of their shifts. The 3D view of a step shows its selected ensemble and says how many of how many conformers. **Fixed**: the NEF and XPLOR NOE files wrote the protons of an ambiguous group that spans several residues (overlapping strips) with the residue of its first atom; the calculation itself was right (CYANA files too). Older runs: `python -m pheasant_nmr.structure.calc3d.export RUN_DIR` writes those files again (the old ones go to `restraints/before-fix-20261120/`); the deposition files are made from the right list either way.

**How autoNOE assigns the peaks and how the structure calculation uses them** (the likelihood, the null, reciprocity, the rounds, Screen with hold-out folds), with a comparison with CYANA / CANDID, ARIA, PASD, ASDP and ARTINA: `docs/AUTONOE_METHOD.md` (the statements about the other programs are still to be checked against their papers).

**5c. Xplor-NIH.** The third choice under *5. Structure* (next to 5a and 5b) runs Xplor-NIH (`fold.py` of the lab: extended chain, torsion-angle dynamics). Its settings take the place of the 5a / 5b ones: the run whose peaks, shifts and template are used (default: the latest finished 5a / 5b run with 3D NOESY only); the **NOEs**: *all NOEs from the template* (default: every peak assigned from the template at once, nothing screened, up to 7 cycles, stopping when a cycle leaves nothing out) or *the clean tables of the run* (the final NOE, H-bond and torsion tables of a finished run, 2 cycles); 100 or 150 structures; the number of Xplor processes (SMP; default half of the physical cores, one thread each); the cycles; the water refinement of the 20 lowest of the last cycle (OpenMM, as step W). After each cycle the NOEs violated by > 0.5 Å in at least half of the 20 lowest-energy structures are left out of the next (none when fewer than 10 structures). The result shows the NOE assignment from the template, the NOEs left out per cycle, the statistics of the Xplor and the water-refined ensembles side by side (violations of the last table and of the source run's final table, precision, Ramachandran, clashscore, RMSZ, RMSD / TM to the source ensemble and to the template) and the largest remaining NOE violations. Files: `structure3d/xplor-<time>/`; the card on the right shows the state and results of the 5c runs; the page names runs "5a · <time>", "5b · <time>", "5c · <time>". Needs Xplor-NIH (Projects page, Programs) and the OpenMM Python.

**Stereospecific swap (switched OFF).** A swap of SpinWeave's non-stereospecific pair names (CH2 2 / 3, Val / Leu methyls 1 / 2) during the
structure calculation was built and tested on ICV68; it did not pass (a control with every name swapped first did not come back to the same assignment, and Xplor-NIH
with floating pairs agreed with the template no better than chance), so it is off. The pairs keep SpinWeave's names (ambiguity code 2 in the deposition files).

**Limits.** The result is a **refinement of the template by your NOEs, not an independent structure determination**: the ensemble stays close to the template and is tighter than a real NMR ensemble. Checked on **ubiquitin only** (one protein, 1UBQ as the template, template-based measures); the violation maps, not the TM-score, show where the NOEs and the template disagree. Not done: RDC, torsion-angle dynamics, NOE-to-shift feedback (a missing or wrong shift is not corrected from the structure yet). Details, numbers and files: `docs/STRUCTURE3D.md`.

## 2y. Structural quality: Ramachandran, rotamers, clashes, restraints and violations of a model or an ensemble (experimental)

The **Structural quality** tab (next to *auto NOE & Structure*) analyses an ensemble: choose a run of *auto NOE & Structure* of the project and one of its ensembles (the final one, Water or Clean, is first; every step has one) or a PDB / mmCIF file, say whether the clashes with hydrogens added are to be checked, and press **Analyze**. The page shows cards with the mean, standard deviation, minimum and maximum over the models (Ramachandran favored and outliers, rotamer outliers, bond and angle RMSZ, clashscore with hydrogens, heavy-atom clashes, flips; green / orange / red by guide values from X-ray structures), the table of the models, the **spread of the ensemble per residue** and, for the ensembles of a run of *auto NOE & Structure*, the **restraints against the ensemble**: the NOEs, H-bonds and torsion windows used (by experiment, intensity class and |i-j| = 0, 1, 2 to 4, >= 5), the **NOEs per residue**, a **contact map** (the NOEs, the contacts of the ensemble and the H-bonds) and the **list of the violated NOEs** with what they are (range, experiment, candidates, assignment probability, the checks of Screen). **Full report (HTML)**, **Models (CSV)** and **Result (JSON)** are saved from the page; analyses are kept in `<project>/PheasantNMR/quality/` and can be opened again. The analysis is ifacekit's (copied into the program; it needs `gemmi`); the numbers are a guide for an NMR ensemble, because the grids and clash rules come from high-resolution X-ray structures. Details: `docs/QUALITY.md`.

## 2z. RDC: the RDCs of a structure from its shape, and the alignment from measured RDCs (experimental)

The **RDC** tab (after *Structural quality*) works on a structure: an ensemble of a run of *auto NOE & Structure* of the project, a **PDB file**, or a **PDB entry fetched from the RCSB by its code** (*Fetch*; needs an internet connection). The amide and alpha hydrogens that the structure lacks are built from the heavy atoms (check box; N-H and CA-HA need them; the directions agree with a structure that has them to 1-2 degrees on ubiquitin). Two ways:
1. **predict**: choose the medium (bicelle with the wall normal perpendicular to B0, flipped bicelle, phage rods, neutral stretched gel - the last is **not validated**), optionally Da(NH) (empty: 10 Hz; the strength of the alignment is not predicted, only its orientation and rhombicity); the result is the tensor (Da, R), the N-H RDCs along the sequence (PNG and PDF) and the table of the predicted N-H, CA-HA, C'-N and C'-CA RDCs (CSV, or PALES format).
2. **fit** (the reverse way): load the measured RDCs (NMR-STAR, XPLOR / CNS, PALES, or columns `resid1 atom1 resid2 atom2 value [error]`; one medium is one data set, several sets in one file are fitted one by one, the sign as measured). For every data set: **Da(NH)** and **R** with their uncertainties (200 resamplings), the degree of order, the orientation (Euler angles and the angles of the main axis to the axes of the molecule), **Q** and the **Q of the leave-one-out prediction**, the plot of calculated against measured RDCs, the N-H RDCs along the sequence with the measured ones as dots, and which steric medium resembles the data. About 20 or more RDCs with directions that are spread are needed per medium. Da and R are results of the fit, not inputs.
Checked on the RDCs of ubiquitin 1D3Z (12 data sets, two media) and 2K39 (36 data sets): N-H fit Q 0.046, the shape alone predicts the bicelle media with r 0.85-0.97 and a third of the 36 media of 2K39; the media with a charge are not predicted (steric models only). Every bond type is used with the sign of N-H. Details, definitions and limits: `docs/RDC.md`.

## 2s. Window functions

Before the Fourier transform every dimension is multiplied by a **window function** (apodization). Pheasant NMR has the NMRPipe set, with NMRPipe's names and parameters; ``t`` is the time from the first point, ``aq`` the acquisition time of the dimension, the first point is multiplied by ``c`` (0.5 is the usual value; it keeps the baseline flat).

| Type | Parameters | Window |
|---|---|---|
| **SP** sine bell | off, end, pow, c | sin(pi off + pi (end - off) t / aq) ^ pow; off 0.5, end 1, pow 1: a cosine bell |
| **EM** exponential | lb (Hz), c | exp(-pi lb t) |
| **GM** Lorentz-Gauss | g1 (Hz), g2 (Hz), g3 (0-1), c | exp(pi g1 t - (K pi g2 (g3 aq - t))^2), K = 1/(2 sqrt(ln 2)); g1 sharpens the lines, g2 is the width of the Gaussian, g3 where it peaks (fraction of aq) |
| **GMB** Gauss-Lorentz | lb (Hz), gb (0-1), c | exp(-a t - b t^2), a = pi lb, b = -a / (2 gb aq); lb negative for resolution enhancement, gb where the window peaks (gb 0: exponential) |
| **TM** trapezoid | t1, t2 (points), c | rises over the first t1 points, falls over the last t2 points |
| **TRI** triangle | loc (point), lHi, rHi, c | from lHi up to 1 at the point loc (default: the middle), down to rHi |
| none | | no window |

*Where.* **Phase tab, box *Window functions (apodization)***: the direct dimension, and (2D) the indirect dimension, which can be *same as direct*; for a 1D experiment one window. The little plot shows the window on the real number of points with the acquisition time, so a GM or GMB is seen before it is used; changing a value redraws the projection. **Process 3D card**: one window for each of F3 (1H), F2 and F1 of the cube; the defaults of the 3D recipe (sine bells, 0.98 end) stay until you change one, and only a changed window is stored with the cube parameters (`PheasantNMR-3D.params.json`, `options.win`).

*Parameter files.* `sp.type = gm`, `sp.g1 = ...` (direct, and indirect unless `sp_ind.*` is given), `oned.type` for 1D; an older file has no type and is read as a sine bell (1D: `oned.win`).

*Check.* The windows were compared with NMRPipe (`GM`, `GMB`, `TM`, `TRI`, `EM`, `SP`) point by point on a real 1H FID with `tests/check_windows_vs_nmrpipe.py`: relative differences 1e-4 to 1e-3 for GM (float precision of NMRPipe's output, the window grows by e^16 at its end for the values tried), 8e-6 GMB, 1e-7 TM, 4e-7 TRI, 2e-7 EM, 2e-6 SP. TRI with the apex at the very first point behaves differently from NMRPipe (use loc 2 or more).

*Resolution enhancement and noise.* GM and GMB with negative lb trade signal-to-noise for narrower lines: use them where lines are resolved at the cost of noise (small molecules, 1D), seldom on protein 2D / 3D data; the 2D / 3D defaults are unchanged.

## 2t. Peak picking and fitting: 2D analysis > Peak picking

**Inspired by PINT and iPick, this is Pheasant NMR's own 2D peak picking.** From **iPick** (Lee group; BSD 2-Clause) the plan: a noise level, a threshold in times the noise, local maxima, a minimum distance and a drop factor to merge what is one peak, and a look at how reliable each peak is. From **PINT** (Ahlner, Niklasson, Lundstrom and coworkers) the fit: peaks that overlap are grouped and fitted together with line shapes, which gives heights and volumes with their errors even in a crowded place. The code is Pheasant NMR's own, and the details differ (below). The page is the first place of every 2D analysis: the peak list that you make here is the one that Peak ratios, CSP / Kd, Relaxation and IPAP read.

**The point of the page: combine the threshold and the contrast.** A single threshold cannot separate the peaks from the noise: a threshold low enough for the weak peaks lets in hundreds of noise maxima, and the ridges of t1 noise and the wiggles and feet next to the strong peaks (the weak "satellites" of a strong signal) are higher than the noise. Two numbers do it:
* the **threshold** (in times the noise of the spectrum; the noise is taken from the quietest regions, not from the whole spectrum, which is larger the more signal there is) removes what is too weak;
* the **contrast** (the height of the peak over the median |value| of its own row and column) removes what is not a peak: a t1-noise ridge or the foot of a strong peak raises the whole line and fails; a real peak does not.
Together they filter out most of the noise peaks and the satellite peaks and leave the real ones. On a 15N-HSQC (below) the maxima above 6 x noise are 356 without the contrast and 94 with a contrast of 10, and the 76 peaks picked by hand are found just as well (72 of 76 in both); the noise maxima have a signal-to-noise of 5 - 13 and a contrast of 2 - 6, the peaks above 90 and above 30. **This is more accurate than automatic picking with one threshold**, and you set the two numbers by eye, with the preview, for your own spectrum.

**Simulating the picking before you pick: *Find the settings*.** The page shows what the two numbers would pick, without picking anything:
* on the spectrum, **rings** mark the candidates that pass and **grey dots** the ones that the contrast test throws out (the ridges and the feet), updated as you type;
* a **histogram** of all the candidates (the local maxima above 3 x noise) by signal-to-noise, with the threshold as a line: pale bars are below the threshold, grey bars fail the contrast, coloured bars pass. A good setting leaves the gap between the noise on the left and the peaks on the right;
* **Suggest settings** looks for that gap (the split of the log signal-to-noise with the largest variance between two clear groups) and sets the threshold a little below its middle, so that weak peaks stay; the contrast is changed only when a small group of low-contrast candidates is still there; check the rings and adjust.
This is what makes the picking quick and trustworthy: you see the effect of the numbers at once, and the rings guide the eye to the threshold that picks the number of peaks you expect.

**Steps.**
1. Process the spectra and save them (2D view, *Save*), then open 2D analysis > Peak picking and **tick the spectrum** in the list on the right (the first one ticked is the one that is picked, unless *every ticked spectrum* is chosen).
2. Look at the histogram and the rings; set the *threshold* and the *contrast* (or press *Suggest settings* and adjust). Choose positive, negative or both signs.
3. **Pick peaks.** The peaks go into the peak list (`peaks.json`) of the experiment; the new ones are added, the ones that are there stay. With *then fit the line shapes* ticked (the default) every peak of the list is fitted at once (overlapped peaks together; height, volume with its error, line widths).
4. **Clean the list** in the same page: the table (signal-to-noise, height, volume with error, source) and the marks on the spectrum are the same list: tick peaks in the table or click them on the spectrum, *weak: S/N below ...* ticks the likely noise, *Delete selected*, *Clear all peaks*, *Undo* (20 steps); with *edit peaks on the spectrum*, drag a peak to move it, right click to delete it, click an empty place to add one.
5. The other pages (Peak ratios, CSP / Kd, Relaxation) have no picking of their own: they read this list. *Match first <-> last* (titration, three spectra or more) also picks the last spectrum and pairs the peaks that vanished with the ones that appeared.

**How the picking works.** (1) The **noise**: the spectrum is cut into blocks, the noise of a block is its median absolute deviation / 0.6745, the noise of the spectrum is the lower quartile of the blocks. (2) The **candidates**: points that are the largest of their neighbours (half width one point) and above the threshold. (3) **Merging**: maxima closer than one point, or whose valley between them is higher than 0.8 x the lower of the two, are one peak (iPick has the same two parameters). (4) The **position and height** from a parabola through the three points around the maximum, in each dimension. (5) The **contrast** test (not in iPick). Each peak keeps its signal-to-noise, contrast and width at half height.

**How the fit works** (the part after PINT). Peaks closer than 2.5 x the line width in both dimensions are one group, fitted together on their box plus 2 x the width on every side, **with every peak of the list in the fit** (so a neighbour is not left out). A peak is `height x line(15N) x line(1H)`; the line is Gaussian (default, as in PINT), Lorentzian or pseudo-Voigt; each peak has its own widths or the group shares one pair; the positions may move by up to 1.5 points (or stay); a constant baseline per group. The **volume** comes from the fitted height and widths, with an **error** from the fit (scaled by how well the shape fits, so a misfit makes the error larger) or by resampling. Volumes are in (units of the spectrum) x points x points.

**Series: *Fit the series*.** For a relaxation series or a titration the page fits the peaks of the list in every ticked spectrum: the strongest spectrum is fitted freely and the others get only their heights at its positions and widths (relaxation), or the positions may move a little from one spectrum to the next (titration). **Relaxation, CSP / Kd and Peak ratios then use these heights, with their errors, instead of the highest point near the peak** (section 2o): a signal that has decayed comes out as about zero with its error and not as the noise maximum, overlapped peaks are separated, and each point of a decay weighs by its own error.

**Checks.**
* *Picking against a hand-made list and against iPick*: a 15N-HSQC (128 x 842 points, 76 peaks assigned by hand; tolerance 0.3 ppm in 15N, 0.03 ppm in 1H). iPick (multiplier 8.5, installed from its repository): 163 peaks, 75 of 76 found. Pheasant NMR (threshold 6, contrast 10): 94 peaks, 72 of 76 found; the peaks that Pheasant NMR has and the list has not are mostly real (Asn / Gln side-chain NH2 pairs, signal-to-noise 100 - 350).
* *Fit*: synthetic overlapped peaks (volumes unbiased within 1 %, the one-sigma error covers the true volume in 66 - 71 % of the fits); on that spectrum the fitted volume equals the box sum for the peaks that are alone (1.00) and is a median of 0.53 of it for peaks in groups of three or more, where the box sum counts the neighbours; median misfit 4.3 % of the highest point (a Gaussian is not exactly the line shape of a spectrum with a window and four points per line); median volume error 5.3 % with own widths.
* *Series*: a T1 series (84 peaks, 12 delays): the same median R1 as the highest points; differences up to 0.59 per second in overlap groups; with the signal made to vanish at the long delays the fit gives the true rate and the highest points a rate 4.5 % too low. `tests/check_series_fit_vs_max.py`.
* Not checked: against PINT itself (it was not run) or against another peak picker on other spectra than that one; 13C-HSQC spectra of a fully labelled protein (the number of maxima is too large for a hand-made list); 3D; true J satellites. The contrast test can reject a real weak peak that sits in the same row or column as a very strong one: look at the grey dots.

**Where the details are.** `docs/PICKING.md` (numbers, the plan, the licence note), `pheasant_nmr/picking.py`, `pheasant_nmr/fitting.py`.

## 3. Typical workflow

1. `pheasant phase /path/to/experiment/11` (or the project folder holding 11, 15, 21 …; the experiments are then listed in a sidebar on the left, click to switch) opens the browser app on the **Phase** tab.
   If saved parameters (`PheasantNMR/PheasantNMR.params`, or a loose older file) are found for the experiment they are put into the controls when it opens, without a question; press *Process & view 2D* to use them, or *Zero phases* to start again (a saved spectrum is shown by itself).
2. **Direct dimension tab:** the 1H projection is shown: the first increment (t1 = 0), which equals the sum of the final spectrum over 15N (the extract region only, if one is set). Press **Auto p0**, then
   fine-tune with the p0/p1 sliders (arrow keys: p0 ±1°, shift ±0.1°; up/down: p1). Shift-click sets the pivot.
3. **Indirect dimension tab:** same for the 15N dimension, on the projection onto 15N (sum over the 1H points of the amide region 12–5.5 ppm, or of the extract region if one is set).
4. Optional: tick **POLY** (baseline correction) for either dimension; choose the **ZF** factors (zero filling per dimension, default 2×);
   tick **LP** (linear prediction) to extend the 15N FID (order, number of added points; 0 = double; the Indirect tab previews it);
   tick **Extract region** to keep only a 1H range (default: the whole spectrum is kept, water included); type from/to, or zoom the Direct plot and press *Use zoomed view as range*.
   Copy the settings to other experiments with **Copy parameters…** (under the 2D view) (writes `<job>/PheasantNMR/PheasantNMR.params` into the chosen folders;
   processing is not run). In the 2D view, contour level, spacing, sign toggles and zoom window are stored in the same file
   (`display.*`), saved by themselves a moment after you change them (with *Auto-save* on, see 2g), and restored the next time the experiment is opened.
   **SOL** (solvent suppression) subtracts the slowly varying part of each FID (direct dimension; half-width and shape adjustable).
   **Referencing** places the 1H zero so the water peak sits at its temperature-dependent shift (temperature from the data, water taken at the
   carrier, or the values you type) and derives 15N / 13C from it (IUPAC ratios); leave it unticked to keep the nominal carrier-based axes.
   For **IPAP** data a *IPAP* block appears: phase the IP spectrum; AP follows with the offsets shown (F2 -90, F1 +90 by default) and scale k.
5. Press **Process & view 2D**. You land on the **2D view**.
   To refine the phases there, press **Phase on slices…** and click a peak (**A**), then a second peak (**B**, far from A in the dimension you are phasing).
   Choose the dimension to show (**1H slices** or **15N slices**); each peak's slice is drawn in its own panel, zoomed on that peak, both with the same p0/p1; **the two panels are linked**: wheel (zoom) and drag (pan) in either one move both, so they always show the same width and the same offset from their own peak (double-click goes back to the default window) (A and B are marked on
   the 2D spectrum; later clicks alternate between A and B, or set *the next click sets* by hand). The pivot starts at A, so **p0 at the pivot** phases A and **p1** then corrects B
   (*Pivot at peak A / B* moves the pivot without changing the phase at it; *Auto p0* uses the visible windows of both). The phase of the other dimension is kept; switch the dimension to adjust it.
   Then **Process**: both phases are applied, the spectrum is re-processed and the slice panel closes. Shift+click moves the pivot; the preview ignores POLY and LP.
6. Look at the spectrum. If it looks mirrored in 15N, press **Check orientation** (a statistical hint), then
   **Flip & re-process** if you agree.
7. Satisfied? Nothing to press: with *Auto-save* on (the default) every *Process* has already written the processing record (`<experiment folder>/PheasantNMR/PheasantNMR.params`) and the spectrum (`<experiment folder>/PheasantNMR/<number>-PheasantNMR.ucsf`, which is displayed
   automatically the next time the experiment is opened). **Save parameters as…** and **Save .ucsf as…** write a copy of what you are looking at to a path you type (also when *Auto-save* is off). A 3D cube is the exception: it is saved only when you press *Save cube*.

The same result can be reproduced without the browser:

```bash
pheasant process /path/to/11 --params /path/to/11/PheasantNMR/PheasantNMR.params -o 11.ucsf
```

## 4. Command line

`pheasant phase [PROJECT]` opens the browser app on a project folder or an experiment. It starts on the job that was last open in that project (kept in `~/.config/pheasant/session.json`), and without a folder it returns to the last project.


| Command | Purpose |
|---|---|
| `pheasant info EXP` | Show shape, sweep widths, observe frequencies and carriers of an experiment |
| `pheasant process EXP [-o OUT.ucsf] [--params FILE] [--p0 --p1 --p0-2 --p1-2] [--ext HI:LO\|none] [--poly [both\|direct\|indirect]] [--flip\|--no-flip]` | Process 2D data to UCSF; also writes `OUT.params.txt` |
| `pheasant flipcheck EXP` | Print the flip suggestion and the evidence |
| `pheasant [EXP] [--params FILE] [--port 8765] [--host 127.0.0.1] [--no-browser]` (also `pheasant serve ...`, `pheasant start ...`, and the old name `phase ...`) | The browser app: phasing, 2D / 3D view, analysis. With no command word it is the default command |
| `pheasant view FILE.ucsf [--port 8766]` | View any 2D `.ucsf` (including NMRPipe/Poky output) |

`EXP` is the Bruker experiment folder (contains `acqus`, `acqu2s`, `ser`). Phases are in degrees. When several
people use one machine, give each server its own `--port`. The server listens on `127.0.0.1` only unless you pass
`--host`; the Open dialog and file browsing are disabled for non-local hosts.

## 5. Browser app

**Phase tab.** Two tabs (direct / indirect). Controls: p0 at the pivot, p1, row (or point) selector, *Auto p0*
(minimises negative signal; for 15N it uses the strongest column, because a sum of columns has a rolling baseline that biases it), *Zero phases*, POLY checkboxes, flip checkbox and
*Check orientation*. The panel *NMRPipe values* shows the numbers you would put in an NMRPipe `PS` function
(p0 = phase at the first point, p1 = total change across the spectrum). The pivot is only a display handle.

**2D view.** The plot takes the whole canvas; a click shows the row and column slices over the top and right edge of the plot. **Colours:** a colour box next to *positive* and *negative* sets the colour of the contours (3D plane view and figures included; remembered in this browser; *theme colours* resets). Contours with a lowest-contour slider (in multiples of the noise) and a level-spacing slider, separate
**positive / negative** checkboxes, wheel zoom, drag pan, double-click reset, click for row and column slices with
ppm and intensity readout. The 15N axis shows the smallest ppm at the top; *15N axis: high ppm at top* inverts it
(display only). The save box, flip box and *Check orientation* are shown only for spectra you processed in this
session; a `.ucsf` opened from disk is view-only.

**3D analysis.** *Cube* (isosurface and slices of a processed 3D) and *Strips* (the same peak in several experiments side by side): sections 2n-0, 2n-1 and 2n-2.

**Open….** Browses folders on the machine running the server. A folder containing `acqus` opens for processing;
a `.ucsf` opens in the 2D view.

**Theme.** Cycles auto / light / dark.

## 6. Parameter file (`*.params.txt`)

Plain `key = value` text; `#` starts a comment. `pheasant process --params` reads it; older `.json` files also work.

```
p0 = -43.5          # direct dimension phase, degrees (NMRPipe convention)
p1 = 0.0
ext = none          # direct-dimension region in ppm to keep (hi:lo), or none (default)
p0_2 = -0.5         # indirect dimension phase
p1_2 = 0.0
flip = no           # mirror the indirect dimension
sp.off = 0.5        # window sin(pi*off + pi*(end-off)*t)^pow, first point x c
sp.end = 1.0
sp.pow = 1.0
sp.c = 0.5          # (parameter files written earlier keep their value)
poly.direct = yes
poly.indirect = yes
poly.order = 4
```

```
calibration.offset_f1 = -1.875   # axis offsets you confirmed (section 2m); also decision_f1 = pending | applied | dismissed, unit_f1 = ppm | Hz
ist.itr = 500                     # NUS 2D only (section 2n): IST iterations and threshold decay
ist.gamma = 0.99
```

The header comments record the source folder, the date and the recipe.

## 7. Methods and conventions

* **Group delay.** The digital-filter delay (`GRPDLY`, complex points) is removed by an exact Fourier-shift of each FID
  and the wrapped tail is dropped. Because the removal is exact, the direct-dimension p1 is close to 0. Phase values
  from NMRPipe scripts that used `bruk2pipe` group-delay handling will not transfer.
* **Echo-antiecho (`FnMODE` 6).** Row pairs (A, B) become cos = A + B and sin = i(A − B). This differs from
  NMRPipe's `bruk_ranceY` macro and was determined on this data: A + B is the row that is absorptive at t1 = 0, and
  the resulting peak positions agree with TopSpin's own spectrum.
* **Fourier transform.** `fftshift(fft)`, reversed so the highest ppm is point 0, then rolled one point to reproduce
  NMRPipe's half-point convention. ppm axis: `hi_ppm = carrier + sw_ppm/2`, falling with the point index.
* **Pipeline order (as in a typical `nmrproc.com`).** SP → ZF (auto: double, round up to a power of 2) → FT →
  PS (direct, real part kept) → EXT → TP → [LP] → SP → ZF → FT → PS (indirect, real part kept) → [POLY direct, then POLY indirect] on the finished spectrum (before the direct POLY was done before the indirect transform: a different baseline for every t1 increment, which raised the noise).
* **IPAP.** `ser` of an IPAP experiment (e.g. `hsqcf3gpiaphsiwg`) holds, for every quadrature row, two interleaved spin-state FIDs (X, Y), i.e. groups
  of four rows [X_cos, Y_cos, X_sin, Y_sin] (NMRPipe: `COADD -cList 1 1` / `1 -1` on the Y axis). X-Y and X+Y are the IP and AP data; the strong
  one at t1 = 0 is IP. Each is a States-TPPI HSQC (every second complex point negated). Phases: IP as usual, AP = IP + (-90 deg in F2, +90 deg in F1);
  IP +- k*AP then each contain one component of the doublet. Checked on a real series; k and the offsets are adjustable because they
  depend on the pulse program and delays. Not a replacement for validating RDCs: the splitting still needs peak fitting.
* **Referencing.** nu0(1H) = nu(water) / (1 + delta_water x 1e-6) with delta_water = 7.83 - T/96.9 by default (an empirical fit, about 4.76 ppm at 298 K,
  not from a primary source: enter the water shift if known); nu0(15N) = 0.101329118 x nu0(1H), nu0(13C) = 0.251449530 x nu0(1H) (IUPAC, BMRB). Each axis
  carrier ppm = (SFO - nu0) / SFO. Accuracy is limited by the water position (about 0.01-0.02 ppm).
* **SOL.** Per FID: x - smooth(x) with a boxcar / sine / sine^2 smoother of half-width *fl* points (default 16, sine).
* **ZF.** Size = next power of 2 >= factor x acquired points (factor 2 by default, set per dimension; `--zf-direct`, `--zf-indirect`).
* **LP.** Indirect dimension only, after TP, on the complex t1 FID of every direct point: autoregressive model of order
  *M* (default 8) fitted by forward-backward least squares, roots outside the unit circle reflected inside (no growth),
  then the FID is extended by *pred* points (0 = doubled) before SP/ZF/FT. Own implementation, not NMRPipe's `LP`;
  checked on synthetic FIDs (`tests/test_features.py`: clean continuation to 1e-6, noisy data stable). The output then has
  2x the indirect points (exp 11: 256 → 512 rows). CLI: `--lp`, `--lp-order N`, `--lp-pred N`, `--no-lp-fb`.
* **POLY.** Per row: fit an order-4 polynomial, call points within 3 robust sigmas of the fit baseline (signal
  skirts widened by 3 points), refit, repeat until the baseline set stops changing. Independent implementation;
  corrections correlate 0.84 with NMRPipe `POLY -auto` and differ by 0.2 % of the tallest peak. Not bit-exact.
* **Flip check.** Mirroring the indirect dimension (negating the sine rows) gives an equally valid-looking spectrum
  mirrored about the carrier. The hint scores the strongest peaks of both versions against a protein 15N prior
  (backbone amides about 120 ppm, Asn/Gln NH2 about 112.5, Trp indole about 129.5). It uses only the raw data, never
  reads TopSpin flags or processed spectra, and never flips on its own.
* **UCSF output.** Axis order: the last processed dimension first (15N, then 1H), tiled big-endian float32, with
  header values matching `pipe2ucsf`.

## 8. Validation (what was and was not checked)

**Benchmark.** The reference for every comparison is **TopSpin** and **NMRPipe**: the same Bruker data processed by their functions (NMRPipe on this machine, TopSpin for DOSY and the layouts of the experiments) and compared point by point or peak by peak. Pheasant NMR has not been compared with, or developed against, nmrglue or other processing programs. `nmrglue` appears only in `tests/test_vs_nmrpipe.py` and `tests/make_reference.py` as a **file reader** for the NMRPipe reference files; it is an optional test dependency (`pip install ".[test]"`) and is never needed to use the program.

**Use in practice** (reported by the author; it is practical use on real data of the laboratory, not a numerical comparison with a reference unless said so elsewhere in this section): more than 10 NUS 3D experiments reconstructed and processed, **not only HN-detected ones: an HCCH-TOCSY works well**; more than 5 IPAP experiments; 3 CSP titrations and 1 Kd; more than 10 relaxation (R1 / R2) series. The numerical comparisons below are the ones that are documented.

Checked against NMRPipe 11/12 on this machine, using the same time-domain data run through NMRPipe's own functions
(`tests/test_vs_nmrpipe.py`, references under `data/reference/` of the full source tree):

* SP/ZF/FT/PS/EXT/TP pipeline: maximum difference 1e-7 of the tallest peak.
* UCSF file: data and header values equal to `pipe2ucsf` output; read-back round trip exact.
* POLY: correlation and difference thresholds as above.
* Flip detector: on 11 data sets (one protein) it says "keep" for the data as processed and "flip" for the
  deliberately mirrored copies; "keep" agrees with TopSpin's own processed spectrum on 12 of 12 strongest peaks
  (`tests/check_flip_detector.py`).

3D (HNCO of ubiquitin, uniform, States-TPPI in 15N and 13C): the cube agrees with NMRPipe's `test.ft3` (same recipe, same data) with correlation 0.9966 (LP on, POLY off), the 40 strongest peaks within 4 % in height on average and at the same points (38 of 40; the other two one point away), peak S/N 9936 against 10046.
Not compared with a reference for 3D: other experiments than the HNCO against NMRPipe (HNCA, HNCACB ...; the HCCH-TOCSY and other NUS 3D experiments are used and work well, see above), the REV decision on other data. what was and was not checked for the calibration, the Info tab and NUS 2D is in sections 2l, 2m and 2n; no unit tests were written for these yet.

Not checked: other proteins or carrier positions (the flip hint can be "inconclusive" when the carrier is near
120 ppm), 13C or other indirect nuclei, other consoles or pulse programs, States/TPPI data, 1D data, Windows, and
**macOS**: Pheasant NMR has been used on a Mac (it was developed there); the full test set and the NMRPipe comparison were run on Linux. **Windows is untested.**

**3D analysis (Cube, Strips).** Unit tests: the reduced preview keeps the largest peaks and the region (`test_cube_preview_keeps_the_peaks_and_the_region`), a strip is cut at the nearest plane and reports the asked and the real ppm (`test_strips_cut_at_the_nearest_plane_and_report_both_ppm`), the default roles of the axes, the experiment names (`test_bruker_program_names_...`). The drawing was looked at in the browser on **copies** of ubiquitin cubes (HNCO, HN(CA)CO, CBCA(CO)NH, HBHA(CO)NH, HNCANNH, HCCH-TOCSY C-C-H and H-C-H; not every experiment was examined peak by peak: the isosurface, the slices, the strips, PNG and PDF of both pages, the contours at several levels, the wrapping at narrow windows). Not checked: a comparison of the contours with another program (they are linear interpolations of the data, drawn at the levels the page states); a very large cube on a small computer; Windows; a long use on the author's own projects (the page was written in 2026-11 and has only been tried by him on a few projects so far).

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named pheasant_nmr` | Install the wheel (section 2) or set `PYTHONPATH` |
| `Address already in use` | Another server holds the port; stop it or use `--port` |
| Page looks old after an update | Stop the old server (it serves the page it started with) and start again |
| Spectrum looks mirrored in 15N | Use *Check orientation*, then *Flip & re-process* |
| Strange phases / large p1 needed | Check that the right row is used; p1 should be near 0 with exact group-delay removal |
| Open dialog says browsing is disabled | The server was started with a non-local `--host` |
| Strips: *no processed 3D cube was found* | Process the 3D and let it save its cube (*Auto-save* on, or *Save cube*); a cube that is only on the screen is not listed |
| Strips: *slice axis is 15N, the position is 13C* (or the other way round) | The position and the experiment do not share a nucleus for the slice: use a peak list of the right kind (1H / 13C HSQC for a CH experiment) or change the roles of the experiment |
| Strips: the first strips take a few seconds | The cube is read from the disk (100-350 MB); the next strips of the same experiment are fast |
| The strips of one experiment sit beside the peak | A systematic offset to the HSQC: use *shift* (shift+click on a strip reads the 1H shift); check *Calibration of the axes* |
| Peaks of a 13C HSQC are not shown in the 2D view | Fixed (1H / 15N and 1H / 13C lists are both shown) |

## 10. Python API

```python
import pheasant_nmr as w
from pheasant_nmr import funcs as f
from pheasant_nmr.pipeline import process

spec = w.read("/path/to/11")                  # Bruker folder -> time-domain Spectrum
spec = w.read("spectrum.ucsf")                # .ucsf -> processed Spectrum
final = process("/path/to/11", {"p0": -43.5, "p0_2": -0.5, "poly": {"direct": True, "indirect": True}})
w.write_ucsf("out.ucsf", final)               # real 2D Spectrum -> UCSF
```

`Spectrum` has `.data` (numpy array) and `.axes` (`Axis` with label, sweep width, observe frequency, carrier,
`hi_ppm`, `dppm`). Functions in `pheasant_nmr.funcs` take and return a `Spectrum` and act on the last (direct) axis.

3D analysis modules: `pheasant_nmr.cube3d` (`reduced_volume(cube, regions, max_voxels)`: the reduced copy of a cube for the isosurface, the largest magnitude of each block kept) and `pheasant_nmr.strips` (`strip(cube, fix, at, x, xr, y, yr)`: the plane `cube[fix = at]` cut to the windows `xr` and `yr`, with the asked and the real ppm; `default_roles(axes)`; `header(path)` reads the axes of a `.ucsf` without the data). Both take a `Spectrum` made by `pheasant_nmr.ucsf.read_ucsf`.
