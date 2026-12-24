![Pheasant NMR](../pheasant_nmr/assets/banner.png)

# Pheasant NMR — manual

A short guide to each page. Every option, the methods and what was checked are in [MANUAL_DETAILED.md](MANUAL_DETAILED.md) and the notes in `docs/`.
On every page, **Help / about** (top right) shows or hides the explanations next to the controls.

## 1. Start

```bash
pheasant                     # the last project, or the Projects page the first time
pheasant /path/to/project    # a folder of Bruker experiments (11, 15, 21 ...)
```

* The page opens in your browser (http://127.0.0.1:8765/). Keep the terminal open; **Ctrl+C** stops Pheasant NMR.
* On a Mac you can double-click **Pheasant NMR** in Applications instead.
* After an update, stop and start Pheasant NMR again, then reload the page.
* `pheasant selftest` lists what this computer can run (GPU, OpenMM, Xplor-NIH, models).

## 2. Projects: the basic operations

New to Pheasant NMR? The same steps with pictures: [GETTING_STARTED.html](GETTING_STARTED.html) (open it in a browser).

A **project** is a folder of its own that uses the experiments of one or more data folders. The raw Bruker data are only read, never changed.

### Make a new project

1. Click the **Taiwan mark** <img src="../pheasant_nmr/assets/mark.png" width="20" alt="Taiwan mark"> (top left) to open the **Projects** page. The first start shows this page.
2. Press **New project…**.
3. Give a **Name**, and **Choose…** the folder that keeps your projects. The sequence and a template structure are optional and can be set later.
4. Press **+ Add a data folder…** and choose the folder that holds the experiment folders (`11`, `12`, …). Tick the experiments to use.
5. Press **Create and open**. The experiments are listed on the left as `A-11`, `A-12`, … (`B-…` for a second data folder).

### Add experiments to the current project

1. Click the **project name** (top left, next to the Taiwan mark) > **+ Add experiments…**.
2. New experiments in the project's data folders are listed and ticked. For another data folder, press **+ Add a data folder…**.
3. Press **Add**.

### Switch to another project

Click the **Taiwan mark**, then **Open** beside the project. The project name > **Projects (open another, new)…** does the same.

### Also useful

* **Use a data folder as a project…** (Projects page): open a folder of experiments as it is. There is no **+ Add experiments…**: copy a new
  experiment folder into that folder and reload the page.
* **Export… / Import a project…**: one `.pheasant.tar` file, with or without the raw data.
* **Project settings** (project menu): sequence and template structure.
* **Programs** (Projects page): POKY, Xplor-NIH and a Python with OpenMM are found automatically, or you choose them.

## 3. Data: processing

* **autoProcess**: phases and processes a 2D or 3D by itself. Check the result; you can always adjust by hand.
* **By hand** (Data > Process): set the phases of the direct and indirect dimensions (**Auto p0**, sliders), then **Process & view 2D**.
  Optional: zero filling, window function, baseline (POLY), linear prediction (LP), extract region, water referencing.
* **Phase on slices…** in the 2D view: click two peaks and fine-tune the phases on their slices.
* **NUS** data (2D, 3D, 4D) are reconstructed (IST) and then processed like uniform data.
* **Series** (T1, T2, hetNOE, IPAP), **DOSY** and **1D stacks** have their own pages under Data.
* With **Auto-save** on (default), every processing saves the spectrum and its parameters in the experiment. **Copy parameters…** applies them to other experiments.

## 4. Peaks

* **2D view and picking**: **Pick peaks** finds the peaks (threshold × noise); switch on *edit peaks* to add, move or delete peaks by hand.
  The line shapes can be fitted (height, volume, errors).
* **3D picking and strips**: peaks in 3D spectra; strips show the same peak in several 3D spectra side by side.
* **Peak table**: every peak of a spectrum with its assignment; read or write Sparky / POKY, NEF, BMRB and CSV lists.
* Peaks follow the axes: when you change the referencing or the calibration, the peaks move with the spectrum.
* **A list from another spectrum** (a file, or another day / temperature) can be offset as a whole. When you load or import a list, Pheasant NMR checks
  it against the spectrum at once: a systematic shift is shown in orange with its values; press **Move list by these values** to apply it (nothing moves
  by itself).

## 5. Assignment

* **SpinWeave**: automatic backbone assignment from the peak tables of the project (HSQC + triple-resonance spectra), side chains when 13C-HSQC /
  TOCSY lists are there. Each residue gets a probability; the stretches to check are listed.
  **Write the assignment into the peak tables** puts it into the peak tables of the spectra. **Report: PDF** saves the plots and the full report.
* **CNNShift**: secondary structure and phi / psi from the assigned shifts, with checks of the assignment and the structure.
* **S2CS**: chemical shifts predicted from a structure (PDB / mmCIF), to compare with your spectra.

## 6. NOE and structure

* **autoNOE and structure**: NOESY peaks are assigned with the help of a template structure, then structures are calculated:
  * **5a**: from the template (OpenMM; GPU or CPU),
  * **5b**: from an extended chain (needs an NVIDIA GPU),
  * **5c**: with Xplor-NIH (if installed).
* **GPU**: OpenMM uses an NVIDIA GPU when there is one that works; otherwise (also on a Mac) the structures run on the CPU with the quick size, which is slower.
* **Structural quality**: Ramachandran, rotamers, clashes, restraint violations of a model or an ensemble; **Full report (PDF)**.
* **RDC** (beta): alignment tensor and RDCs of a structure.

## 7. autoPilot

From the raw spectra to a structure in one run: processing, picking, assignment, NOEs and structure. It stops and says why when a step does not
pass its check (for example, too few residues assigned with confidence). The results go to the usual pages, where you can look at and change them.

## 8. Analysis

| Page | What it gives |
|---|---|
| **Overlay** | several spectra on top of each other |
| **CSP** / **Kd** | chemical shift perturbation and binding constants from a titration |
| **Relaxation** / **autoRelax** | R1, R2 and hetNOE per residue |
| **ModelFree** (beta) | S², τe and Rex from relaxation data |
| **Peak ratios** | intensity ratios between two spectra |
| **IPAP** (beta) | couplings from IP / AP spectra |
| **auto-HDX** (Automation) | exchange rates and protection factors from a series of spectra in D₂O |
| **auto-dδ/dT** (Automation) | amide temperature coefficients (hydrogen bonds) from spectra at several temperatures |
| **1D stack** | many 1D spectra side by side |

* **Peaks for HDX and dδ/dT**: picked on the reference spectrum, or an assignment list: a file (*Choose list…*) or the peak table of an experiment of
  this project (for example the HSQC you assigned).
* HDX, dδ/dT and autoRelax have a **Report (PDF)**; every analysis saves text / CSV files.
* The plots along the sequence (autoRelax, ModelFree, HDX, dδ/dT) show the values of a residue when you move the mouse over it; *residue width*
  changes the width (*fit the window* fills it). In autoRelax the highlighted column is the peak whose decays are shown below.

## 9. Export

* **Export to POKY…**: a POKY project (`.proj`) with every processed spectrum, its peaks and assignments.
* **Peak lists**: NEF, BMRB, CSV.
* **Table 1 and deposition**: the structure statistics table and the deposition files (NEF, NMR-STAR, mmCIF).
* Everything is saved in `<project>/export/`. **Export Folder** at the top of the left panel (or *Export > Open the export folder*, or the button in
  the "Saved" message) shows it in Finder, Explorer or the file manager, with the number of files it holds.

## 10. Where the files are

| What | Where |
|---|---|
| processed spectra, parameters, peaks of one experiment | `<experiment>/PheasantNMR/` |
| assignment, structures, analyses of the project | `<project>/PheasantNMR/` |
| exports and reports | `<project>/export/` |
| your settings and list of projects | `~/.config/pheasant/` |

## 11. License and registration

Registration is voluntary: every function works without it. **License** (top right) shows the state, registers, or saves a license code you received.

## 12. Software used

| Package | Used for | Licence |
|---|---|---|
| numpy, scipy | everything | BSD |
| gemmi | reading and writing structures (quality, RDC, deposition) | MPL-2.0 |
| OpenMM (with its `Modeller` class), PDBFixer | structure calculation and refinement | OpenMM: MIT (its CUDA / OpenCL platforms LGPL); PDBFixer: MIT |
| torch | 4D NUS reconstruction (optional) | BSD-3-Clause |
| cryptography | checking a license code offline | Apache-2.0 or BSD-3-Clause |

These third-party packages are freely available. MODELLER (Šali lab) and Biopython are not used. POKY and Xplor-NIH are separate
programs with their own licences; Pheasant NMR only starts them when you have them.

## 13. Command line

| Command | What it does |
|---|---|
| `pheasant [PROJECT]` | the browser app (`--port 8766` for a second copy, `--no-browser`) |
| `pheasant process EXP -o out.ucsf --params FILE` | process an experiment without the browser |
| `pheasant info EXP` | the parameters of an experiment |
| `pheasant view FILE.ucsf` | look at a `.ucsf` file |
| `pheasant selftest` | what this computer can run |
| `pheasant license show` | the license state |

## 14. Problems

* **No page opens**: go to http://127.0.0.1:8765/ yourself. *Address in use*: Pheasant NMR already runs; use that page, or start with `--port 8766`.
* **A function is missing or grey**: run `pheasant selftest`; it says what is not installed (for example OpenMM, torch for 4D, Xplor-NIH).
* **`No compatible OpenCL platform is available`** (Mac, versions before 2026-12-14): update Pheasant NMR. Until then: start it after
  `setenv OPENMM_DEFAULT_PLATFORM CPU` (tcsh) or `export OPENMM_DEFAULT_PLATFORM=CPU` (zsh / bash), and choose **CPU** for the structure.
* **Something looks wrong**: open an issue at https://github.com/kpwulab/PheasantNMR/issues with the version (`pheasant --version`), the experiment
  type shown under the job number, and what you did.
