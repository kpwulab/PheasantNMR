![Pheasant NMR](pheasant_nmr/assets/banner.png)

# Pheasant NMR

NMR processing and analysis in Python, used in a web browser. Pheasant NMR reads Bruker data directly, processes 1D, 2D, 3D and NUS spectra
(NMRPipe-style), writes `.ucsf` files for Sparky / POKY, and takes a protein from spectra to assignment, NOEs and structure. Raw data are never changed.

## From acquisition to structure

![Pheasant processes Bruker data, assigns backbone and side-chain resonances with SpinWeave and calculates a structural ensemble. autoPilot checks each stage.](docs/figures/workflow.svg)

## What it does

* **Process**: 1D, 2D, uniform and NUS 3D, 4D NUS, series (T1 / T2 / hetNOE, IPAP), DOSY; automatic phasing (autoProcess).
* **Peaks**: 2D and 3D peak picking and line-shape fitting, strips, a peak table per spectrum; lists in and out (Sparky / POKY, NEF, BMRB, CSV).
* **Assignment**: SpinWeave (automatic backbone and side-chain assignment, with experimental, optional NOEmatch amide priors), CNNShift (secondary structure from shifts), S2CS (shifts from a structure).
* **NOE and structure**: autoNOE and structure calculation (OpenMM; Xplor-NIH optional), structural quality, RDC.
* **Automation**: autoPilot (from spectra to structure in one run), autoNOE and structure, autoRelax, autoCSP-Kd, auto-HDX (hydrogen–deuterium exchange), auto-dδ/dT (amide temperature coefficients).
* **Analysis**: overlay, CSP and Kd, relaxation (model-free), peak ratios.
* **Export**: POKY project, peak lists, Table 1 and deposition files, PDF reports. Everything is saved in the project's `export/` folder.


## Quantitative NMR

![Pheasant tracks peaks across spectral series to measure relaxation, binding, exchange, temperature dependence, diffusion and enzyme activity.](docs/figures/spectral-series.svg)

## NOESY assignment

NOEmatch compares experimental NOESY contact patterns with proton neighborhoods in a structural model to propose resonance assignments and help identify the proton pairs behind individual cross-peaks.

**Status: experimental.** NOEmatch is an optional tool, off by default in SpinWeave and autoPilot. It has been tested on seven datasets (bioRxiv preprint coming soon). Its labels are soft hints that the spectra can overrule, not assignments to be trusted by themselves. Its training set (crystal structures from the PDB) contains ubiquitin and other proteins that we also use as test cases, so results on those proteins check the workflow and are not an independent measure of accuracy.

![NOEmatch compares the observed NOESY network with proton contacts in a structural model.](docs/figures/noematch.svg)

## Install

| Computer | How | Status |
|---|---|---|
| **Linux** | `python3 bin/install.py` (or `bin/install.sh`; add `--4d` for 4D NUS) | supported (Ubuntu 24.04; NVIDIA GPU optional) |
| **macOS** (Apple Silicon) | `python3 bin/install.py` (also makes *Pheasant NMR.app*) | works; structures on the CPU, Xplor-NIH optional; Apple-GPU use with OpenMM not tested (see note) |
| **Windows** | double-click `run.bat` in the Windows package (needs Python 3.10 to 3.13 from python.org) | tried on Windows 11 with Python 3.12 (CPU only; see note); WSL2 with `bin/install.sh` also works |

**GPU note.** We have no Windows computer with an NVIDIA GPU, so we do not know how the GPU and OpenMM work together on Windows. On a Mac, OpenMM may be able to use the GPU of Apple Silicon, but we have not tested it. Please report to us whether it works or fails (send the output of `pheasant selftest`).

```bash
cd /path/to/PheasantNMR
python3 bin/install.py    # Linux, macOS, Windows (it checks the packages and asks before it installs)
pheasant selftest       # what this computer can run
```

The installer makes its own Python environment (`~/.venvs/pheasant`), puts the `pheasant` command on your PATH (in the startup file of your shell:
zsh, bash or tcsh), and can be run again to update. POKY and Xplor-NIH are separate programs; Pheasant NMR finds them or you choose them on the
Projects page. More: [docs/INSTALL.md](docs/INSTALL.md).

## Start

```bash
pheasant                     # opens the page in your browser (the last project), or the Projects page the first time
pheasant /path/to/project    # a folder of Bruker experiments (11, 15, 21 ...)
```

Keep the terminal open while you work; Ctrl+C stops Pheasant NMR. If no page opens, go to http://127.0.0.1:8765/. On a Mac you can also
double-click *Pheasant NMR* in Applications.

## Where the files go

* Results of each experiment: `<experiment>/PheasantNMR/` (processed `.ucsf`, parameters, peaks).
* Results of the project (assignment, structures, analyses): `<project>/PheasantNMR/`.
* Exports and reports: `<project>/export/` (*Export > Open the export folder* shows it in Finder / Explorer / the file manager).

## Documentation

* [docs/MANUAL.md](docs/MANUAL.md): how to use each page (short)
* [docs/INSTALL.md](docs/INSTALL.md): installation in detail
* [docs/MANUAL_DETAILED.md](docs/MANUAL_DETAILED.md) and the method notes in `docs/`: every detail, methods and validation
* [CHANGELOG.md](CHANGELOG.md): what changed

## Example data

A complete test data set, ICV84 (raw Bruker data of the 850 and 600 MHz experiments, processed spectra, assignments, structure, 15N relaxation and hydrogen-deuterium exchange, all made with Pheasant NMR 0.9.5), is on Zenodo: https://doi.org/10.5281/zenodo.25520995. Unzip it and open the folder as a project.

## Software used

numpy and scipy (BSD), gemmi (MPL-2.0), OpenMM with PDBFixer (MIT; OpenMM's CUDA / OpenCL platforms LGPL), cryptography (Apache-2.0 or BSD)
and, optional, torch (BSD) for 4D NUS.
These third-party packages are freely available; MODELLER (Šali lab) and Biopython are not used. POKY and Xplor-NIH are separate programs.

## License

Pheasant NMR is free for academic and non-profit research use; redistribution and commercial use need written permission or a separate commercial license. The full terms are in [`LICENSE`](LICENSE). For commercial licensing, please contact the Department of Intellectual Property and Technology Transfer (IPTT), Academia Sinica: <https://ticket.apps.sinica.edu.tw/forms/out_demand>.

## Credit and citation

Pheasant NMR was created by **Kuen-Phon Wu**, Institute of Biological Chemistry, Academia Sinica, Taipei, Taiwan.
Credit: bioRxiv preprint coming soon. Until it appears, please cite the repository (https://github.com/kpwulab/PheasantNMR) and the version you used (`pheasant --version`).

Coding was assisted by Claude (Anthropic); the design, the data, the testing and the decisions are the author's.

**Bugs, questions, requests:** please open an issue at https://github.com/kpwulab/PheasantNMR/issues (say the Pheasant NMR version, the experiment type shown under the job number, and what you did; for a data problem, the `acqus`, `acqu2s`, `acqu3s` files are usually enough, not the `ser`).

Peak picking and the line shape fit are **inspired by iPick and PINT** (Pheasant NMR's code is its own): iPick, the peak picker of the Lee group for POKY and NMRFAM-SPARKY (Rahimi, Lee, Markley, Lee, J Magn Reson 328, 106995 (2021); BSD 2-Clause, github.com/pokynmr/ipick), and PINT, line shape fitting and integration of peaks (Ahlner et al., J Biomol NMR 56, 191 (2013); Niklasson et al., J Biomol NMR 69, 93 (2017); pint-nmr.github.io/PINT).

Methods that Pheasant NMR follows or compares with: NMRPipe processing recipes (Delaglio et al., J Biomol NMR 6, 277 (1995)); iterative soft thresholding for NUS
(Hyberts et al., J Biomol NMR 52, 315 (2012); the hmsIST program was used as a reference for the NUS checks); `.ucsf` files for Sparky / Poky.

