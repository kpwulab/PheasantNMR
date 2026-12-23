# Changelog

## Unreleased

* **Registration form: one confirmation box.** The form asks one thing: the use is non-commercial academic research or teaching, you agree to the license terms in the `LICENSE` file, and the registration data are used only to issue and renew the license code. The links to separate terms and privacy pages (which do not exist) and the "Terms version" line are gone. The license service itself is unchanged.
* **Bar plot of all peaks: residue number (amide only).** A new x axis for the relaxation and titration bar plot that shows only backbone amides; side-chain NH peaks (ND2, NE1, NE2 ...) are left out and counted in a note. A list with such labels opens with it.
* **Peak marks in the figures of a 2D spectrum.** The *Save the figure* dialog has a *peak marks* row: peak labels (as on screen, shown or hidden), label font size, size and line width of the X that marks a peak, and their colours; the preview follows, and the print jobs keep the setting.
* **auto-HDX finds the end of the series.** Give the first job; the last one is detected from the acquisition times (a long gap after the last spectrum ends the series, jobs of the same experiment acquired later are named and left out) and shown for you to confirm or change.
* **File boxes use Pheasant's own chooser** for sequence, peak list, structure and NEF / shift files: it begins in the project folder and shows only files of the right kind (the browser's own window cannot be told where to begin).
* **Folder and file choosers begin in the project folder.** Pheasant's own folder and file chooser starts in the folder of the open project and has a *This project* entry at the top of its list.
* **Combined projects: the pulse program is read.** A job of a combined project holds links into its data folder; the pulse program (delays of a vclist relaxation series, SR notes) was not read through them, so a T2 series got loop counters instead of times. Fixed; a link that leaves the experiment's own folder is still not followed.
* **SpinWeave: the CB of a CBCA(CO)NH whose CA and CB have the same sign.** The positive/negative split that separates CA from CB assumed opposite signs for every CBCA(CO)NH; in Bruker spectra where CA and CB are both positive every peak went to the CA group, so this experiment never confirmed a CB and the CB confidence stayed low (one test protein: 32 of 76 CB above 0.9; 66 now). A list whose CA and CB peaks lean to the same sign is no longer split by sign; lists with opposite signs behave as before.
* **OpenMM on the GPU matched to the NVIDIA driver.** `pip install openmm[cuda12]` brings the newest NVRTC (12.9), and an older driver (for example 550, CUDA 12.4) cannot load its kernels: a structure run stopped with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. The installer now holds NVRTC at the CUDA version of the driver and ends with `pheasant repair-gpu`, which compiles a test kernel and says whether CUDA, OpenCL or the CPU is used; run it yourself on an existing installation. The GPU test of the selftest and the structure page compiles a kernel too, so the problem shows there and not in the middle of a run.
* **autoProcess**: an HBHA(CO)NH whose pulse program text is missing no longer stops with an error.
* **autoPilot**: in the spectra table, press the left button on a tick box and move over the other rows to tick or untick them with it.
* **Menu**: a new *Automation* group holds autoPilot, autoNOE and structure (also under *NOE and structure*), autoRelax, autoCSP-Kd, auto-HDX (the former HD-exchange NMR) and auto-dδ/dT (the former dδ/dT coefficient). They moved there from *Analysis*.
* **autoPilot**: *select all* / *unselect all* above the spectra table.
* **S2CS v2.2**: the same model file as v2.1; the manual names the version and says how to read sigma.
* **1D stack: Stop button.** While *Process and show* is running (four spectra at a time) and while *Save* is writing the processed spectra into the jobs, a **Stop** button ends the run after the spectrum or experiment that is being processed; what is done stays on the plot or on disk.
* **NOEmatch amide priors for SpinWeave** (optional, off by default): the box *Use NOEmatch-derived amide priors* in the SpinWeave tab and in autoPilot. NOEmatch places the 15N-HSQC roots on amide
  protons of a structure from the 15N- and 13C-NOESY strips; the placements enter the backbone assignment as soft labels (the energy of that residue at that root is lowered by 5; the spectra can
  overrule a label; the label of the first residue is never used; your own assignments keep priority; the peak tables are not changed). The inputs are checked first, a failing NOEmatch stops the run with a
  message, and the result lists for every label whether it was kept, overruled or not placed, with NOEmatch's probability next to SpinWeave's. Switched off, the result is as before. The hydrogens of the
  template are added with a fixed random seed in this path, so one input gives one set of labels. Experimental: tested on seven datasets (bioRxiv preprint coming soon). See `docs/SPINWEAVE.md`.

## 0.9.5 (first public release)

Pheasant NMR reads Bruker data directly and takes a protein from spectra to assignment, NOEs and structure in a web browser.

* **Processing**: 1D, 2D, 3D, NUS (IST) and 4D NUS reconstruction on CPU or an NVIDIA GPU, series (T1 / T2 / hetNOE, IPAP), DOSY, automatic phasing (autoProcess).
* **Peaks**: 2D and 3D peak picking (CLIP) and line-shape fitting, strips, peak tables, lists in and out (Sparky / POKY, NEF, BMRB, CSV).
* **Assignment**: SpinWeave (automatic backbone and side-chain assignment), CNNShift, S2CS.
* **NOE and structure**: autoNOE, structure calculation with OpenMM (methods 5a / 5b) and optional Xplor-NIH (5c), NOEmatch, structural quality (ifacekit code), RDC.
* **autoPilot**: from spectra to structure in one run.
* **Analysis**: overlay, autoCSP-Kd, relaxation (autoRelax, model-free), peak ratios, HD exchange, temperature coefficients.
* **Export**: POKY project, peak lists, Table 1 and deposition files (NEF, NMR-STAR, mmCIF), PDF reports.

Earlier development versions were not released.
