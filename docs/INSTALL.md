# Installing Pheasant NMR

| Computer | How | Status |
|---|---|---|
| **Linux** (x86-64) | `python3 bin/install.py` | supported; tested on Ubuntu 24.04 with and without an NVIDIA GPU |
| **macOS** (Apple Silicon, M1 or newer) | `python3 bin/install.py` (or `./install_mac.sh`) | works on the CPU; tried on macOS 13 (M2 Max); GPU use not tested (see the GPU note) |
| **Windows** 10 / 11 | `run.bat` (it calls `bin/install.py`) or `py -3 bin\install.py` | tried on Windows 11 with Python 3.12, CPU only (GPU not tested, see the GPU note); or use WSL2 and the Linux installer |

You need **Python 3.10 to 3.13** (Linux: 3.9 is enough; newer versions, for example 3.15, are not supported yet because some packages have no wheel for them), a web browser and internet access during the installation (packages come from PyPI).
POKY and Xplor-NIH are separate programs and optional.

**GPU note.** We have no Windows computer with an NVIDIA GPU, so we do not know how the GPU and OpenMM work together on Windows. On a Mac, OpenMM may be able to use the GPU of Apple Silicon, but we have not tested it. Please report to us whether it works or fails, with the output of `pheasant selftest`.

## Linux

```bash
cd /path/to/PheasantNMR
python3 bin/install.py        # add --4d for the 4D NUS reconstruction (about 7 GB)
```

* Ubuntu / Debian may need `sudo apt install python3-venv` first.
* With an NVIDIA GPU, the GPU builds of OpenMM (and torch with `--4d`) are installed to match the driver (`--cuda auto`; `--cuda cpu` for none).
* Size: 0.4 GB without a GPU, 1.2 GB with a GPU, about 7 GB with `--4d`.

## macOS

```bash
cd ~/PheasantNMR-mac-<date>      # the unpacked Mac package
python3 bin/install.py           # (or ./install_mac.sh) add --4d for the 4D NUS reconstruction (CPU)
```

* The Python that comes with macOS (`/usr/bin/python3`, 3.9) is too old: install Python 3.12 from python.org or `brew install python`,
  or run the installer with that Python: `/path/to/python3.12 bin/install.py`.
* Makes **Pheasant NMR.app** in your Applications folder (`--no-app` to skip).
* Structures run on the CPU (5a); 5b needs an NVIDIA GPU; 5c works when Xplor-NIH is installed.

## Windows

1. Install Python 3.10 to 3.13 from python.org (3.12 and 3.13 were tried) and tick **Add python.exe to PATH**.
2. Unpack the Windows package and double-click **run.bat**. The first time it installs (a few minutes), then Pheasant NMR starts and the page opens.
3. Next time, double-click **run.bat** again. After a new version: `run.bat --install` (it checks the packages again).

* Combined projects use folder links: turn on **Developer Mode** (Settings > System > For developers), or use WSL2.
* Tried on Windows 11 (Python 3.12, no GPU). With an NVIDIA GPU it has not been tried: please report what happens.

## What the installer does

* Makes one Python environment for Pheasant NMR (`~/.venvs/pheasant`; Windows `%USERPROFILE%\.venvs\pheasant`). Nothing goes into the system Python or conda.
* **Checks first**: lists Python, pip (or conda), the NVIDIA driver and every package with the version found and the version needed (`python3 bin/install.py --check` only reports), and **asks before it installs or upgrades** the missing and the old ones (`--yes` to skip the question).
* `--here` uses the Python environment you are in (an active venv or conda environment; in conda, OpenMM, pdbfixer and gemmi come from conda-forge) instead of making `~/.venvs/pheasant`.
* Installs Pheasant NMR, numpy, scipy, gemmi and OpenMM, and the models (CNNShift, S2CS, NOEmatch).
* Puts the `pheasant` command into `~/.local/bin` and adds that folder to your PATH in the startup file of your shell (zsh, bash, tcsh or csh),
  once, between two marked lines. `--no-path` leaves your startup files alone; `--no-link` makes no command.
* Ends with `pheasant selftest`.

It can be run again at any time: to update, to repair, or to add `--4d`.

## Check: `pheasant selftest`

Lists Python, the packages, the models, the GPU, OpenMM, Xplor-NIH and POKY, then what this computer can run:

```
this installation can run:
  [x] processing, peaks, SpinWeave, autoNOE, autoPilot
  [x] CNNShift / S2CS
  [ ] structures 5a / 5b on a GPU
  [x] structures 5a on the CPU (quick, slow)
  [x] 5c Xplor-NIH
  [ ] 4D NUS on a GPU
```

`warn` is an optional part that is missing; `FAIL` means Pheasant NMR cannot start. Please send this output with a bug report.

## Update and remove

* **Update**: unpack the new version and run the installer again (Windows: `run.bat --install`). Restart `pheasant` and reload the page.
* **Remove**: delete the environment folder (`~/.venvs/pheasant`), `~/.local/bin/pheasant`, the lines between the "Pheasant NMR" markers in your shell's
  startup file and, on a Mac, *Pheasant NMR.app*. Your settings (`~/.config/pheasant/`) and the `PheasantNMR` folders in your data stay.

## Problems

| Message | What to do |
|---|---|
| `pheasant: command not found` | open a new terminal window; or start `~/.venvs/pheasant/bin/python -m pheasant_nmr.cli` |
| `... cannot create environments (venv / ensurepip missing)` | Linux: `sudo apt install python3-venv`; Mac: use Python from python.org or Homebrew |
| `... needs Python 3.10 or newer` (Mac) | install Python 3.12 from python.org, or `--python /path/to/python3.12` |
| `--cuda X needs a newer NVIDIA driver` | choose a lower `--cuda`, or update the driver |
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` (OpenMM on the GPU stops in a structure run), or selftest: `CUDA listed but not usable` | the NVIDIA driver is older than OpenMM's CUDA compiler: run `pheasant repair-gpu` (it matches NVRTC to the driver and tells whether CUDA, OpenCL or the CPU is used; `--check` only reports). The installer does this at its end |
| selftest: `OpenMM ... no CUDA` | no NVIDIA GPU: structures on the CPU (quick size); 5b needs a GPU |
| selftest: `Xplor-NIH not found` | only 5c needs it: install Xplor-NIH and choose it on the Projects page (Programs) |
| selftest: `CNNShift model not found` | run the installer again from the package folder (it copies the models) |
| Windows: `Windows did not allow a symbolic link` | turn on Developer Mode, or use WSL2 |
