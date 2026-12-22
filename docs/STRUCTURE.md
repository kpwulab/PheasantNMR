# CNNShift: Structure → Chemical shift (backend, 0.1)

CNNShift = a 5-model CNN ensemble (depthwise-conv residual layers, receptive field ±7 residues) that predicts secondary structure and φ/ψ from sequence + backbone shifts, with referencing, assignment and structure checks on top. Package: `pheasant_nmr.structure.cnnshift`.

Pure numpy (scipy optional). No torch, no gemmi. Experimental: label the sub-tab so.

## Files and placement (repo-relative)
- `pheasant_nmr/structure/__init__.py`, `pheasant_nmr/structure/cnnshift/*.py`  → new package
- `tests/test_structure_cnnshift.py`
- `data/models/cs_bundle3.npz` (CNNShift V2h, the model in use; 51 MB; also found via `$PHEASANT_CS_BUNDLE`, `$PHEASANT_MODELS`, `~/.pheasant/models/`)
- `data/structure-tests/` (unreleased user data, NOT in git)
- `pyproject.toml`: add `"pheasant_nmr.structure"` and `"pheasant_nmr.structure.cnnshift"` to `packages` (not done here)

## API (pheasant_nmr.structure.cnnshift.api)
- `status(bundle_path=None)` → dict (bundle found, version, sha256, has_pLDDT, has_assign) for the UI to enable/disable the tab.
- `run(shifts, fmt=None, sequence=None, structure=None, chain=None, use_plddt=False, correct_offsets="", offset="auto", entry=None, bundle_path=None, force=False, progress=None, first_residue=1, shifts_name="")`
  - `shifts`: path / text / `ShiftTable`, or a **list** of those (HSQC + HNCA + HNCACB + CBCACONH + HNCO are merged, median per atom).
  - `fmt`: `sparky` (Sparky/Poky `.list`, also header-less `Q2 8.74 124.0` and bare residue numbers), `xeasy` (`.prot`, needs `sequence`), `star` (BMRB NMR-STAR), `nef`, `csv`; auto-detected if None.
  - returns a JSON-serialisable dict, format `pheasant-cnnshift` v1.0.
  - raises `ValueError` (readable message) for empty lists or lists without residue names and no sequence; `BundleNotFound`.
- Suggested endpoints: `GET /api/structure/cnnshift/status`, `POST /api/structure/cnnshift/run` (run in a worker; 1–3 s for 150 residues).
- Suggested storage: `<project>/PheasantNMR/structure/cnnshift.json`.

## UI spec
Top-level tab **CNNShift** (since 0.6; in 0.5.x it was the sub-tab *Chemical shift* of the *Structure* view); it has its own panel *From this project* for the shifts of the project.
Inputs: one or several shift/peak lists (user picks them and the format explicitly), sequence (required for XEASY and for lists without residue names), optional structure (PDB/mmCIF, any source) + chain, options (use pLDDT from B-factor, correct 13C offset).
Outputs: summary and warnings; tracks vs residue: SS probabilities, assignment score with the three threshold lines, structure verdict (and pLDDT), referencing table; export CSV/JSON/PNG/SVG. `report.to_text/to_tsv/write_files` give text/TSV/JSON.
Rules: never copy assignments between experiments automatically; the user chooses the list.

## Limits (state in the UI)
- Calibrated on crystal chains and Boltz-2 vs NMR; AF3 tested on two cases only; real-data cases are one lab.
- Assignment check cannot find same-type swaps, referencing offsets or subtle errors.
- Only 13C referencing is estimated reliably; 1H/15N are shown but not corrected. H/N-only lists are untested and flagged.
- Structure check: possible conflict / conflict / strong conflict ≈ 50 / 70 / 90 % precision (held-out), a place to look, not proof.

## Tests
```
python tests/test_structure_cnnshift.py
python -m pheasant_nmr.structure.cnnshift --selftest
```
