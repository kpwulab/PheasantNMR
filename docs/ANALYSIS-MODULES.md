# Analyses as modules

Every analysis of the **2D analysis** page (peak ratios, relaxation, CSP / Kd, IPAP J) is a small module that *declares* what it needs and what it produces for every peak. The page, the
analysis table and the exports use the declaration; a module does not write anywhere by itself. The modules are the files of `pheasant_nmr/analyses/` and are registered in
`pheasant_nmr/analyses/__init__.py`.

## The modules in this version

| id | Name on the page | Needs | Gives, for every peak |
|---|---|---|---|
| `noe` | Peak ratios | two spectra (reference, experimental); the peak at the same position in both | the ratio and its error; named *hetNOE* when the pair is recognised as a heteronuclear NOE, else *ratio* |
| `relax` | Relaxation | three or more spectra with a delay each; the peak traced through them | the rate R (1/s) and the time T (ms), with their errors; named R1, R2 or R1rho from the experiment type and the pulse program, else R |
| `titration` | CSP / Kd | three or more spectra with a ligand concentration each; the peak traced through them | the largest CSP (ppm), the Kd of the peak alone (uM) and the Kd of the global fit (uM), with errors |
| `ipap` | IPAP J | two spectra (up, down) and two peak lists made by the user | the splitting J (Hz) |

## What a declaration holds

```
id, title, group   the key (it is also the key in analysis.json), the name on the page, and the page group: 1d | 2d | 3d
needs              what the analysis needs: the spectra (number, roles), the peaks (traced, a pair, two lists)
outputs            [ {key, err, label, unit} ]: one value, and its error, for every peak
suggest(request)   -> (name, note): the name proposed for the column of the analysis table (you may change it) and a short note
```

`declarations()` gives the page what it needs to know (the functions stay on the server); `suggest(id, request)` asks a module for the name of a result.

## Results of the experiments

What an analysis finds is not written into the peak lists. It goes to the results of the experiment it was measured in (`<job>/PheasantNMR/results.json`, format `pheasant-results`): one
column for each result you add (a name of your own: R1, R2, hetNOE, J, ...) with where it came from (analysis, spectra, model, unit, date), and for every peak with a value the value, its
error and a snapshot of the peak (assignment and position) at the time. The **Results** tab shows the results of all experiments side by side. Values of different experiments share a row
only when the assignment and the position are identical (1H within 0.005 ppm, 15N within 0.05 ppm); nothing is attached by closeness, and no peak list or assignment is changed.

## Rules

* A module does not touch another module and does not wrap functions of the engine; it uses the contract above.
* The settings of an analysis are saved under `analyses.<id>` in `analysis.json`; an older file is read as it is.
* The peaks come from `peaks.json`; nothing is copied from another experiment by itself.

## Other analysis pages

The 1D stack, DOSY, auto-HDX, auto-dδ/dT (temperature coefficients), autoCSP-Kd, autoRelax and the model-free page are pages of their own (see `docs/MANUAL_DETAILED.md`); they do not use this registry.
