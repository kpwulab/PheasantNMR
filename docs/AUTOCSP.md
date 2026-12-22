# autoCSP-Kd (Automation > autoCSP-Kd)

Code: `pheasant_nmr/cspauto.py`; page: the autoCSP-Kd page of the Automation menu; API `/api/csp/*`; tests `tests/test_cspauto.py`.

1. **Series.** The 2D 15N-HSQC jobs of the project; the titles give the protein concentration (`80 uM`) and the ratio and ligand (`1:0.5 (protein:Ub)`;
   `1:0 (protein only)` is the spectrum without ligand and belongs to every series). The page lists them; every concentration can be corrected.
2. **Processing.** autoProcess phases of the spectrum without ligand, the same parameters for every job (Batch processing). Jobs with a spectrum keep
   it unless *reprocess*.
3. **Peaks.** The peak table of an assigned HSQC (chosen on the page) on the spectrum without ligand: one common offset, each peak to its own maximum.
4. **Following.** In order of the ligand concentration, every spectrum is fitted (line shapes of all peaks and neighbours) from the positions of the
   one before; at most 0.05 ppm 1H / 0.5 ppm 15N per step; the widths of the spectrum without ligand.
5. **Not traced** (no fit; trace by hand in Data analysis > Titration, the job peak tables hold the followed peaks): not found, S/N < 3, at the step
   limit, or the height (relative to its height without ligand) below 30 % of that of the typical peak of the spectrum (ratio of summed heights of
   the peaks with S/N >= 10; every peak weakens as the complex forms).
6. **CSP and Kd.** CSP = sqrt(dH^2 + (alpha dN)^2), alpha 0.14. Kd of every followed peak with CSP max >= 0.02 ppm (fast exchange, 1:1, total
   concentrations). Global Kd: the signed 1H and 15N changes of the followed peaks whose CSP max >= mean + 1 SD (else the 5 largest), 15N weighted
   by alpha (Hobbs, Drant & Williamson 2022).
7. **Output.** `<project>/PheasantNMR/autocsp/csp-<time>/` result.json, report.txt, residues.csv.

Example: a titration of a 15N-labeled domain with ubiquitin (11 spectra, 80 uM protein, 0-640 uM ligand): 41 of 44 assigned amides followed, global Kd
168 +- 2 uM from 7 peaks; an independent check (positions by peak maxima, Kd by curve_fit) gave 159-170 uM for the peaks it could follow.
