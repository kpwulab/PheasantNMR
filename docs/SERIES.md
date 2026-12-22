# Series of spectra: interleaved and pseudo-3D data (R1, R2, hetNOE, IPAP)

Strategy for data in which several 2D spectra are recorded in one experiment, and what is implemented. The tool never guesses the layout of a
new kind of data: it is derived from the parameters, the pulse program and the data themselves, then checked with a physical criterion
(the same way IPAP and hetNOE were done; see `DEVLOG.md`).

## Layouts met so far

| Layout | Example | How Pheasant NMR handles it |
|---|---|---|
| Separate experiments (expno 32, 33, 34 ...) with a list (`vdlist`, `vclist`, `vplist`) | `hsqct1etf3gpsi3d`, `hsqct2etf3gpsi3d` on the NEO (each expno holds one delay; the list has one entry per expno) | Every experiment is processed like any 2D; in the **Relaxation** mode *x from lists* gives spectrum *k* the entry *k* of the list of the first experiment |
| One `ser` with several planes, one after the other | pseudo-3D (rows = planes x rows per plane) | **Series** block: plane count found from the list / `acqu3s` TD, layout: see "Detecting the layout" below (`NBL`, the delay test, the program family); one spectrum per plane (`<n>-p01-PheasantNMR.ucsf` ...), delays from the list |
| One `ser` with planes interleaved row by row (plane k = rows k, k+n, ...) | the temperature-compensated relaxation experiments of the NEO 850 (`hsqct1etf3gptcwg3d`, `hsqct2etf3gptcwg3d`; 12 planes x 128 rows) | Same: `NBL` in `acqus` = number of planes decides when it is there, else the **plane intensity against the delay list** (the T1 / T2 relaxation experiments with `TD` of `acqu3s` = 12 and `NBL` 1 are interleaved), shown in the Series block with its basis, overridable |
| Two kinds of FIDs interleaved inside the quadrature scheme | IPAP (IP / AP), hetNOE (NOE / reference): groups of 4 rows [X_c, Y_c, X_s, Y_s] or [part, part] x [echo, antiecho] | Dedicated readers (`is_ipap`, `is_hetnoe`); the meaning of the two parts is decided from the data |

## Procedure for a new interleaved data set (R1 / R2 recorded together)

1. **Look before processing**: `acqus` (`PULPROG`, `TD`, `NS`), `acqu2s` (`TD`, `FnMODE`), list files, the comments and loops of `pulseprogram`
   (`lo to`, `if "l0 %2"`, `F1I`, `mc` lines say how FIDs are ordered), number of rows in `ser` compared with `TD` of F1.
2. **Find the periodicity from the data**: first-point energy and the F2 spectrum of each row (as for IPAP: groups of 4, quadrature pairs
   (0,2) and (1,3), the equal magnitude of adjacent rows). The parts must be separable by a row modulus (`rows[p::m]`) or by blocks.
3. **Process each candidate part as an ordinary 2D** with the same phases and look at the peak heights along the delay list: R1 (recovery) and R2 (decay)
   must be monotonic and the fits must have small residuals. The order of the parts in `ser` is **not** reliable (hetNOE: the saturated class is first in
   some experiments and second in others): decide it from the data, report it, and make it visible to the user.
4. **Tell the user what was assumed** (status line, `pheasant process` output, DEVLOG).
5. Add the layout to the readers with a test that builds a small synthetic `ser` with the same structure (see `test_stack_of_planes_layouts_and_lists`).

## Delays

* `vdlist` / `vplist`: times with `m` / `u` / `s` suffix, read in milliseconds (`bruker.read_list`).
* `vclist`: loop counters; the delay is the counter times the duration of one loop of the pulse program (for the CPMG T2 programs: `d31`, "length of single cpmg loop",
  `d31 = p30*16 + d21*32`, stored in `acqus`: 15.68 ms on the NEO 850). Pheasant NMR converts the counters with a two-column file whose name contains `time` in the experiment folder
  (counter, seconds, e.g. `T2-time`); without it the counters stay counts. Reading `D31` from `acqus` as a fallback is not done yet. The labels show what was found: check them.
* The lists are looked for as a file in the experiment folder **and** as TopSpin keeps them: `lists/vd/<VDLIST>`, `lists/vc/<VCLIST>`, ... (`bruker.list_path`).
  For the T1 program `D31` in `acqus` is 0 (a placeholder): the pulse program sets `d31 = vd_list[...]` for every plane, so the list values are the delays.
* Duplicate entries of a list (the NEO lists repeat two delays) are meant as error estimates: fit them as ordinary points.

## Detecting the layout (interleaved or one after the other)

**Order of the tests (`bruker.guess_plane_layout`, corrected 2026-11-01):** (1) `NBL` in `acqus` equal to the number of planes means interleaved (the pulse program loops over the list inside every t1 increment and writes the block with `wr #0`): certain. (2) The delay test below (plane intensity against the delay list). (3) A `hsqct1 / hsqct2 ... 3d` relaxation program with `TD` of `acqu3s` = planes and `NBL` 1: interleaved. (4) `NBL` 1 and `TD` of `acqu3s` = planes for any other experiment: one after the other (a real 3D). (4) is applied last because the relaxation experiments (`hsqct1etf3gptcwg3d`, `hsqct2etf3gptcwg3d`) have `TD3` = 12 and `NBL` = 1 and are **interleaved**: the delay test on 32 real stacks of the laboratory gave rho -0.8 to -1.00 for the interleaved layout in 25 of them (the 7 others are weaker and agree with their siblings), never a clear stacked case.

What was learned on a T1 and a T2 series; 12 planes x 128 rows; the planes are **interleaved**):

* Reading interleaved rows as sequential puts the first ~11 t1 points of all 12 delays into every "plane": all delays overlapped, ~360 replica peaks instead of ~90.
* **Agreement with an NMRPipe script is not proof**: the user's `fid.com` (`-zN 12`) assumes sequential planes and matched Pheasant NMR's sequential plane 1 (correlation 0.998).
* Tests that did **not** work: counting sharp peaks (the sign of the difference depends on the data: a synthetic stack gave the opposite), t1 coherence of neighbouring rows
  (neighbouring rows of a wrong plane are the same t1 of other planes, hence coherent too), energy decay along t1 (row-parity artefact).
* The test that works and is used (`bruker.guess_plane_layout`): the plane signal must vary smoothly with the delay list. Spearman rho of the plane energy against the list:
  -1.00 / -0.83 for the true layout of the two experiments, +0.24 / +0.02 for the other; the same on copies re-ordered to the other layout. Needs a list with more than two different values;
  without it only a cautious peak-count test is used and the result is labelled less reliable.
* Afterwards the intensities fall smoothly with the delay (T1 5.8x from 10 to 1200 ms; T2 1.16 to 0.24 over 0-220 ms), which a scrambled mapping could not give.

## Memory

A 12-plane stack of 1536 rows x 2048 points is a 12.6 MB `ser`; in memory the FIDs take 25 MB (complex doubles), the 12 processed planes 11 MB (25 MB without the extract region), and processing peaks
about 60 MB above that. Nothing here needs care. (The `ser` is read once per plane: time, not memory.)

## Open items

* Use `D31` of `acqus` for the `vclist` conversion when no `*time*` file exists, and check the true loop length (the shaped pulses and `DELTA2` inside the CPMG block are not added up by Pheasant NMR).
* Fitting both R1 and R2 of one interleaved experiment in one go (two series from one `ser`).
* T1rho (`t1rho_esgp2d`: a stack of planes with `vplist`) should work as a stack; not yet tried on real data.
