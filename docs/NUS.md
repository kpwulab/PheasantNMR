# NUS 3D in Pheasant NMR: how it works, how it was worked out, how it was checked

Written 2026-10-30. This file is about **non-uniformly sampled (NUS) 3D data** (checked in detail on HN-detected experiments; the author has also processed an HCCH-TOCSY and more than 10 NUS 3D experiments with it, and reports that they work well) and the reconstruction by
iterative soft thresholding (IST) that Pheasant NMR does. It says what is known, what was inferred, and what was not found out.
The user-level summary is in `MANUAL.md` (short) and `MANUAL_DETAILED.md` (section 2j-1); the numbers per release are in `../CHANGELOG.md`; code: `pheasant_nmr/nus.py`.

## 1. What a NUS 3D experiment is on disk

A Bruker NUS 3D (here `hncogpwg3d`, `hncacogpwg3d`, ...) records only some points of the (15N, 13C) grid of the two indirect dimensions.

| File / parameter | Content |
|---|---|
| `nuslist` | one line per **sampled complex point**: `a b`, the 15N index (0 ... NusTD(15N)/2 - 1) and the 13C index. The same list is in `nuslist.used` when hmsIST was run. |
| `acqu2s`, `acqu3s` `NusTD` | the **full** grid in real points (complex points = NusTD / 2). `TD` of the indirect dimensions is *not* the grid: for a NUS experiment `TD` of one of them holds the number of recorded rows, the other is 1 (for example TD 320 and 1) |
| `acqus` `NusAMOUNT`, `NUSLIST`, `NusSEED` | percent of the grid that was sampled, the name of the list, the seed of the Poisson-gap generator |
| `ser` | **four rows per line of `nuslist`**, in the order of the list. The four rows of one sampled point are, as in a uniform 3D with the 15N rows innermost: 15N cos with 13C cos, 15N sin with 13C cos, 15N cos with 13C sin, 15N sin with 13C sin |
| `FnMODE` 5 (or 4) of both indirect dimensions | States-TPPI (States): in TPPI every second complex point (odd index) of a dimension has its sign inverted |

Checks that Pheasant NMR makes (`nus.read_nus`): a `nuslist` exists, `ser` has exactly 4 rows per line, all indices are inside the grid, both dimensions are
States or States-TPPI. Echo-antiecho NUS is refused (not implemented, never seen here).

Example: grid 20 x 40 complex points, 80 sampled = 10 % (`NusAMOUNT` 10), `ser` = 320 rows x 2048 int32.

## 2. What the user's hmsIST workflow does (read from the scripts)

A folder with a complete hmsIST + NMRPipe run (csh scripts) shows:

1. `convert.com`: `bruk2pipe` writes one file per sampled point (`fid/dataNNN.fid`, 4 rows of 2048 points each: `-yN 4 -zN <n sampled>`).
2. `prepare4recon.com`: for every file the direct dimension is processed: `SOL`, `SP -off 0.5 -end 0.98 -pow 2 -c 0.5`, `ZF -auto`, `FT`,
   `PS -p0 <p0> -p1 0 -di` (real part only), `EXT` (the amide region). `pipe2xyz -z` regroups the data: **one file per 1H point**
   (`yzx/dataNNN.dat`), each holding the sampled points x 4 real values (80 x 4 floats in the example).
3. `hmsist.com` / `recon.py`: `hmsIST -dim 2 -incr 1 -xN 88 -yN 128 -user 1 -itr 250 -i_mult 0.98 -e_mult 0.98 -verb 0 -ref 0 -vlist nuslist.used`
   (the example uses `-autoN 1` instead of `-xN` / `-yN`), once per 1H point, many in parallel (`recon.py`, a pool of processes).
   Output `yzx_ist/dataNNN.phf`.
4. `prepare4ft.com`: `phf2pipe -user 1` turns the `.phf` files into NMRPipe data (`rec/dataNNN.ft1`).
5. `ft.com` / `ft-rev.com`: the two indirect dimensions: `SP`, `ZF -auto`, `FT -alt`, `PS`, (`REV`, `LP -auto` in `ft-rev.com`), `TP`, the same again,
   `POLY -auto -ord 1`. Result `3Dspectrum.dat`.

**What the reconstruction produces**: not a spectrum but the **filled-in time domain** of the two indirect dimensions: for every 1H point a hypercomplex grid
(4 reals per point). With `-autoN 1` the grid is the acquired one, 20 x 40; with `-xN 88 -yN 128` it is extended beyond the
acquired points (88 x 128, an extrapolation). The Fourier transforms, windows and linear prediction come afterwards from NMRPipe.

## 3. How it was worked out (in order, including what did not work)

1. **Reading the scripts** (section 2) gave the data flow and the parameters. Nothing about the algorithm itself is in them.
2. **Running the program.** `hmsIST` in the user's folder is a static Linux binary without the execute permission. A **copy in a scratch folder**
   (never the user's files) was made executable and run on three 1H points with the command of `hmsist.com`: the three outputs were identical
   byte by byte to the user's `.phf` files. So the program is deterministic and the command line is understood.
3. **File layout.** Input: 512-float NMRPipe header, then 80 x 4 (or 210 x 4) floats. Output: header, then (xN x yN) x 4 floats. Finding where each sampled
   input point appears in the output (nearest 4-vector, they agree within a few %) gave the row order: `row = b * xN + a` with `a` the first column of the
   `nuslist` (15N) and `b` the second (13C). The first column of the list is therefore the fast dimension `x` of hmsIST.
4. **Probes of the behaviour** with modified inputs (the program is a black box, so this is inference):
   * input x 2 gives output x 2 exactly: the threshold is relative to the data (the tallest peak), not absolute;
   * the number of iterations: after 1 iteration the output holds 0.06 %, after 2: 0.12 %, 5: 0.6 %, 20: 10 %, 250: 99 % of the measured amplitude at the
     sampled points. The amplitude is built up step by step: a threshold that starts near the tallest peak of the zero-filled spectrum and falls
     (factor `-i_mult 0.98` per iteration; 0.98^250 = 0.006), and what lies above the threshold is added to the result;
   * keeping only one of the four components: the other three come out as zero and the kept one is very different (100 % relative difference):
     the four components belong together, they are not reconstructed one by one.
5. **What did not work.** Hypothesis tests for the exact hypercomplex handling of hmsIST (which pairing and signs of the four components make its
   output exactly sparse after a Fourier transform; the best convention still left 1320 of 11264 points above 10^-3 of the maximum after one iteration)
   did not give a clear answer. The exact threshold rule and the meaning of `-e_mult` were **not** found. Pheasant NMR therefore does **not** reproduce
   hmsIST step by step.
6. **A different route: build the standard algorithm and validate it against truth.** IST is published (Hyberts et al., J Biomol NMR 52, 315 (2012)).
   It was implemented from that description (section 4) and checked against something that is known to be right: a **uniform** HNCO of the same sample
   and two NUS HNCO of the same sample with the same acquisition settings (10 % and 5 %).
   First on single 1H planes (a quick loop, minutes), then on the whole cube.
7. **Choices made on that test** (section 5): treating Zp and Zm as two data sets of one spectrum rather than Zp alone (0.96 -> 0.97 at 10 %,
   0.95 -> 0.99 at 5 %), 500 iterations with a threshold factor 0.99 instead of 250 with 0.98 (better at 5 %), a frequency grid of 64 x 128 for a 20 x 40
   time grid (3.2 x) instead of 32 x 64 or 20 x 40 (the last is clearly worse).
8. **The layout of hmsIST's output was decoded** once a second folder with the hmsIST run appeared: with the
   rows ordered `b * 20 + a`, the components in the order of `ser`, and **no TPPI signs** in the hmsIST files (they are applied by `FT -alt`), the
   reconstruction of Pheasant NMR and that of hmsIST agree point by point at a correlation of 0.984 (section 6).
9. **A wrong alarm that is worth keeping.** The first end-to-end comparison with the user's cube showed peak heights of 0.28 of theirs. It was
   not the reconstruction: `ft-rev.com` has `LP -auto` in both indirect dimensions (the time domain is doubled by linear prediction, heights x 4) and
   the Pheasant NMR run had LP off. Running the user's own scripts in a scratch copy on their hmsIST output reproduced their cube exactly, and the
   same hmsIST output through the Pheasant NMR stages with LP on gave their cube again (correlation 0.997, height ratio 0.999): the later Pheasant NMR stages are
   equivalent to NMRPipe's, and the remaining differences are the reconstruction.

## 4. The algorithm Pheasant NMR uses

For every 1H point (they are independent) with the 1H transform already applied (real part, `threed._stage1`):

* Data: for each sampled point (a, b) the 13C-cosine part `Zc(a,b)` and the 13C-sine part `Zs(a,b)`, both complex in 15N
  (`Zc = c15 + i s15` of the cos13 pair, `Zs` of the sin13 pair). States-TPPI signs (-1)^(a+b) are applied to the four rows first.
* Model: one complex spectrum `X(F15N, F13C)` on a frequency grid `N2 x N3` (default: the next power of two >= 2.5 x the time grid, 64 x 128 for 20 x 40).
  The two complex combinations of the data are two views of it:
  `Zp = Zc + i Zs = sum X exp(+i(w2 a + w3 b))` and `Zm = Zc - i Zs = sum X exp(+i(w2 a - w3 b))`
  (the 13C frequency has the other sign for Zm). `Zp = IFFT2(X)`; `Zm`: inverse FFT over 15N and forward FFT over 13C (unitary scaling).
* Iteration (ISTA with a falling threshold), `m` = sampling mask, `r` = residual:
  1. `Y = X + (A_p^H r_p + A_m^H r_m) / 2` where `A^H` is the adjoint transform (a forward FFT2 for Zp; the opposite directions for Zm);
  2. `X = Y * max(0, 1 - T / |Y|)` (soft threshold of the complex value);
  3. `r_p = m * (Zp - IFFT2(X))`, `r_m = m * (Zm - Fm(X))`;
  4. `T = T * gamma`.
  `T` starts at the tallest peak of the zero-filled spectrum of the plane (per plane); `gamma` = 0.99, 500 iterations (0.99^500 = 0.0066).
* **How the iteration is computed (since 2026-11-01, `nus.ist_batch`; the plain version above is `nus.ist_batch_full`).** The data and the residual live on the g2 x g3 block of the time grid only (40 x 64 in the example); the padded N2 x N3 grid (128 x 256) is zero outside it. So:
  * the adjoints are done on the block with zero padding (`n=` of `scipy.fft`): `A_p^H r_p + A_m^H r_m = FFT_15N( FFT_13C(r_p) + IFFT_13C(r_m) )`, one 15N transform for the sum, because the transforms along the two axes commute;
  * the forward transforms are cut to the block: `U = IFFT_15N(X)[:g2]` is shared, `Zp = IFFT_13C(U)[:, :g3]` and `Zm = FFT_13C(U)[:, :g3]`;
  * the residuals `r_p`, `r_m` are g2 x g3 arrays (not N2 x N3), the soft threshold is done in place (`|Y| = 0` gives `T / 0 = inf`, which the maximum turns into 0).
  Per iteration about 2.5 times fewer FFT operations than the plain version; the result is the same to rounding (relative difference 1e-7 to 1e-6 per plane; after 500 iterations isolated voxels of a cube differ by 0.1 % of the strongest peak, rms 0.03 times the noise).
* Result: `Zc` and `Zs` on the whole time grid from `X` (`(Zp + Zm) / 2` and `(Zp - Zm) / 2i`), cut to the acquired grid.
  This is what the uniform 3D stages (15N and 13C windows, zero fill, FT, REV, LP, POLY) get as input, in the same array layout
  (13C increment, cos / sin of 13C, 1H, 15N).
* Computation: planes are done in batches of 2 on the worker processes (`parallel.Arena`; `nus.IST_BATCH`, environment variable `PHEASANT_IST_BATCH`), 32-bit FFTs (`scipy.fft`). Since 2026-11-01 the iterations work on the data block of the time grid only (see section 10), about 11 ms per plane for 40 iterations of a 128 x 256 grid on one core (the first version: 62 ms for a 64 x 128 grid, batches of 32);
  the reconstruction of the 839 planes of a NUS HNCO takes a few seconds on 8 workers, the whole 3D run 41 s (a uniform 3D with LP and POLY: 17 s).

What is the same as hmsIST in spirit: reconstruction of each 1H point separately, a threshold that falls from the tallest peak by a constant factor, a
sparse spectrum that is summed up. What is not known to be the same: the exact rule for the threshold, the extension of the time grid, any use of the
residual after the last iteration, the handling of the imaginary parts.

## 5. Parameters

| Option | Default | Meaning |
|---|---|---|
| `--ist-iter` / `ist={"itr":..}` | 500 | iterations |
| `--ist-gamma` / `ist={"gamma":..}` | 0.99 | factor of the threshold per iteration (250 x 0.98 gives nearly the same at 10 %, slightly worse at 5 %) |
| `ist={"grid":(N15N, N13C)}` | next power of 2 >= 2.5 x grid | size of the frequency grid of the reconstruction; equal to the time grid is clearly worse |
| `--threed-params FILE` | none | the saved 3D parameters (`PheasantNMR-3D.params.json`) of a processed uniform 3D: 1H, 15N and 13C phases, windows, REV, LP, POLY |
| `--workers N`, `PHEASANT_WORKERS`, the cores box | the physical cores (at most 16); kept within 1 ... physical cores | worker processes |

The time grid is **extended** beyond the acquired points only on request (the setting *time domain* x1.5 / x2, `--ist-extend`, 1 to 4 times the acquired grid; the idea is the one of the final lengths `-xN` / `-yN` of hmsIST, which is where an experiment of the author got its grid of 88 x 128; not tested against hmsIST output). The default is the acquired grid.

## 6. How well it works (all numbers from the data of this laboratory, 2026-10-30)

**A. Against a uniform experiment of the same sample** (a uniform HNCO and two NUS HNCO, 10 % and 5 %,
same settings; 20 x 40 grid; the same 1H phase and processing for all).

| Check | Job 61 (10 %) | Job 71 (5 %) |
|---|---|---|
| Per 1H plane, standard (cos/sin, real) spectrum: correlation with the uniform plane, zero filling of the sparse data | 0.37 | 0.27 |
| the same, IST with Zp only | 0.96 | 0.95 |
| the same, IST with Zp and Zm (used) | 0.97-0.98 | 0.99 |
| Whole cube (LP and POLY on): voxel correlation | 0.87 | 0.94 |
| Heights of the 200 strongest uniform peaks (correlation) | 0.99 | 0.99 |
| Peak height, NUS / uniform (best of 3x3x3 points) | 0.59 | 0.69 |
| Signal of the experiment itself at the sampled time points, NUS / uniform | 0.69 | (not measured) |

The NUS experiments have 0.69 of the signal of the uniform one, so the 5 % reconstruction keeps the amplitude and the 10 % one loses about 15 %.
(The time-domain amplitude kept by the IST at the sampled points is 0.97 of the measured one on the strongest planes.)

**B. Against a user's hmsIST result** (HN(CA)CO, 10 %, 80 of 800 points; hmsIST 250 iterations, factor 0.98).

| Check | Result |
|---|---|
| The user's cube is reproduced from their `yzx_ist` files by `ft-rev.com` run here (NMRPipe) | correlation 0.99999, height ratio 1.0000 |
| Their time grid through the Pheasant NMR 15N / 13C stages (LP order 8, windows as `ft-rev.com`, no POLY) | correlation 0.997, height ratio 0.999 |
| Reconstructed time grid of one strong 1H point: Pheasant NMR against hmsIST (components in the order of `ser`, TPPI signs applied) | correlation 0.984, amplitude ratio 1.07 (1.01 at the sampled points, 1.07 at the others) |
| Whole cube, same stages for both | voxel correlation 0.968; strongest peak 0.988 of theirs; S/N of the strongest peak (corner rms) 2249 against 2154 |
| Strongest 100 peaks | all of each cube are among the strongest 200 of the other |
| Strongest 200 peaks | 92-94 % mutual; heights of the matched ones correlate at 0.994, median ratio 0.97 |
| Beyond the strongest 500 peaks | about half agree (68 % at 500, 56 % at 1000 within the top 2N): these are at the noise level |

There is **no uniform HN(CA)CO** in these projects, so for the weak peaks there is no ground truth: the two methods only agree with each other.

## 7. How to repeat the checks

```bash
# the reconstruction + processing from the command line (writes a UCSF cube; the phases come from a processed uniform job)
pheasant --workers 8 process NUS-job --threed-params uniform-job/PheasantNMR/PheasantNMR-3D.params.json -o cube.ucsf
```

* **Against a uniform experiment**: process the uniform job and the NUS job with the same `--threed-params` file, then compare the two cubes (voxel
  correlation, heights at the strongest peaks of the uniform one; a 3x3x3 neighbourhood absorbs the 1-point shifts).
* **Against hmsIST**: work in a *copy* of the folder. NMRPipe is installed here (`/opt/software/nmrpipe`; in csh `setenv NMRBASE /opt/software/nmrpipe`,
  `set path = ($NMRBASE/nmrbin.linux212_64 $NMRBASE/com $path .)`). `prepare4ft.com` then `ft-rev.com` (delete its last line, `proj3D.tcl`) on
  the `yzx_ist` files reproduce the user's cube. To send the Pheasant NMR reconstruction through the same scripts, write it as `.phf` files: the 512-float
  header of one of the hmsIST files, then 800 x 4 floats per 1H point, row = 13C index x 20 + 15N index, components `[c15c13, s15c13, c15s13, s15s13]`
  (real and imaginary parts of `Zc` and of `Zs`), TPPI signs removed.
* **Unit test**: `tests/test_features.py::test_nus_ist_fills_in_the_unsampled_points_of_a_sparse_signal` (a synthetic sparse signal at 25 % sampling:
  the unsampled points are recovered to within 25 %, zero filling recovers none).

## 8. What is not done, not known, or not checked

* The browser page for NUS works but was tested on one job by its author only: the phases of 15N and 13C are taken from a uniform job (copy button) because the sparse planes give no usable 15N / 13C phase.
* The exact algorithm of hmsIST (threshold rule, `-e_mult`, treatment of imaginary parts) was not found; Pheasant NMR agrees with its result, it does not copy it.
* Extension of the time grid to arbitrary final lengths (as `-xN 88 -yN 128`; only 1.5 / 2 times the acquired grid are offered, see the manual, Process 3D), 4D, echo-antiecho in the 13C / 1H dimension of a 3D (echo-antiecho in the 15N dimension is read, see section 10; the check there is that the sparse rows equal the uniform reader, not a comparison with a reference reconstruction), sampling schedules other than the Poisson-gap ones seen
  here (5, 10, 25 %), experiments that are not HN-detected (an HCCH-TOCSY was processed and works well according to the author; no comparison with a reference is recorded).
* Only two experiment types were compared with a reference: HNCO (against uniform) and HN(CA)CO (against hmsIST). Nothing was checked for
  CBCA(CO)NH, HNCACB, TOCSY and NOESY NUS experiments of the same projects.
* Weak peaks: a sparse reconstruction can lose or invent them. The comparisons above say where the two methods agree (the strong peaks) and where
  they do not (the noise level), not which one is right there.
* The amplitude: at 10 % sampling the peaks come out about 15 % lower than the acquired signal (section 6A); the cause was not looked for (a bias of the
  soft threshold is the first suspect; 2000 iterations with a factor 0.997 raise the amplitude kept at the sampled points from 0.970 to 0.983).

## 9. Where the code is (3D)

| What | Where |
|---|---|
| Reading the experiment, the rows into the layout of the uniform 3D, TPPI signs | `nus.read_nus`, `nus.sparse_raw` |
| IST for a batch of planes | `nus.ist_batch` |
| Blocks of 1H points on the worker processes | `nus._ist_block`, `nus.process_nus_3d`, `parallel.Arena` |
| The shared 15N / 13C stages (same for uniform and NUS) | `threed._run_3d`, `threed._stage2`, `threed._stage3` |
| Browser page | `phaser.State` (`_opts3d`, `copy_params3d`, `process3d`), `nus.read_sparse_cube`, `phaser.html` (Process 3D tab, `p3dNus`) |
| Command line | `cli._cmd_process` (`--threed-params`, `--ist-iter`, `--ist-gamma`) |

## 10. NUS 2D

A 2D (for example a 15N-HSQC) whose `acqu2s` has `NusTD` larger than `TD` and a `nuslist` of one complex-point index per line; `ser` holds two rows (echo, antiecho) or two rows (cos, sin) per line. Example: `NusTD` 256 = 128 complex points, 76 sampled (60 %), `TD` 152.

* **Reading** (`bruker.nus_schedule_2d`, `bruker.read_bruker`): the rows are turned into cos / sin as for a uniform 2D, the States-TPPI sign follows the increment index (not the row number), and the sampled increments are put at their places on the full grid (zero elsewhere, `meta["nus2d"]`).
* **Reconstruction** (`nus.ist_1d_batch`, `nus.reconstruct_2d`, called at the end of `pipeline.direct_ft`): after the 1H transform every point of the direct dimension is a t1 trace of cos / sin; IST is the one of section 4 with one dimension (Zp = sum X exp(+i w t), Zm = sum X exp(-i w t); soft threshold from the largest point of the zero-filled spectrum, factor `gamma` per iteration, grid 2.5 x the time grid rounded up to a power of 2, 32 bit). It is done on the complex data before the 1H phase is applied: a phase that depends only on the 1H position multiplies a whole trace and the threshold looks at magnitudes, so the result does not depend on the phase.
* **Check 1** (simulation with a known answer): a fully sampled job (same sample, SW and carriers) masked with the schedule of a NUS job and reconstructed. Peak heights of the 60 strongest peaks of the 6-10.5 ppm region against the fully sampled spectrum: IST 0.982 (MAD 0.009), zero-filling 0.637; the time points that were not sampled are recovered to a relative rms error of 0.36 (200 iterations 0.45, 500 and 1000 iterations 0.36: 500 is converged). *A first version of this check selected the peaks from the whole spectrum, found the water line, which is outside the reconstructed region, and gave a ratio of exactly 1.000: peaks must be picked inside the region.*
* **Check 2** (real data): a NUS job (NS 4) against a uniform one (NS 8, receiver gain equal): 80 strongest peaks, positions the same (median distance 0 points of the zero-filled grid, 71 within 3), peak height 0.482 of the uniform ones (MAD 0.008; 0.5 expected from NS).
* **Not done**: a comparison with TopSpin's (or hmsIST's) reconstruction of the same data; other schedules than the one used; a unit test.
* **Time**: about 6 s for 2048 1H points (all of them are reconstructed; the region of interest is not used to save time because the 1H slices outside it are drawn too).

## 9b. Efficiency: what was found and how it is set (2026-11-01)

| What | Before | Now |
|---|---|---|
| One core, one plane, 40 iterations, grid 128 x 256 | 28 ms | 11 ms (pruned transforms, in place) |
| 16 workers against 1 (reconstruction alone) | 1.8 times (batches of 32 planes: the workers wait for the main memory) | 11 to 12 times (batches of 2 planes) |
| Job 43 (HCCH-TOCSY, 1260 planes, 500 iterations), whole run without POLY, 16 workers | 346 s | 17 s (8 workers 32 s, 12 workers 23 s) |
| Workers | half of the logical processors | the physical cores, at most 16; any number kept within 1 ... the physical cores |

Rules that came out of it: (1) **a worker must work on few planes at a time** (2; `PHEASANT_IST_BATCH`), because the iteration streams about ten arrays of (planes x N2 x N3) through the cache; (2) **more workers than physical cores do not help** (24 as fast as 16, 32 twice as slow); (3) **a benchmark of a tenth of a second says nothing about 16 workers** (startup and the tail dominate): use at least some hundreds of planes. Not parallel: reading, the first slab of each stage, writing the cube; POLY (order 4) takes 17 s on 16 workers for this cube and is the next thing to speed up. NUS 2D runs in one process.

## 10. HCCH-TOCSY against NMRPipe + hmsIST, and the speed (2026-11-01)

**Data.** Pulse program `hcchdigp3d2`, 13C x 13C x 1H, 10 % NUS: 256 of a 40 x 64 grid, 2048 points of 1H, States-TPPI. The author's hmsIST run (`-autoN 1 -itr 250 -i_mult 0.98`) and NMRPipe scripts are in the folder (`ft-rev.com`: LP, window, ZF, FT, POLY). The reference cube is `3Dspectrum.dat`; it was reproduced exactly from the `rec/` files with `ft-rev.com` in a scratch copy (correlation 0.9999997 with the author's file).

**Alignment of the two cubes.** The 1H axes are the same orientation, 352 points apart (the extracted ranges differ: 8.0 to -0.9 ppm against 6.0 to -1.0 ppm; part of the offset is the 0.056 ppm referencing difference). The two 13C axes are swapped, not flipped, and aligned point for point; their ppm labels differ by 2.7 ppm because the author's NMRPipe scripts use a carrier of 45.714 ppm and the acquisition says 42.998 ppm (the calibration, not a processing difference).

**Same settings in both** (indirect windows sine squared, LP on, no POLY; Pheasant NMR with IST 500 x 0.99, the hmsIST run has 250 x 0.98):

| Check | Result |
|---|---|
| Voxel correlation of the cubes (256 x 256 x 1260) | 0.991 |
| Strongest peak, Pheasant NMR / NMRPipe + hmsIST | 0.977 |
| Strongest 100 peaks of the reference found in Pheasant NMR (within 1 point in 13C, 3 in 1H) | 100 % |
| Strongest 500 / 1000 / 5000 | 99 % / 98 % / 76 % |
| Heights of matched peaks | correlate at 0.998; median ratio 0.94 (10 to 90 %: 0.54 to 1.52) |
| Signal-to-noise of the strongest peak (median absolute deviation of the cube) | 115 900 (Pheasant NMR) against 76 700 (NMRPipe + hmsIST) |

With POLY (Pheasant NMR does POLY last, default order 1, as NMRPipe `-ord 1` at the end): voxel correlation 0.985, heights of matched peaks 0.995. With the settings the author had saved (indirect window sine, not sine squared) the heights of Pheasant NMR are 1.4 times those of NMRPipe, which is the window, not the reconstruction.

What the numbers say: the strong peaks (the ones used for assignments) agree in position and in height; the weak peaks do not agree one by one (a sparse reconstruction invents or loses them, and the two methods differ in their noise floor: Pheasant NMR's noise is lower, so its strongest peak has the higher signal-to-noise). Not done: a comparison with TopSpin's own reconstruction, and a reference of this experiment from uniform sampling.

**Speed.** The same job took 346 s on 16 workers before; the cores did not help because every worker streamed batches of 32 planes (about 10 arrays of 8 MB each) through the main memory in every iteration (a test of the reconstruction alone: 16 workers 1.8 times faster than one). Now (a) a worker takes **2 planes at a time**, so the arrays stay in the processor cache (the result does not depend on the batch), and (b) the iterations **start from the data block**: the data and the residual exist on the 40 x 64 block of the time grid only, so the transforms of the residual are zero-padded transforms of that block, the transform of the spectrum is cut to it, the 15N transform is done once for both Zp and Zm and once for the sum of the two adjoints (`nus.ist_batch`; the first version is kept as `nus.ist_batch_full` for a test). Single core: 28 ms to 11 ms per plane (40 iterations, 128 x 256). The cube is the same: correlation 1.0000000 with the old one, rms difference 0.03 times the noise.

| Workers | 8 | 12 | 16 |
|---|---|---|---|
| Whole 3D job (reconstruction, LP, transforms, no POLY) | 32 s | 23 s | 17 s |

Of the 17 s, 11 s are the reconstruction. POLY (order 4, both dimensions) adds 17 s.

**Number of workers.** The useful maximum is the number of **physical** cores (`parallel.max_workers`): 24 or 32 workers (the hyperthreads) were no faster than 16, 32 twice as slow. The page, `--workers` and `PHEASANT_WORKERS` are kept within 1 ... the physical cores; the default is the physical cores, at most 16.
