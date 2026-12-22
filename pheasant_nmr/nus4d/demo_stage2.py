"""``python -m pheasant_nmr.nus4d.demo_stage2``: the metrics on the baseline that stage 3 has to beat (the zero-filled NUS spectrum, no reconstruction), per sampling level and seed."""
import itertools

import numpy as np

from . import hypercomplex as H, metrics, schedule, synthetic as S


def main(grid=(12, 14, 12), nx=32, zf=(1, 2, 2, 2), k=10, dynamic_range=1000.0, seeds=3):
    print("zero-filled NUS spectrum (NO reconstruction): %s complex points, %d peaks over %g:1, noise-free; found = height >= 50 %% of the fully sampled FFT within 1.5 points" % ("x".join(map(str, grid)), k, dynamic_range))
    print(" NUS % | seed | found     | false peaks | height ratio median (weak third / strong third) | weak slope  strong slope")
    for frac in (0.05, 0.10, 0.15, 0.25):
        for seed in range(seeds):
            peaks = S.random_peaks(k, seed=seed, dynamic_range=dynamic_range, wmax=2.6)
            ref = S.reference_spectrum(peaks, grid, nx, zf)
            pos = S.peak_positions(peaks, ref.shape)
            heights = np.array([max(ref[tuple(np.mod(np.rint(p).astype(int) + o, ref.shape))] for o in itertools.product(range(-1, 2), repeat=4)) for p in pos])
            sched = schedule.poisson_gap(grid, frac, seed=seed)
            z = H.to_complex_tensors(S.direct_real(H.rows_to_components(S.make_rows(peaks, sched, nx, (4, 4, 4)), sched, (4, 4, 4))))
            spec = S.zero_filled_spectrum(z, sched, grid, zf[1:])
            r = metrics.evaluate(spec, pos, heights, threshold=0.3 * heights.min(), ref_spec=ref)
            print("  %3d  |  %d   |  %2d / %2d  |   %4d      |   %.2f (%.2f / %.2f)   |   %.2f   %.2f" % (100 * frac, seed, r.recovered, r.n_true, r.false_peaks, np.median(r.ratio), r.weak_ratio_median, r.strong_ratio_median, r.weak_slope, r.strong_slope))


if __name__ == "__main__":
    main()
