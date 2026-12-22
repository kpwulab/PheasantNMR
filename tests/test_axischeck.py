"""axischeck: a mirrored 15N axis and an indirect 1H moved by SW/4 are found against the 15N- / 13C-HSQC; a correct cube is left alone."""
import numpy as np

from pheasant_nmr import axischeck as AX
from pheasant_nmr.core import Axis, Spectrum


def ax(label, lo, hi, n, mhz):
    sw = hi - lo
    return Axis(label=label, n=n, sw_hz=sw * mhz, obs_mhz=mhz, car_ppm=0.5 * (hi + lo), domain="freq", hi_ppm=hi, dppm=sw / n)


def cube(axes, peaks):
    D = np.random.default_rng(0).normal(0, 1, [a.n for a in axes]).astype(np.float32)
    for p in peaks:
        idx = tuple(int(round((a.hi_ppm - v) / a.dppm)) % a.n for a, v in zip(axes, p))
        D[idx] += 200.0
    return Spectrum(D, axes, {})


rng = np.random.default_rng(1)
NH = np.c_[rng.uniform(7.0, 9.5, 60), rng.uniform(105, 130, 60)]          # 15N-HSQC (1H, 15N)
CH = np.c_[rng.uniform(0.7, 4.8, 80), rng.uniform(15, 65, 80)]            # 13C-HSQC (1H, 13C)


def amide_cube(mirror_n=False, shift_h=0.0):
    A = [ax("1H", -1.0, 9.0, 160, 850.0), ax("15N", 100.0, 135.0, 64, 86.0), ax("1H", 6.0, 10.0, 256, 850.0)]
    pk = []
    cN = AX._window(A[1])[0]                                                 # the mirror centre is the middle of the window, as for a processed axis
    for i, (h, n) in enumerate(NH):
        for hh in CH[rng.choice(len(CH), 3), 0]:
            nn = (2 * cN - n) if mirror_n else n
            x = -1.0 + np.mod(hh + shift_h + 1.0, 10.0)
            pk.append((x, nn, h))
    return cube(A, pk)


def test_correct_cube_is_left_alone():
    r = AX.check(amide_cube(), NH, CH)
    assert not r["fixes"], r["text"]


def test_mirrored_15n_is_found():
    r = AX.check(amide_cube(mirror_n=True), NH, CH)
    f = [x for x in r["fixes"] if x["nucleus"] == "15N"]
    assert f and f[0]["mirror"] and not f[0]["shift_ppm"], r["text"]


def test_quarter_shift_of_indirect_1h_is_found():
    r = AX.check(amide_cube(shift_h=2.5), NH, CH)                            # +SW/4 of a 10 ppm window, so the fix is -SW/4
    f = [x for x in r["fixes"] if x["nucleus"] == "1H"]
    assert f and abs(f[0]["shift_ppm"] + 2.5) < 0.1 and not f[0]["mirror"], r["text"]


def test_apply_relabels_and_mirrors():
    c = amide_cube(mirror_n=True, shift_h=2.5)
    r = AX.check(c, NH, CH)
    c2 = AX._apply(c, r["fixes"])
    assert not AX.check(c2, NH, CH)["fixes"]


def _carbon_cube(moved):
    """an amide 3D with a 13C axis (13C, 15N, 1H) whose carbons are those of the 13C-HSQC, moved by ``moved`` of the 13C window"""
    A = [ax("13C", 10.0, 70.0, 128, 213.0), ax("15N", 100.0, 135.0, 64, 86.0), ax("1H", 6.0, 10.0, 256, 850.0)]
    c, sw = AX._window(A[0])
    pk = []
    for h, n in NH:
        for cc in CH[rng.choice(len(CH), 4), 1]:
            pk.append((float(AX._fold(cc - moved * sw, c, sw)), n, h))
    return cube(A, pk)


def test_weak_13c_axis_moves_only_where_the_pulse_program_says(tmp_path):
    """a lab CBCA(CO)NH: the 1D test of a 13C axis has no pairs; it must not move an axis the pulse program does not move"""
    (tmp_path / "pulseprogram").write_text(";x\nph1 = 0 2\n")                    # no phase ramp
    r = AX.check(_carbon_cube(-0.25), NH, CH, str(tmp_path))
    assert not r["fixes"], r["text"]
    (tmp_path / "pulseprogram").write_text(";x\n(p1 ph1):f1\n  d0\n  \"ph1 = t1loop * -90\"\n")
    ex = AX.ramp_shifts(str(tmp_path))
    assert ex.get("f1") == -0.25
    r = AX.check(_carbon_cube(-0.25), NH, CH, str(tmp_path))
    assert [f["axis"] for f in r["fixes"]] == [0], r["text"]
