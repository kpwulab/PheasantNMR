"""folding.py: fold into a window, align a narrow HSQC on a wide one, unfold peaks onto references."""
import numpy as np

from pheasant_nmr import folding as FD


def test_fold_and_align():
    hi, sw = 125.21, 17.2                                       # an example window
    assert abs(FD.fold(127.04, hi, sw) - 109.84) < 1e-6 and abs(FD.fold(106.13, hi, sw) - 123.33) < 1e-6 and FD.fold(118.0, hi, sw) == 118.0
    wide = np.array([[127.04, 7.31], [118.0, 8.10], [106.13, 7.70]])
    narrow = np.array([[109.84, 7.31], [118.02, 8.10], [123.33, 7.70]])
    al = {a["i"]: a for a in FD.align(narrow, wide, (hi, sw))}
    assert al[0]["k"] == 1 and abs(al[0]["true"] - 127.04) < 1e-6 and al[1]["k"] == 0 and al[2]["k"] == -1


def test_unfold_onto_references():
    win = (48.72, 40.0)                                         # the 13C part of the SM-NOESY 307C
    ref = np.array([[58.3, 4.21], [17.9, 1.35], [40.1, 2.02]])     # CA 58.3 / HA 4.21 appears at 18.3
    x, h = np.array([18.3, 17.9, 40.1, 30.0]), np.array([4.21, 1.35, 2.02, 3.00])
    xt, moved = FD.unfold(x, h, ref, win, (17.9, 58.3))
    assert moved == 1 and abs(xt[0] - 58.3) < 1e-6 and xt[1] == 17.9 and xt[3] == 30.0
    assert FD.same_window((125.2, 17.2), (125.21, 17.2)) and not FD.same_window((135.56, 35.0), (125.21, 17.2))


def test_unfold_pair_two_windows():
    """a peak folded by different widths in the HSQC (18 ppm) and the 3D (22 ppm) is moved onto the HSQC root."""
    import numpy as np
    from pheasant_nmr import folding as FD
    win3, winh = (126.98, 22.0), (124.98, 18.0)
    ref = np.array([[120.59, 8.521], [109.89, 8.521]])          # G38 and V40 in the HSQC
    x = np.array([124.55, 105.89, 115.0]); h = np.array([8.521, 8.521, 7.9])
    new, moved = FD.unfold_pair(x, h, ref, win3, winh)
    assert np.allclose(new, [120.55, 109.89, 115.0], atol=0.1) and moved == 2
