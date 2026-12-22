import numpy as np

from pheasant_nmr import trosy as TR
from pheasant_nmr.exptype import program_name
from pheasant_nmr.autoassign.service import kind_from_pulprog


def test_trosy_programs_and_kinds():
    assert program_name("trhncacbgp2h3d") == "HNCACB" and TR.is_trosy_program("trhncacbgp2h3d")
    assert program_name("b_trhncagp3d") == "HNCA" and TR.is_trosy_program("b_trhncagp3d")
    assert program_name("noesytretf3gp3d", "15N") == "15N-NOESY-TROSY" and kind_from_pulprog("noesytretf3gp3d", ["1H", "15N"]) == "NOESY"
    assert kind_from_pulprog("dipsitrgp3d", ["1H", "15N"]) == "TOCSY"
    assert kind_from_pulprog("trhncogp2h3d", ["15N", "13C"]) == "HNCO"
    assert TR.is_trosy_program("trosyetf3gpsi.2") and not TR.is_trosy_program("hsqcetf3gpsi") and not TR.is_trosy_program("trosyargp")
    assert not TR.is_trosy_program("hncacbgpwg3d")


def test_best_shift_finds_the_corner():
    rng = np.random.default_rng(3)
    true = np.column_stack([rng.uniform(105, 130, 120), rng.uniform(6.5, 10, 120)])
    corner = (0.91, -0.093)                                            # 500 MHz, J/2 = 46 Hz
    pts = true + np.array(corner)
    cands = [(s * 0.91, t * 0.093) for s in (1, -1) for t in (1, -1)]
    c, n, n0 = TR.best_shift(true, pts, cands)
    assert c == corner and n > n0
    c, n, n0 = TR.best_shift(true, true, cands)                         # the same type: no shift
    assert c == (0.0, 0.0)
