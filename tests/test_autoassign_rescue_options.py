"""The NOESY rescue switch and the probability shown for a placement that no structure calculation confirmed."""
from pheasant_nmr.autoassign import service as sv


def test_tentative_placement_is_never_shown_as_certain():
    assert sv.shown_p(0.994, False) == sv.TENTATIVE_P < 0.98
    assert sv.shown_p(0.3, False) == 0.3                     # a lower value is kept
    assert sv.shown_p(0.994, True) == 0.994                  # confirmed by a structure calculation: unchanged


def test_rescue_can_be_switched_off():
    assert sv._rescue_step("", {"options": {"noesy_rescue": False}}, "AAA", 1, [], None, [], [], [], None, []) is None


def test_rescue_does_not_borrow_a_structure_calculation_unasked(tmp_path):
    assert sv.rescue_structure(str(tmp_path), {"predictor": {"type": "s2cs"}}) is None
