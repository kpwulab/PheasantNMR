"""Which peaks of a CBCANH / CBCA(CO)NH are CB: found by comparing with the HNCA / HN(CO)CA lists (the CA of those lists), else by the CB of alanine, whatever the sign
convention of the spectrum (CB opposite to CA, CB with the CA sign, or the other way round)."""
import numpy as np
import pytest

from pheasant_nmr.autoassign import spinsys
from pheasant_nmr.autoassign.model import PeakList
from pheasant_nmr.autoassign.synth2 import make2

SEQ = "MQIFVAKTLTGAKTITLEVEPASDTIENVAKAKIQDKEGIPPDQQRLIAFAGKQLEDGRTLSDYNIQKESTLHALVLRLRGG"          # ubiquitin-like with extra alanines (nine)


def _lists(cb_sign=-1, flip=False, with_ref=True, seed=3):
    lists, roots, truth, sh = make2(seed, seq=SEQ, cb_sign=cb_sign)
    out = []
    for pl in lists:
        if pl.kind in ("CBCANH", "CBCAcoNH") and flip:
            pl = PeakList(pl.kind, pl.name, pl.xyz, -pl.height)          # CA negative, CB positive
        if not with_ref and pl.kind in ("HNCA", "HNcoCA"):
            continue
        out.append(pl)
    return out, roots, truth, sh


def _cb_found(lists, roots, truth, sh):
    ss = spinsys.build([x for x in lists if x.kind != "HSQC"], roots, cb_sign=-1)
    ok = n = 0
    for s, j in truth.items():
        cb = sh["CB"][j]
        if np.isnan(cb):
            continue
        n += 1
        c = ss[s].cands.get("CBCANH_CB")
        ok += int(c is not None and len(c) and np.min(np.abs(np.asarray(c) - cb)) < 0.4)
    return ok, n


@pytest.mark.parametrize("cb_sign,flip", [(-1, False), (1, False), (-1, True)])
def test_cb_found_with_hnca_reference_for_any_sign_convention(cb_sign, flip):
    ok, n = _cb_found(*_lists(cb_sign, flip))
    assert ok >= 0.9 * n, (ok, n)


@pytest.mark.parametrize("flip", [False, True])
def test_cb_found_from_alanine_when_there_is_no_hnca(flip):
    lists, roots, truth, sh = _lists(-1, flip, with_ref=False)
    assert not any(x.kind in ("HNCA", "HNcoCA") for x in lists)
    ok, n = _cb_found(lists, roots, truth, sh)
    assert ok >= 0.9 * n, (ok, n)


def test_the_two_helpers_say_the_same_thing():
    lists, roots, _, _ = _lists(-1, True)
    cb = next(x for x in lists if x.kind == "CBCANH")
    refs = [x for x in lists if x.kind in ("HNCA", "HNcoCA")]
    assert spinsys._signs_by_reference(cb, refs, roots, 0.6, 0.02, 0.35) == (1, False)
    assert spinsys._signs_by_alanine(cb) == (1, False)
    lists, roots, _, _ = _lists(1, False)
    cb = next(x for x in lists if x.kind == "CBCANH")
    refs = [x for x in lists if x.kind in ("HNCA", "HNcoCA")]
    assert spinsys._signs_by_reference(cb, refs, roots, 0.6, 0.02, 0.35) == (1, True)
    assert spinsys._signs_by_alanine(cb) == (1, True)
