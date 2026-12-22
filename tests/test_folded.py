"""Folded 15N peaks (autoassign/folded.py): ubiquitin A46 seen one spectral width low is a candidate; answers are applied / undone."""
from pheasant_nmr.autoassign import folded as FO


def _rows():
    return [dict(residue=46, aa="A", N=103.922, p=1.0), dict(residue=47, aa="G", N=102.9, p=1.0), dict(residue=48, aa="K", N=122.0, p=1.0)]


def test_a46_is_a_candidate_and_others_not():
    prior = {(46, "N"): [(131.1, 1.5)], (47, "N"): [(103.5, 1.5)], (48, "N"): [(121.5, 1.5)]}
    c = FO.candidates(_rows(), prior, 29.0)
    assert [x["residue"] for x in c] == [46] and abs(c[0]["N_unfolded"] - 132.922) < 1e-6 and c[0]["k"] == 1


def test_answers_apply_and_undo():
    rows = _rows()
    prior = {(46, "N"): [(131.1, 1.5)]}
    res = dict(result=dict(rows=rows, folded=dict(candidates=FO.apply(rows, FO.candidates(rows, prior, 29.0), {}), decisions={})))
    assert res["result"]["folded"]["candidates"][0]["state"] == "ask" and rows[0]["N"] == 103.922
    FO.decide(res, 46, True)
    assert rows[0]["N"] == 132.922 and rows[0]["N_obs"] == 103.922
    FO.decide(res, 46, False)
    assert rows[0]["N"] == 103.922 and "N_obs" not in rows[0]
    rows2 = _rows()                                                    # a new run re-applies a "yes"
    out = FO.apply(rows2, FO.candidates(rows2, prior, 29.0), {"46": dict(accept=True, N_obs=103.922)})
    assert out[0]["state"] == "yes" and rows2[0]["N"] == 132.922


def test_thr_cb_folded_in_a_narrow_13c_window_is_a_candidate():
    # ICV84 jobs 23 / 24 (13C 14-64 ppm, SW 50): Thr CB 69.8 seen at 19.8; CA and other CB are not candidates
    rows = [dict(residue=30, aa="T", CA=62.0, CB=19.8, p=1.0, pa=dict(CA=1.0, CB=0.95)), dict(residue=31, aa="V", CA=62.5, CB=32.5, p=1.0, pa=dict(CA=1.0, CB=1.0))]
    prior = {(30, "CB"): [(69.6, 1.2)], (30, "CA"): [(62.0, 1.0)], (31, "CB"): [(32.4, 1.0)], (31, "CA"): [(62.3, 1.0)]}
    c = FO.candidates(rows, prior, 50.0, atom="CB") + FO.candidates(rows, prior, 50.0, atom="CA")
    assert [(x["residue"], x["atom"]) for x in c] == [(30, "CB")] and abs(c[0]["unfolded"] - 69.8) < 1e-6
    res = dict(result=dict(rows=rows, folded=dict(candidates=FO.apply(rows, c, {}), decisions={})))
    FO.decide(res, 30, True, atom="CB")
    assert rows[0]["CB"] == 69.8 and rows[0]["CB_obs"] == 19.8 and "13C (CB)" in rows[0]["folded"]
    assert FO.accepted(res["result"]["folded"]["decisions"]) == {(30, "CB"): (19.8, 69.8)}
    FO.decide(res, 30, False, atom="CB")
    assert rows[0]["CB"] == 19.8 and "CB_obs" not in rows[0] and "folded" not in rows[0]
