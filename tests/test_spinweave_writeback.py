"""The assignment goes back into the peak tables; known assignments are kept or ignored (preserve / ignore)."""
import os

import pytest

from pheasant_nmr import peaktable as pt
from pheasant_nmr.autoassign import service as sv, writeback as wb
from pheasant_nmr.autoassign.model import EXPERIMENTS
from pheasant_nmr.autoassign.refdata import GSGGS_UBQ

from test_autoassign_service import project                                                    # noqa: F401  (the synthetic ubiquitin project)


def _result():
    rows = [dict(residue=1, aa="M", root=0, N=120.0, H=8.0, p=1.0, CA=55.0, CB=33.0, CO=175.0, pa=dict(N=1.0, H=1.0, CA=1.0, CB=1.0, CO=1.0)),
            dict(residue=2, aa="Q", root=1, N=122.0, H=8.4, p=1.0, CA=56.0, CB=29.0, CO=176.0, pa=dict(N=1.0, H=1.0, CA=1.0, CB=1.0, CO=1.0))]
    return dict(rows=rows, sidechain=dict(rows=[dict(residue=2, resname="GLN", carbon="CB", tag="x", C=29.0, H=2.0, p=0.9), dict(residue=2, resname="GLN", carbon="CB", tag="y", C=29.0, H=1.9, p=0.9)]))


def _hnca_table(pos):
    t = pt.new_table("1", [dict(axis="1H"), dict(axis="15N"), dict(axis="13C")])
    for i, (h, n, c) in enumerate(pos, 1):
        t["peaks"].append(pt.new_peak(i, [h, n, c]))
    return t


def _label(A, t, mode="ignore", off=None):
    return wb.label_table(t, "HNCA", A, off or {}, mode, EXPERIMENTS["HNCA"], sv._AXIS)


def test_an_hnca_peak_gets_the_residue_of_its_strip_and_the_residue_before():
    A = wb.Assigned(_result(), "MQ", 1, 0.5)
    t = _hnca_table([(8.4, 122.0, 56.0), (8.4, 122.0, 55.0), (9.9, 100.0, 50.0)])         # CA(i), CA(i-1), a peak on no root
    n = _label(A, t)
    labs = [q["assignment"]["label"] for q in t["peaks"]]
    assert labs[0] == "Q2CA-Q2N-Q2H" and labs[1] == "M1CA-Q2N-Q2H" and labs[2] == "?-?" or not t["peaks"][2]["assignment"].get("resn")
    a1 = t["peaks"][1]["assignment"]
    assert a1["resn"] == 2 and a1["source"] == "spinweave" and a1["dims"][2] == dict(resn=1, resname="MET", atom="CA") and n["labelled"] == 2


def test_the_offsets_of_the_spectrum_are_added_before_the_peaks_are_compared():
    A = wb.Assigned(_result(), "MQ", 1, 0.5)
    t = _hnca_table([(8.4 - 0.036, 122.0 - 0.056, 56.0 - 2.7)])                         # a spectrum that is 0.036 / 0.056 / 2.7 ppm low
    _label(A, t)
    assert t["peaks"][0]["assignment"]["label"] == "?-Q2N-Q2H"                          # the strip is found, the carbon is 2.7 ppm from every atom: not assigned
    _label(A, t, off=dict(H=0.036, N=0.056, CALI=2.7))
    assert t["peaks"][0]["assignment"]["label"] == "Q2CA-Q2N-Q2H"


def test_preserve_keeps_an_assignment_of_another_source_and_ignore_replaces_it():
    A = wb.Assigned(_result(), "MQ", 1, 0.5)
    t = _hnca_table([(8.4, 122.0, 56.0), (8.0, 120.0, 55.0)])
    t["peaks"][0]["assignment"] = pt.parse_assignment("K9CA-K9N-K9H")                    # typed by hand, wrong on purpose
    n = _label(A, t, "preserve")
    assert t["peaks"][0]["assignment"]["label"] == "K9CA-K9N-K9H" and n["preserved"] == 1 and n["labelled"] == 1
    n = _label(A, t, "ignore")
    assert t["peaks"][0]["assignment"]["label"] == "Q2CA-Q2N-Q2H" and n["replaced"] == 1
    t["peaks"][1]["pos"][0]["ppm"] = 5.0                                                # the peak no longer sits on an assigned atom: its own earlier label goes
    assert _label(A, t, "preserve")["cleared"] == 1 and not pt.is_assigned(t["peaks"][1]["assignment"])


def test_hsqc13c_and_hcch_peaks_get_the_atoms_of_their_group():
    A = wb.Assigned(_result(), "MQ", 1, 0.5)
    t = pt.new_table("2", [dict(axis="1H"), dict(axis="13C"), dict(axis="1H")])
    t["peaks"].append(pt.new_peak(1, [2.0, 29.0, 1.9]))                                    # HCCH: attached H 2.0 (HB2), C, other H 1.9 (HB3)
    assert wb.label_table(t, "HCCHTOCSY", A, {}, "ignore", EXPERIMENTS["HCCHTOCSY"], sv._AXIS)["labelled"] == 1
    assert t["peaks"][0]["assignment"]["label"] == "Q2HB3-Q2CB-Q2HB2"


def test_known_assignments_are_read_from_the_hsqc_table_and_checked_against_the_sequence():
    t = pt.new_table("1", [dict(axis="1H"), dict(axis="15N")])
    for i, (lab, pos) in enumerate([("Q2N-Q2H", (8.4, 122.0)), ("K2N-K2H", (8.0, 120.0)), ("?-?", (7.0, 110.0))], 1):
        t["peaks"].append(pt.new_peak(i, list(pos), label=lab))
    assert sv.prior_roots(t, "MQ", 1) == [(122.0, 8.4, 1)]                              # the K at position 2 is not in the sequence (Q): not used; no label: not used


def test_preserve_fixes_the_roots_that_are_known_and_ignore_does_not(project):          # noqa: F811
    proj, truth, mu, names = project
    chosen = [dict(job=j, kind=k) for k, j in names.items()]
    body = dict(sequence=GSGGS_UBQ, first=1, lists=chosen, predictor=dict(type="random-coil"))
    rows = sv.run(proj, body)["result"]["rows"]
    good = [r for r in rows if r["p"] is not None and r["p"] > 0.98 and r["aa"] != "P"][:2]
    a, b = good
    d = os.path.join(proj, "11")
    t = pt.load(d)
    peak = lambda r: min(t["peaks"], key=lambda q: ((q["pos"][1]["ppm"] - r["N"]) / 0.3) ** 2 + ((q["pos"][0]["ppm"] - r["H"]) / 0.03) ** 2)           # noqa: E731
    for src, dst in ((a, b), (b, a)):                                                    # two peaks labelled with each other's residue (wrong on purpose)
        peak(src)["assignment"] = pt.parse_assignment("%s%dN-%s%dH" % (dst["aa"], dst["residue"], dst["aa"], dst["residue"]))
    pt.save(d, t)
    assert [j for j in sv.list_tables(proj)["jobs"] if j["job"] == "11"][0]["prior_assigned"] == 2
    kept = {r["residue"]: r for r in sv.run(proj, dict(body, options=dict(prior_assignment="preserve")))["result"]["rows"]}
    assert abs(kept[b["residue"]]["N"] - a["N"]) < 0.05 and abs(kept[a["residue"]]["N"] - b["N"]) < 0.05                                      # what was given is kept
    ign = {r["residue"]: r for r in sv.run(proj, dict(body, options=dict(prior_assignment="ignore")))["result"]["rows"]}
    assert abs(ign[a["residue"]]["N"] - a["N"]) < 0.05 and abs(ign[b["residue"]]["N"] - b["N"]) < 0.05                                      # ignored: the data decide
    w = sv.writeback(proj, dict(mode="preserve"))                                        # the labels of the peaks that were typed stay
    assert pt.load(d)["peaks"] and peak(a)["assignment"]["label"].startswith(b["aa"] + str(b["residue"]))
    w = sv.writeback(proj, dict(mode="ignore"))
    t = pt.load(d)
    assert peak(a)["assignment"]["label"].startswith(a["aa"] + str(a["residue"])) and w["labelled"] > 0


def test_a_three_part_label_is_read_and_a_spinweave_label_reads_back_the_same():
    a = pt.parse_assignment("V4CA-V5N-V5H")
    assert a["resn"] == 5 and a["resname"] == "VAL" and a["atoms"] == {"15N": "N", "1H": "H"} and a["dims"][0] == dict(resn=5, resname="VAL", atom="H") and a["dims"][2]["resn"] == 4
    assert pt.parse_assignment("A5N-A5H")["resn"] == 5 and pt.parse_assignment("?-?")["resn"] is None          # the 2D forms are as before


def test_considered_assignments_are_strong_evidence_that_the_data_can_overrule_and_are_checked(project):          # noqa: F811
    proj, truth, mu, names = project
    chosen = [dict(job=j, kind=k) for k, j in names.items()]
    body = dict(sequence=GSGGS_UBQ, first=1, lists=chosen, predictor=dict(type="random-coil"))
    rows = sv.run(proj, body)["result"]["rows"]
    good = [r for r in rows if r["p"] is not None and r["p"] > 0.98 and r["aa"] != "P"][:3]
    a, b, c = good
    d = os.path.join(proj, "11")
    t = pt.load(d)
    peak = lambda r: min(t["peaks"], key=lambda q: ((q["pos"][1]["ppm"] - r["N"]) / 0.3) ** 2 + ((q["pos"][0]["ppm"] - r["H"]) / 0.03) ** 2)           # noqa: E731
    lab = lambda r: "%s%dN-%s%dH" % (r["aa"], r["residue"], r["aa"], r["residue"])                                                                   # noqa: E731
    peak(c)["assignment"] = pt.parse_assignment(lab(c))                                    # right
    peak(a)["assignment"] = pt.parse_assignment(lab(b))                                    # a and b swapped: wrong on purpose
    peak(b)["assignment"] = pt.parse_assignment(lab(a))
    pt.save(d, t)
    res = sv.run(proj, dict(body, options=dict(prior_assignment="consider")))["result"]
    chk = {x["given"] + 1: x for x in res["prior_check"]}
    assert chk[c["residue"]]["status"] == "agree" and chk[c["residue"]]["how"] == "considered"
    assert chk[b["residue"]]["status"] == "conflict" and chk[a["residue"]]["status"] == "conflict"          # the data are strong: they overrule the wrong answers
    assert chk[b["residue"]]["found"] == a["residue"] - 1 and chk[b["residue"]]["p_given"] < 0.5
    fixed = sv.run(proj, dict(body, options=dict(prior_assignment="preserve")))["result"]["prior_check"]
    assert {x["how"] for x in fixed} == {"fixed"} and sum(x["status"] == "agree" for x in fixed) == 3          # fixed: they are kept, the check says so
