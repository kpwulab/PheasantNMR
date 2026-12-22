"""Pheasant NMR auto assignment (backbone): synthetic data with a known answer, the writers, the command, and the real ubiquitin lists when they are there."""
import csv
import os
import re

import numpy as np
import pytest

from pheasant_nmr import cli, peakio
from pheasant_nmr.autoassign import backbone, io_peaks, outputs, predictors
from pheasant_nmr.autoassign.refdata import GSGGS_UBQ
from pheasant_nmr.autoassign.synth2 import make2

UB = os.environ.get("PHEASANT_AUTOASSIGN_TEST_DATA", "/path/to/software")
UB_LISTS = os.environ.get("PHEASANT_UB_LISTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ub_lists"))      # ubiquitin peak lists (not in the repository)


def _synthetic(seed=0, **kw):
    lists, roots, truth, sh = make2(seed, **kw)
    mu = np.stack([sh["CA"], sh["CB"], sh["CO"]], 1)
    return lists, truth, mu, np.full_like(mu, 1.5)


def test_random_coil_predictor():
    mu, sg = backbone.random_coil_predictor("AGS")
    assert mu.shape == sg.shape == (3, 3) and np.isnan(mu[1, 1]) and mu[0, 0] == pytest.approx(52.5) and (sg > 0).all()
    mu2, _ = backbone.random_coil_predictor("AAA", "HEC")
    assert mu2[0, 0] > mu2[1, 0] and mu2[0, 0] > mu2[2, 0]                                    # helix CA above strand CA


def test_clean_synthetic_set_is_assigned_correctly():
    lists, truth, mu, sg = _synthetic(0)
    res = backbone.run_backbone(lists, GSGGS_UBQ, mu, sg)
    right = sum(1 for s, (j, p) in res.decision.items() if truth.get(s) == j)
    assert len(truth) == 78 and right >= 75 and len(res.decision) <= 81                       # every residue with an HN, nothing placed twice
    assert len({j for j, _ in res.decision.values()}) == len(res.decision)
    certain = [(s, j) for s, (j, p) in res.decision.items() if p >= 0.98]
    assert len(certain) >= 70 and all(truth.get(s) == j for s, j in certain)                   # what it calls certain is right
    assert res.summary()["proline (no HN)"] == 3 and not res.warnings


def test_a_noisy_set_is_still_mostly_right_and_less_sure():
    lists, truth, mu, sg = _synthetic(1, f=0.5, drop=0.10, jit=(0.004, 0.05, 0.05), n_junk=20)
    res = backbone.run_backbone(lists, GSGGS_UBQ, mu, sg)
    certain = [(s, j) for s, (j, p) in res.decision.items() if p >= 0.98]
    assert len(certain) >= 40 and sum(truth.get(s) == j for s, j in certain) >= 0.95 * len(certain)


def test_without_a_cb_experiment_it_says_so_and_still_runs():
    lists, truth, mu, sg = _synthetic(0)
    res = backbone.run_backbone([l for l in lists if l.kind != "CBCANH"], GSGGS_UBQ, mu, sg)
    assert any("CBCANH" in w for w in res.warnings) and len(res.decision) > 0
    with pytest.raises(ValueError, match="HSQC"):
        backbone.run_backbone([l for l in lists if l.kind != "HSQC"], GSGGS_UBQ, mu, sg)


def test_writers(tmp_path):
    lists, truth, mu, sg = _synthetic(0)
    res = backbone.run_backbone(lists, GSGGS_UBQ, mu, sg)
    outputs.write_csv(res, str(tmp_path / "a.csv"), first=1)
    rows = list(csv.DictReader(open(tmp_path / "a.csv")))
    assert len(rows) == 81 and rows[0]["residue"] == "1" and rows[0]["aa"] == "G" and rows[0]["N"] != ""
    assert [r["class"] for r in rows if r["aa"] == "P"] == ["proline (no HN)"] * 3
    n = outputs.write_poky(res, str(tmp_path / "a.list"), first=1, min_p=0.5)
    text = open(tmp_path / "a.list").read()
    assert text.splitlines()[0].split()[:3] == ["Assignment", "w1", "w2"] and n >= 70 and re.search(r"^\s+G1N-H\s", text, re.M)
    t = outputs.to_peak_table(res, first=10, min_p=0.98)                                      # the numbering can start anywhere
    assert t["dims"][0]["axis"] == "1H" and t["peaks"][0]["assignment"]["resn"] == 10 and "autoassign p=" in t["peaks"][0]["notes"]
    back, _, _ = peakio.read(open(tmp_path / "a.list").read(), "poky", [dict(axis="1H"), dict(axis="15N")])
    assert len(back["peaks"]) == n
    outputs.write_json(res, str(tmp_path / "a.json"), dict(x=1))
    assert os.path.getsize(tmp_path / "a.json") > 50


def test_sequence_argument(tmp_path):
    assert cli._read_sequence("mqif\nvkt") == "MQIFVKT"
    f = tmp_path / "s.fa"
    f.write_text(">one\nMQIF\nVK*\n>two\nGG\n")
    assert cli._read_sequence(str(f)) == "MQIFVK"
    with pytest.raises(SystemExit):
        cli._read_sequence("MQXB")
    predictors.check_sequence("MQI", "MQI")
    with pytest.raises(ValueError, match="differ"):
        predictors.check_sequence("MQI", "MQV")
    with pytest.raises(ValueError, match="residues"):
        predictors.check_sequence("MQI", "MQ")


def test_matplotlib_is_not_needed_to_import():
    import importlib
    import sys
    saved = {k: v for k, v in sys.modules.items() if k.startswith("matplotlib")}
    for k in saved:
        sys.modules[k] = None                                                              # a blocked import raises ImportError
    try:
        for m in ("backbone", "outputs", "predictors", "report", "io_peaks"):
            importlib.reload(importlib.import_module("pheasant_nmr.autoassign." + m))
    finally:
        sys.modules.update(saved)


# ---------------------------------------------------------------------------------------------------------------- the real lists (ubiquitin, exported by Pheasant NMR)
def _truth(roots, path, tag=5, fold=59.9):
    """The assigned HSQC of the same protein on another spectrometer, put on these roots by one global shift of N and H (the numbering of the 81-residue sequence has the GSGGS tag: +5);
    the residue with the N at 73 ppm is folded in this HSQC."""
    from scipy.optimize import linear_sum_assignment
    ref = []
    for ln in open(path):
        p = ln.split()
        m = re.fullmatch(r"([A-Z])(\d+)N-H", p[0]) if p and not p[0].startswith("Assignment") else None
        if m:
            n = float(p[1])
            ref.append((int(m.group(2)) + tag, n + fold - 29.01 if n < 90 else n, float(p[2])))
    R = np.array(ref)
    best = (-1, 0.0, 0.0)
    for dN in np.arange(-1.5, 1.5001, 0.02):
        for dH in np.arange(-0.15, 0.1501, 0.004):
            d = ((roots[:, None, 0] - R[None, :, 1] - dN) / 0.1) ** 2 + ((roots[:, None, 1] - R[None, :, 2] - dH) / 0.01) ** 2
            n = int((d.min(1) < 1.0).sum())
            if n > best[0]:
                best = (n, dN, dH)
    _, dN, dH = best
    d = ((roots[:, None, 0] - R[None, :, 1] - dN) / 0.12) ** 2 + ((roots[:, None, 1] - R[None, :, 2] - dH) / 0.012) ** 2
    d = np.where(d < 4.0, d, 1e6)
    r, c = linear_sum_assignment(d)
    return {int(a): int(R[b, 0]) for a, b in zip(r, c) if d[a, b] < 1e5}


@pytest.mark.skipif(not os.path.isdir(UB_LISTS), reason="the ubiquitin peak lists are not here (PHEASANT_AUTOASSIGN_TEST_DATA)")
def test_ubiquitin_lists_exported_by_pheasant():
    folder = UB_LISTS
    lists, hnn_lists = io_peaks.read_backbone_set(folder)
    assert [l.kind for l in lists][:1] == ["HSQC"] and len(hnn_lists) == 2 and len(lists[0]) == 106
    truth = _truth(backbone.dedupe_roots(lists[0].xyz.copy())[0], os.path.join(folder, "dataset-A1-hsqc.list"))
    res = backbone.run_backbone(lists, GSGGS_UBQ, hnn_lists=hnn_lists)                      # random coil only
    certain = [(s, j) for s, (j, p) in res.decision.items() if p >= 0.98 and s in truth]
    assert len(certain) >= 45 and sum(truth[s] == j + 1 for s, j in certain) >= 0.93 * len(certain)
    nef = os.path.join(UB, "ub-S2SC", "s2cs_Ub-pH6.3-ensemble-chainA-2025-0122_chainA.nef")
    if os.path.isfile(nef):                                                                   # with the S2CS shifts of the structure it is surer
        seq, mu, sg = predictors.from_nef(nef)
        predictors.check_sequence(GSGGS_UBQ, seq)
        res2 = backbone.run_backbone(lists, seq, mu, sg, hnn_lists=hnn_lists)
        c2 = [(s, j) for s, (j, p) in res2.decision.items() if p >= 0.98 and s in truth]
        assert len(c2) >= 60 and sum(truth[s] == j + 1 for s, j in c2) >= 0.93 * len(c2) and res2.summary()["certain (>=98%)"] > res.summary()["certain (>=98%)"]


def test_a_result_does_not_depend_on_what_was_run_before():
    """the prototype left the evidence kernel of the previous run in a module variable, which changed the 13C offset search of the next run"""
    lists, truth, mu, sg = _synthetic(0, offsets={"HNCA": {"N": 0.3, "H": -0.02, "CALI": 0.6}, "HNCO": {"N": -0.3, "H": 0.02, "CO": 0.9}})
    sig = lambda r: ({k: (v[0], round(v[1], 6)) for k, v in r.decision.items()}, r.offsets)
    a = backbone.run_backbone(lists, GSGGS_UBQ, mu, sg)
    backbone.run_backbone(_synthetic(1, f=0.5, n_junk=20)[0], GSGGS_UBQ, mu, sg)                 # something else in between
    assert sig(backbone.run_backbone(lists, GSGGS_UBQ, mu, sg)) == sig(a)
    assert backbone.ev.KSIG_CH == {"CA": 0.25, "CB": 0.25, "CO": 0.25}                           # and the module is left as it was found


def test_side_chain_file_names():
    k = io_peaks.side_chain_kind
    assert [k(x) for x in ("27-CCONH.csv", "29-N15-TOCSY.csv", "30-HBHACONH.csv", "36-N15-NOESY.csv", "63-H(CCO)NH.csv")] == ["CcoNH", "TOCSY", "HBHAcoNH", "NOESY", "HcoNH"]
    assert k("44-13C-NOESY.csv") is None and k("42-HCCHTOCSY.csv") is None and k("13CHSqc") is None


@pytest.mark.skipif(not os.path.isdir(os.path.join(UB_LISTS, "sidechains")), reason="the ubiquitin side-chain lists are not here")
def test_side_chain_experiments_make_the_ubiquitin_assignment_surer():
    folder = UB_LISTS
    lists, hnn_lists = io_peaks.read_backbone_set(folder)
    sc = io_peaks.read_side_chain_set(os.path.join(folder, "sidechains"))
    assert {l.kind for l in sc} == {"CcoNH", "TOCSY", "HBHAcoNH", "HcoNH", "NOESY"}
    r0 = backbone.run_backbone(lists, GSGGS_UBQ, hnn_lists=hnn_lists)
    r1 = backbone.run_backbone(lists, GSGGS_UBQ, hnn_lists=hnn_lists, sidechain_lists=[l for l in sc if l.kind != "NOESY"])
    truth = _truth(backbone.dedupe_roots(lists[0].xyz.copy())[0], os.path.join(folder, "dataset-A1-hsqc.list"))
    c1 = [(s, j) for s, (j, p) in r1.decision.items() if p >= 0.98 and s in truth]
    assert r1.summary()["certain (>=98%)"] > r0.summary()["certain (>=98%)"] and len(c1) >= 55 and sum(truth[s] == j + 1 for s, j in c1) >= 0.93 * len(c1)
    r2 = backbone.run_backbone(lists, GSGGS_UBQ, hnn_lists=hnn_lists, unfold_hnn=True)               # unfolding the HNN gives the same on this data
    at = lambda r: {v[0]: (round(float(r.roots[k, 0]), 2), round(float(r.roots[k, 1]), 3)) for k, v in r.decision.items() if v[1] >= 0.5}   # residue -> root position (root numbers may differ);
    # p >= 0.5 since the decoding parks the roots it cannot place at p ~ 0, and where they park changed with the first-residue rule (one junk root, p 0.0)
    assert at(r2) == at(r0) and any("added as roots" in w for w in r2.warnings)


@pytest.mark.skipif(not os.path.isdir(UB_LISTS), reason="the ubiquitin lists are not here")
def test_two_residues_on_exactly_one_amide_position():
    """one HSQC peak can hold two residues that no 3D separates. Simulated on ubiquitin: the HSQC peak of E51 is removed and the 3D peaks of its strips are moved exactly onto
    the amide of Y59; the root is taken twice and both residues are placed on it; the K11 root of this set (an HN(CO)CA that also shows the CA(i)) is not split."""
    import copy
    folder = UB_LISTS
    lists, hnn_lists = io_peaks.read_backbone_set(folder)
    r0 = backbone.run_backbone(lists, GSGGS_UBQ, hnn_lists=hnn_lists)
    assert r0.twins == {}
    truth = _truth(backbone.dedupe_roots(lists[0].xyz.copy())[0], os.path.join(folder, "dataset-A1-hsqc.list"))
    root_of = {truth[s]: s for s, (j, p) in r0.decision.items() if s in truth and truth[s] == j + 1}
    a, b = root_of[59 + 5], root_of[51 + 5]
    Ra, Rb = r0.roots[a], r0.roots[b]
    L = []
    cal = backbone.calibrate(list(lists))
    for pl, pc in zip(lists, cal.apply(list(lists))):                          # the strips are chosen on the calibrated positions, the raw ones are moved
        pl = copy.deepcopy(pl)
        nh = pc.nh() if pl.kind != "HSQC" else pl.nh()
        if pl.kind == "HSQC":
            keep = np.hypot((nh[:, 0] - Rb[0]) / 0.15, (nh[:, 1] - Rb[1]) / 0.006) > 1.0
            pl.xyz, pl.height = pl.xyz[keep], (None if pl.height is None else pl.height[keep])
        else:
            d = ((nh[:, None, 0] - r0.roots[None, :, 0]) / 0.6) ** 2 + ((nh[:, None, 1] - r0.roots[None, :, 1]) / 0.02) ** 2
            mv = (np.argmin(d, 1) == b) & (d[:, b] <= 1.0)
            pl.xyz[mv, pl.axis("N")] += Ra[0] - Rb[0]
            pl.xyz[mv, pl.axis("H")] += Ra[1] - Rb[1]
        L.append(pl)
    r1 = backbone.run_backbone(L, GSGGS_UBQ, hnn_lists=hnn_lists)
    assert len(r1.twins) == 2 and any("hold two residues" in w for w in r1.warnings)
    on = sorted(j + 1 - 5 for s, (j, p) in r1.decision.items() if np.allclose(r1.roots[s], Ra, atol=0.05))
    assert on == [51, 59], on


def test_first_residue_is_added_after_the_search():
    """residue 1 is left out of the search and given a left-over root afterwards; a real amide there is still found"""
    lists, truth, mu, sg = _synthetic(0)
    res = backbone.run_backbone(lists, GSGGS_UBQ, mu, sg)
    s0 = [s for s, j in truth.items() if j == 0][0]
    assert res.decision[s0][0] == 0 and res.decision[s0][1] >= backbone.FIRST_MIN_P
    keep = [l for l in lists]
    # remove the amide of residue 1 from every list: residue 1 must stay empty instead of taking another peak
    import copy
    lists2 = []
    for l in keep:
        l2 = copy.deepcopy(l)
        x = l2.xyz
        r0 = res.roots[s0]
        if "N" in l2.frames and "H" in l2.frames:
            far = ~((abs(x[:, l2.axis("N")] - r0[0]) < 0.05) & (abs(x[:, l2.axis("H")] - r0[1]) < 0.005))
            l2.xyz = x[far]
            if l2.height is not None:
                l2.height = l2.height[far]
        lists2.append(l2)
    res2 = backbone.run_backbone(lists2, GSGGS_UBQ, mu, sg)
    assert 0 not in {j for j, p in res2.decision.values() if p >= backbone.FIRST_MIN_P}
