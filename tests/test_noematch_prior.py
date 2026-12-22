"""NOEmatch amide placements as a soft prior of SpinWeave (option noematch_prior, off by default; noematch/prior.py): the label rules, the report, the inputs
check, and the integration in the SpinWeave run on the synthetic ubiquitin project (NOEmatch itself is replaced by fixed labels; the model is not needed here)."""
import csv
import hashlib
import json
import os

import numpy as np
import pytest

from pheasant_nmr import peaktable as pt
from pheasant_nmr.autoassign import service as sv
from pheasant_nmr.autoassign.refdata import GSGGS_UBQ
from pheasant_nmr.noematch import prior as NP

from test_autoassign_service import project                                                    # noqa: F401  (the synthetic ubiquitin project)


def _run_dir(tmp_path, nodes, first_note=""):
    """a NOEmatch run folder: roots (kind, X, H) and an assignment.csv with the given (root, node, p) rows"""
    d = tmp_path / "run"
    d.mkdir()
    roots = np.array([[0, 120.0 + i, 8.0 + 0.1 * i] for i in range(len(nodes))])
    np.savez(d / "case.npz", roots=roots)
    with open(d / "assignment.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["root", "kind", "X", "H", "node", "p", "models_agree"])
        for i, (node, p) in enumerate(nodes):
            w.writerow([i, "amide", roots[i, 1], roots[i, 2], node, p, True])
        w.writerow([len(nodes), "CH", 40.0, 1.0, "3:HA", 0.9, True])                          # a CH placement: never a label
        w.writerow([len(nodes) + 1, "amide", 119.0, 7.0, "", 0.0, True])                      # a root without a placement
    return str(d)


def test_the_first_residue_is_never_a_label_and_numbering_follows_the_construct(tmp_path):
    d = _run_dir(tmp_path, [("1:H", 0.7), ("2:H", 0.6), ("6:H", 0.55)])                        # node keys count from 1 along the sequence
    labs, placements, n_first = NP._read_run(d, first=-4)                                      # a construct that starts at residue -4 (GSGGS tag)
    assert n_first == 1 and [x[2] for x in labs] == [1, 5]                                    # positions from 0; position 0 (the tag Gly) is not a label
    assert [p["residue"] for p in placements] == [-4, -3, 1]                                   # residue numbers = position + first: M1 is position 5
    assert not placements[0]["used"] and placements[1]["used"] and placements[2]["p_noematch"] == 0.55
    assert all(p["p_noematch"] > 0 for p in placements)                                        # the CH and the empty root are not amide placements


def test_a_label_on_a_manual_assignment_is_dropped():
    labs = [(120.0, 8.0, 3), (121.0, 8.2, 4), (122.0, 8.4, 5)]
    manual = [(120.05, 8.005, 9), (130.0, 9.0, 4)]                                              # the first label's root, and the residue of the second
    kept, dropped = NP.without_conflicts(labs, manual)
    assert kept == [(122.0, 8.4, 5)] and dropped == labs[:2]


def test_the_report_keeps_noematch_probability_and_spinweave_confidence_apart():
    pack = dict(info=dict(enabled=True, bonus=5.0), placements=[dict(position=2, N=120.0, H=8.0, p_noematch=0.61), dict(position=3, N=121.0, H=8.2, p_noematch=0.52), dict(position=4, N=122.0, H=8.4, p_noematch=0.9)])
    pc = [dict(given=2, found=2, p=0.95, p_given=0.95, how="considered", status="agree"), dict(given=3, found=5, p=0.7, p_given=0.1, how="considered", status="conflict"),
          dict(given=7, found=7, p=1.0, p_given=1.0, how="fixed", status="agree")]            # the last one is the person's own assignment: not part of the report
    r = NP.report(pack, [(120.0, 8.0, 2), (121.0, 8.2, 3), (122.0, 8.4, 4)], [], pc, first=1)
    assert (r["agreed"], r["conflicting"], r["not_placed"], r["labels_used"]) == (1, 1, 1, 3)
    row = {x["residue"]: x for x in r["rows"]}
    assert row[3]["status"] == "agree" and row[3]["p_noematch"] == 0.61 and row[3]["p_spinweave_placed"] == 0.95
    assert row[4]["status"] == "conflict" and row[4]["placed_residue"] == 6 and row[4]["p_spinweave_given"] == 0.1
    assert row[5]["status"] == "not placed" and row[5]["p_spinweave_given"] is None


def test_the_inputs_are_named_when_missing_and_a_choice_is_asked_when_there_are_two(monkeypatch):
    tabs = [dict(job="10", kind="HSQC13C"), dict(job="33", kind="NOESY"), dict(job="35", kind="NOESY"), dict(job="36", kind="NOESY13C")]
    monkeypatch.setattr(sv, "list_tables", lambda proj: dict(jobs=tabs))
    monkeypatch.setattr(sv, "load_setup", lambda proj: None)
    body = dict(lists=[dict(job="11", kind="HSQC")])
    r = NP.find_inputs("p", body)
    assert r["jobs"]["HSQC13C"] == ["10"] and r["jobs"]["NOESY13C"] == ["36"] and "NOESY" not in r["jobs"]
    assert any("15N-NOESY-HSQC: 2 tables (33, 35)" in m for m in r["missing"])                 # ambiguous: the person decides
    r = NP.find_inputs("p", dict(body, options=dict(noematch_inputs=dict(NOESY="35"))))        # explicit: wins over the project
    assert r["jobs"]["NOESY"] == ["35"] and not r["missing"]
    r = NP.find_inputs("p", dict(lists=[dict(job="11", kind="HSQC"), dict(job="33", kind="NOESY")]))      # a ticked list wins over the project
    assert r["jobs"]["NOESY"] == ["33"] and not r["missing"]
    monkeypatch.setattr(sv, "load_setup", lambda proj: dict(use={"33": True, "35": False}))          # two tables of a kind: the one ticked in the saved setup of the SpinWeave tab
    r = NP.find_inputs("p", body)
    assert r["jobs"]["NOESY"] == ["33"] and not r["missing"]
    monkeypatch.setattr(sv, "load_setup", lambda proj: None)
    monkeypatch.setattr(sv, "list_tables", lambda proj: dict(jobs=[dict(job="10", kind="HSQC13C")]))
    r = NP.find_inputs("p", body)
    assert any("13C-NOESY-HSQC" in m for m in r["missing"]) and any("15N-NOESY-HSQC" in m for m in r["missing"])


def test_check_names_every_missing_part(monkeypatch):
    from pheasant_nmr.noematch import service as NM
    monkeypatch.setattr(sv, "list_tables", lambda proj: dict(jobs=[]))
    monkeypatch.setattr(NM, "models", lambda: [])
    monkeypatch.setattr(NM, "torch_python", lambda refresh=False: dict(ok=False, install="install torch"))
    monkeypatch.setattr(NP, "_openmm_env", lambda: dict(ok=False, install="install openmm"))
    c = NP.check("p", dict(lists=[], predictor=dict(type="random-coil")))
    assert not c["ok"]
    txt = " | ".join(c["missing"])
    for part in ("13C-HSQC", "15N-NOESY-HSQC", "13C-NOESY-HSQC", "structure", "model", "torch", "OpenMM"):
        assert part in txt


def test_the_default_bonus_is_five_and_not_an_option():
    assert NP.bonus() == 5.0 and NP.ROOT_FILTER == "ridge+ridge15"


def _tables_md5(proj):
    return {j: hashlib.md5(open(pt.peaks_path(os.path.join(proj, j)), "rb").read()).hexdigest() for j in sorted(os.listdir(proj)) if os.path.isfile(pt.peaks_path(os.path.join(proj, j)))}


def test_the_prior_in_the_spinweave_run(project, monkeypatch):                                    # noqa: F811
    proj, truth, mu, names = project
    chosen = [dict(job=j, kind=k) for k, j in names.items()]
    body = dict(sequence=GSGGS_UBQ, first=1, lists=chosen, predictor=dict(type="random-coil"))
    off = sv.run(proj, body)["result"]
    assert "noematch_prior" not in off                                                            # off: nothing of it in the result
    good = [r for r in off["rows"] if r["p"] is not None and r["p"] > 0.98 and r["aa"] != "P" and r["residue"] > 1][:4]
    a, b, c, d = good
    pos = lambda r: r["residue"] - 1                                                              # noqa: E731
    labs = [(c["N"], c["H"], pos(c)), (a["N"], a["H"], pos(b)), (b["N"], b["H"], pos(a))]        # c right, a and b swapped: wrong on purpose
    calls = []

    def fake(project_, body_, seq, first, hsqc_job, log=print):
        calls.append(1)
        placements = [dict(position=p, N=n, H=h, p_noematch=0.5, residue=p + first, used=True, why="") for n, h, p in labs]
        return dict(labels=list(labs), placements=placements, info=dict(enabled=True, source="test", model=["test.pt"], root_filter="ridge+ridge15", bonus=NP.bonus(), noematch_seconds=0.0,
                                                                          placements=len(labs), excluded_first_residue=0))
    monkeypatch.setattr(NP, "labels", fake)
    before = _tables_md5(proj)
    on = sv.run(proj, dict(body, options=dict(noematch_prior=True)))["result"]
    n = on["noematch_prior"]
    assert (n["labels_used"], n["agreed"], n["conflicting"]) == (3, 1, 2) and n["not_placed"] == 0     # the spectra overrule the two wrong labels
    assert {x["residue"]: x["status"] for x in n["rows"]}[c["residue"]] == "agree"
    assert _tables_md5(proj) == before                                                            # the peak tables of the project are not touched
    assert on["prior_check"] == [] or all(x["how"] != "considered" for x in on["prior_check"])   # NOEmatch's labels are not shown as the person's own
    assert {r["residue"]: (r["N"], r["H"], r["p"]) for r in on["rows"]} == {r["residue"]: (r["N"], r["H"], r["p"]) for r in off["rows"]}      # same placements: the data are strong
    on2 = sv.run(proj, dict(body, options=dict(noematch_prior=True)))["result"]                   # a second run: the same labels, once (nothing accumulates)
    assert on2["noematch_prior"]["labels_used"] == 3 and len(calls) == 2 and on2["rows"] == on["rows"]
    assert sv.run(proj, body)["result"]["rows"] == off["rows"]                                    # off again: back to the first result


def test_the_persons_own_assignment_wins_over_a_noematch_label(project, monkeypatch):            # noqa: F811
    proj, truth, mu, names = project
    chosen = [dict(job=j, kind=k) for k, j in names.items()]
    body = dict(sequence=GSGGS_UBQ, first=1, lists=chosen, predictor=dict(type="random-coil"))
    rows = sv.run(proj, body)["result"]["rows"]
    a, b = [r for r in rows if r["p"] is not None and r["p"] > 0.98 and r["aa"] != "P" and r["residue"] > 1][:2]
    d = os.path.join(proj, names["HSQC"])
    t = pt.load(d)
    peak = min(t["peaks"], key=lambda q: ((q["pos"][1]["ppm"] - a["N"]) / 0.3) ** 2 + ((q["pos"][0]["ppm"] - a["H"]) / 0.03) ** 2)
    peak["assignment"] = pt.parse_assignment("%s%dN-%s%dH" % (a["aa"], a["residue"], a["aa"], a["residue"]))            # the person's label, right
    pt.save(d, t)
    labs = [(a["N"], a["H"], b["residue"] - 1), (b["N"], b["H"], b["residue"] - 1)]               # one on the person's root (wrong residue), one right (root and residue of b)
    monkeypatch.setattr(NP, "labels", lambda *x, **k: dict(labels=list(labs), placements=[dict(position=p, N=n, H=h, p_noematch=0.5, residue=p + 1, used=True, why="") for n, h, p in labs],
                                                           info=dict(enabled=True, source="test", model=["test.pt"], root_filter="ridge+ridge15", bonus=5.0, noematch_seconds=0.0, placements=2, excluded_first_residue=0)))
    res = sv.run(proj, dict(body, options=dict(noematch_prior=True, prior_assignment="consider")))["result"]
    n = res["noematch_prior"]
    assert (n["dropped_for_manual_assignments"], n["labels_used"]) == (1, 1)                      # the label on the person's root goes; the other (right) label stays
    assert [x["given"] for x in res["prior_check"]] == [a["residue"] - 1] and res["prior_check"][0]["how"] == "considered"      # prior_check = the person's own assignment only


# ---- autoPilot: the same prior, off by default, asked for at the start

def test_autopilot_asks_for_what_the_prior_needs_before_the_picking(tmp_path):
    from pheasant_nmr.autopilot import service as A
    P = str(tmp_path / "proj")
    for j in ("11", "12", "21", "33", "36"):
        os.makedirs(os.path.join(P, j))
    spec = [dict(job="11", kind="HSQC"), dict(job="12", kind="HSQC13C"), dict(job="21", kind="HNCACB"), dict(job="33", kind="NOESY"), dict(job="36", kind="NOESY13C")]
    base = dict(sequence="MQIFVK", first=1, spectra=spec, template=dict(name="t.pdb", text="ATOM"), noematch_prior=True)
    with pytest.raises(ValueError, match="side-chain step"):
        A.start(P, dict(base, level="c"))                                                         # the NOESY tables are picked from level d on
    with pytest.raises(ValueError, match="template structure"):
        A.start(P, dict(base, level="d", template=None))
    with pytest.raises(ValueError, match="15N-NOESY-HSQC"):
        A.start(P, dict(base, level="d", spectra=[s for s in spec if s["kind"] != "NOESY"]))


def test_autopilot_passes_the_option_and_the_picked_tables_to_spinweave(monkeypatch):
    from pheasant_nmr.autopilot import service as A
    from pheasant_nmr.autoassign import service as aas
    seen = []
    monkeypatch.setattr(aas, "run", lambda proj, body: seen.append(body) or dict(result=dict(noematch_prior=dict(labels_used=3, agreed=2, conflicting=1, not_placed=0, bonus=5.0, model=["m.pt"], noematch_seconds=1.0))))
    monkeypatch.setattr(aas, "result_path", lambda proj: "/nonexistent")

    class F:
        st = {}
        copy = "proj"
        logs = []

        def __init__(self, on):
            self.setup = dict(sequence="MQIFVK", first=1, template=dict(name="t.pdb", text="ATOM"), noematch_prior=on)

        def used(self):
            return [dict(job=j, kind=k) for j, k in (("11", "HSQC"), ("12", "HSQC13C"), ("21", "HNCACB"), ("33", "NOESY"), ("36", "NOESY13C"))]

        def save(self, **k):
            pass

        def _backup(self, p):
            pass

        def log(self, m):
            self.logs.append(m)
    for on, side in ((False, True), (True, False), (True, True)):
        seen.clear()
        f = F(on)
        A._Run._spinweave(f, side)
        o = seen[0]["options"]
        assert bool(o.get("noematch_prior")) == (on and side)                                      # off by default; the NOESY tables exist only in the side-chain pass
        if on and side:
            assert o["noematch_inputs"] == dict(HSQC13C=["12"], NOESY=["33"], NOESY13C=["36"]) and f.st["noematch_prior"]["labels_used"] == 3


def test_the_page_has_the_box_off_by_default_with_the_agreed_wording():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pheasant_nmr")
    html = open(os.path.join(here, "phaser.html"), encoding="utf-8").read()
    tip = "Use NOESY-derived resonance assignments as additional evidence during backbone assignment. Recommended for incomplete triple-resonance datasets or crowded spectra."
    for box in ("aaNmPrior", "apNmPrior"):
        i = html.index('id="%s"' % box)
        tag = html[html.rindex("<input", 0, i):html.index(">", i) + 1]
        assert "checked" not in tag                                                              # off by default
        assert tip in html[html.rindex("<label", 0, i):i]
    assert "Use NOEmatch-derived amide priors" in html and "noematch_prior:$('aaNmPrior').checked" in html and "noematch_prior:!!($('apNmPrior')" in html
    assert "/api/autoassign/noematch_check" in open(os.path.join(here, "phaser.py"), encoding="utf-8").read()
