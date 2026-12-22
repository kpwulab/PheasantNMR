"""autoNOE: the shift tables it reads, the template structure (hydrogens, distances), the assignment, and the whole run on the ubiquitin lists when they are on this machine."""
import csv
import os

import numpy as np
import pytest

from pheasant_nmr import peaktable as pt
from pheasant_nmr.autoassign import noesy as N, shifts_io as SI, template as T, writeback as wb
from pheasant_nmr.autoassign.model import EXPERIMENTS
from pheasant_nmr.autonoe import service as an

UB = os.path.join(os.environ.get("PHEASANT_UB_LISTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ub_lists")), "sidechains", "")      # ubiquitin peak lists (not in the repository)
NEF = "/path/to/software"
PDB = "/path/to/software"
have = pytest.mark.skipif(not (os.path.isfile(NEF) and os.path.isfile(PDB) and os.path.isdir(UB)), reason="the ubiquitin files of the prototype are not here")
SEQ = "GSGGS" + "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def test_shift_tables_in_the_four_formats_give_the_same_atoms():
    csv_t = "resnum,resname,atom,shift\n2,GLN,N,122.0\n2,GLN,H,8.40\n2,GLN,CB,29.0\n2,GLN,HB2,1.95\n2,GLN,HB3,1.85\n"
    nef = "loop_\n _nef_chemical_shift.chain_code\n _nef_chemical_shift.sequence_code\n _nef_chemical_shift.residue_name\n _nef_chemical_shift.atom_name\n _nef_chemical_shift.value\n _nef_chemical_shift.value_uncertainty\n A 2 GLN N 122.0 0.1\n A 2 GLN H 8.40 0.01\n A 2 GLN CB 29.0 0.1\n A 2 GLN HB2 1.95 0.01\n A 2 GLN HB3 1.85 0.01\nstop_\n"
    star = "loop_\n _Atom_chem_shift.Comp_index_ID\n _Atom_chem_shift.Comp_ID\n _Atom_chem_shift.Atom_ID\n _Atom_chem_shift.Val\n 2 GLN N 122.0\n 2 GLN H 8.40\n 2 GLN CB 29.0\n 2 GLN HB2 1.95\n 2 GLN HB3 1.85\nstop_\n"
    poky = "Group Atom Nuc Shift SDev Assignments\n\n Q2 N 15N 122.0 0.1 1\n Q2 H 1H 8.40 0.01 1\n Q2 CB 13C 29.0 0.1 1\n Q2 HB2 1H 1.95 0.01 1\n Q2 HB3 1H 1.85 0.01 1\n"
    for text in (csv_t, nef, star, poky):
        sh, names, _ = SI.read_shifts(text)
        assert sh[(2, "N")] == 122.0 and sh[(2, "HB3")] == 1.85 and names[2] == "GLN"
    res, warn = SI.to_result(sh, names, "MQ", 1)
    assert not warn and res["rows"][1]["N"] == 122.0 and res["rows"][1]["p"] == 1.0
    sc = [x for x in res["sidechain"]["rows"] if x["carbon"] == "CB"]
    assert [(x["tag"], x["H"]) for x in sc] == [("x", 1.95), ("y", 1.85)] and sc[0]["C"] == 29.0                   # a CH2: the two protons with the carbon
    _, w = SI.to_result(sh, names, "MK", 1)
    assert "residue 2" in w[0]                                                                                    # a residue that is not the one of the sequence is reported
    with pytest.raises(ValueError, match="no chemical shifts"):
        SI.read_shifts("hello")


def test_noe_assignment_picks_the_close_partner_that_has_the_shift_and_counts_the_rest():
    class A:
        N, roots, groups, protons = {}, [], [], {}
    sites = [T.Site(1, "A", "H", "N", np.array([[[0.0, 0, 0]]])), T.Site(2, "A", "H", "N", np.array([[[3.0, 0, 0]]])), T.Site(3, "A", "H", "N", np.array([[[20.0, 0, 0]]])), T.Site(2, "A", "HA", "CA", np.array([[[1.0, 3.0, 0]]]))]
    r6 = T.r6_matrix(sites, cutoff=30.0)
    A.N = {1: (120.0, 1), 2: (121.0, 1), 3: (122.0, 1)}
    A.roots = [(1, 120.0, 8.00, 1.0), (2, 121.0, 8.30, 1.0), (3, 122.0, 7.50, 1.0)]
    A.protons = {2: [("HA", "CA", "", 4.50, 1.0)]}
    M = N.Model(sites, r6, A, {})
    peaks = [dict(id=1, job="a", kind="NOESY", strip=(1, "H"), own=8.0, delta=8.30, height=1.0),       # strip 1, partner at 8.30: the amide proton of residue 2 (3 A away)
             dict(id=2, job="a", kind="NOESY", strip=(1, "H"), own=8.0, delta=8.00, height=1.0),       # the diagonal
             dict(id=3, job="a", kind="NOESY", strip=(1, "H"), own=8.0, delta=6.00, height=1.0),       # no site has this shift: not explained
             dict(id=4, job="a", kind="NOESY", strip=None, own=8.0, delta=8.3, height=1.0),            # no strip
             dict(id=5, job="a", kind="NOESY", strip=(1, "H"), own=8.0, delta=7.50, height=1.0)]       # residue 3 is 20 A away: not a candidate
    out = N.assign(M, peaks)
    st = {p["id"]: p for p in out["peaks"]}
    assert st[1]["state"] == "assigned" and st[1]["candidates"][0]["res"] == 2 and st[1]["candidates"][0]["site"] == "H" and st[1]["p"] > 0.8
    assert st[2]["state"] == "diagonal" and st[4]["state"] == "no strip" and st[3]["state"] == "unexplained" and st[5]["state"] == "unexplained"
    assert out["summary"]["tested"] == 3 and out["summary"]["assigned"] == 1 and out["summary"]["diagonal"] == 1 and out["summary"]["no_strip"] == 1


@have
def test_the_built_hydrogens_agree_with_the_hydrogens_of_the_nmr_model_and_a_structure_without_the_tag_is_placed():
    text = open(PDB).read()
    heavy = "\n".join(l for l in text.splitlines() if not (l.startswith("ATOM") and l[12:16].strip().startswith("H"))) + "\n"
    a, ia = T.build_sites(text, "A", SEQ)
    b, ib = T.build_sites(heavy, "A", SEQ)
    assert ia["hydrogens_in_file"] and not ib["hydrogens_in_file"] and len(a) == len(b) == 358
    d = [np.linalg.norm(x.xyz[0].mean(0) - y.xyz[0].mean(0)) for x, y in zip(a, b)]
    assert max(d) < 0.1                                                                       # the amide H is from the file in one and built in the other
    notag = "\n".join(l for l in heavy.splitlines() if not (l.startswith("ATOM") and l[22:26].strip().isdigit() and int(l[22:26]) <= 5)) + "\n"
    c, ic = T.build_sites(notag, "A", SEQ)
    assert ic["offset"] == 5 and ic["overlap"] == 76 and min(s.res for s in c) == 6 and len(c) < len(b)       # the structure lacks GSGGS: residue 6 is its first
    r = T.r_eff(T.r6_matrix(b))
    idx = {(s.res, s.name): k for k, s in enumerate(b)}
    assert r[idx[(10, "H")], idx[(9, "HA")]] < 2.6 and np.isinf(r[idx[(3, "H")], idx[(66, "H")]])           # HA(i-1)-HN(i) in a strand is about 2.2 A; two far residues have no contact


def _table(pl):
    ax = {"H": "1H", "N": "15N", "CALI": "13C", "HNOE": "1H"}
    t = pt.new_table(dims=[dict(axis=ax[f]) for f in list(EXPERIMENTS[pl.kind])[::-1]])
    for i, (row, h) in enumerate(zip(pl.xyz[:, ::-1], pl.height if pl.height is not None else [None] * len(pl.xyz)), 1):
        t["peaks"].append(pt.new_peak(i, [float(x) for x in row], height=None if h is None else float(h)))
    return t


@have
def test_autonoe_from_a_shift_table_estimates_the_offsets_assigns_and_writes_back(tmp_path):
    from pheasant_nmr.autoassign import io_peaks as IO
    nz = [l for l in IO.read_side_chain_set(UB) if l.kind == "NOESY"][0]
    n13 = []
    for r in list(csv.reader(open(UB + "44-13C-NOESY.csv")))[1:]:
        if r:
            n13.append([float(r[5]), float(r[6]), float(r[7]), float(r[11])])
    from pheasant_nmr.autoassign.model import PeakList
    c13 = PeakList("NOESY13C", "NOESY13C", np.array(n13)[:, :3], np.array(n13)[:, 3])
    for job, pl in (("36", nz), ("45", c13)):
        d = tmp_path / job
        d.mkdir()
        (d / "acqus").write_text("##$PULPROG= <x>\n")
        t = _table(pl)
        t["peaks"][0]["assignment"] = pt.parse_assignment("A1CA-A1N-A1H")                       # an assignment of the person's
        pt.save(str(d), t)
    pdb = open(PDB).read()
    nef = open(NEF).read()                                                                     # the predicted shifts as the table: the assigned shifts of the test
    body = dict(source="table", lists=[dict(job="36", kind="NOESY"), dict(job="45", kind="NOESY13C")], structure=dict(text=pdb, chain="A", name="ub.pdb", source="nmr"), shifts=dict(text=nef), sequence=SEQ, first=1)
    out = an.run(str(tmp_path), body)
    R = out["result"]
    assert R["summary"]["tested"] > 150 and R["summary"]["assigned_pct"] > 50 and set(R["offsets"]) == {"36", "45"}
    assert abs(R["offsets"]["36"]["H"]) < 0.2 and out["inputs"]["structure"]["overlap"] == 81                    # 1H (a prediction is good to 0.2 ppm; the predicted 15N is not: its offset means nothing here)
    assert an.load_result(str(tmp_path))["result"]["summary"]["assigned"] == R["summary"]["assigned"]
    text, mime, fn = an.export(str(tmp_path))
    assert text.splitlines()[0].startswith("job,kind,peak") and fn.endswith(".csv")
    w = an.writeback(str(tmp_path), dict(mode="preserve", min_p=0.5))
    assert w["labelled"] > 50 and w["preserved"] == 2                                          # the person's two assignments stay
    t = pt.load(str(tmp_path / "36"))
    lab = [q["assignment"] for q in t["peaks"] if q["assignment"].get("source") == "autonoe"]
    assert lab and all(a["label"].count("-") == 2 and a["dims"][0]["atom"] == "H" and "alternatives" in a for a in lab)
    assert os.path.isfile(str(tmp_path / "36" / "PheasantNMR" / "before-autonoe" / "peaks.json"))
    with pytest.raises(ValueError, match="template structure"):
        an.run(str(tmp_path), dict(body, structure={}))


def test_a_peak_on_two_overlapping_strips_goes_to_the_strip_that_explains_it():
    """0.6.5: amides 1 and 2 overlap (one strip position). A peak at the shift of the HA of residue 5 (next to amide 2 only) goes to strip 2; a peak at a shift that both strips can
    explain equally stays ambiguous with the other choice in ``alt``; the restraint of an ambiguous peak is the union of both strips and partners."""
    from pheasant_nmr.structure.calc3d import noe as CN

    class A:
        N, roots, groups, protons = {}, [], [], {}
    sites = [T.Site(1, "A", "H", "N", np.array([[[0.0, 0, 0]]])), T.Site(2, "A", "H", "N", np.array([[[30.0, 0, 0]]])),
             T.Site(5, "A", "HA", "CA", np.array([[[32.5, 0, 0]]])),                                    # 2.5 A from amide 2, far from amide 1
             T.Site(7, "A", "HA", "CA", np.array([[[2.5, 0, 0]]])), T.Site(8, "A", "HA", "CA", np.array([[[27.5, 0, 0]]]))]   # one partner each, same shift
    r6 = T.r6_matrix(sites, cutoff=40.0)
    A.N = {1: (120.0, 1), 2: (120.0, 1)}
    A.roots = [(1, 120.0, 8.00, 1.0), (2, 120.0, 8.01, 1.0)]
    A.protons = {5: [("HA", "CA", "", 4.50, 1.0)], 7: [("HA", "CA", "", 3.90, 1.0)], 8: [("HA", "CA", "", 3.90, 1.0)]}
    M = N.Model(sites, r6, A, {})
    peaks = [dict(id=1, job="a", kind="NOESY", strip=(1, "H"), own=8.0, delta=4.50, height=1.0, overlap=[[2, "H"]]),
             dict(id=2, job="a", kind="NOESY", strip=(1, "H"), own=8.0, delta=3.90, height=1.0, overlap=[[2, "H"]])]
    st = {p["id"]: p for p in N.assign(M, peaks)["peaks"]}
    assert st[1]["strip"] == [2, "H"] and st[1]["strip_p"] > 0.8 and st[1]["candidates"][0]["res"] == 5 and "alt" not in st[1]
    assert st[2]["strip_p"] < 0.8 and st[2]["alt"]["res"] in (7, 8) and st[2]["candidates"][0]["res"] in (7, 8) and st[2]["state"] == "assigned"
    S = {(1, "H"): [0], (2, "H"): [1], (5, "HA"): [2], (7, "HA"): [3], (8, "HA"): [4]}
    R, _ = CN.build_restraints(S, [st[2]])
    assert sorted(R[0].a) == [0, 1] and sorted(R[0].b) == [3, 4]


def test_explained_unused_noise():
    """explained (a partner or a diagonal peak) / unused (on a strip without a partner, or on an unassigned HSQC peak) / noise (on no HSQC peak)"""
    import numpy as np
    from pheasant_nmr.autonoe import service as an
    peaks = [dict(job="1", id=i, kind="NOESY", root=xy) for i, xy in enumerate([[120, 8.0], [121, 8.1], [118, 7.5], [130, 9.9], [110, 6.0]])]
    states = ["assigned", "diagonal", "unexplained", "no strip", "no strip"]
    res = dict(peaks=[dict(job="1", id=i, kind="NOESY", state=s) for i, s in enumerate(states)], summary=dict(by_kind=dict(NOESY=dict(peaks=5))))
    an.classify(res, peaks, dict(NOESY=np.array([[130.1, 9.89]])))          # peak 3 sits on an (unassigned) HSQC peak, peak 4 on none
    v = res["summary"]["by_kind"]["NOESY"]
    assert (v["explained"], v["unused"], v["noise"]) == (2, 2, 1)
    an.classify(res, peaks, None)                                           # no HSQC to compare: unused and noise not told apart
    assert res["summary"]["by_kind"]["NOESY"]["noise"] is None and res["summary"]["by_kind"]["NOESY"]["unused"] == 3
