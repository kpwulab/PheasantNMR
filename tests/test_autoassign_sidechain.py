"""Side-chain 13C / 1H assignment (``sidechain13c``): the building blocks, the kinds of the page, and the ubiquitin lists of the prototype when they are on this machine."""
import csv
import os

import numpy as np
import pytest

from pheasant_nmr.autoassign import io_peaks as IO, predictors as PR, service as sv, sidechain13c as S13
from pheasant_nmr.autoassign.backbone import run_backbone

UB = os.path.join(os.environ.get("PHEASANT_UB_LISTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ub_lists")), "")      # ubiquitin peak lists (not in the repository)
S2 = "/path/to/software"
have = pytest.mark.skipif(not (os.path.isdir(UB + "sidechains") and os.path.isfile(S2)), reason="the ubiquitin lists of the prototype are not here")


def test_ch_groups_of_the_residues():
    s = S13.sites_for("GAVF", {1, 2, 3, 4})
    by = {(x["res"], x["heavy"]): len(x["members"]) for x in s}
    assert by[(1, "CA")] == 2 and by[(2, "CB")] == 3 and by[(3, "CG1")] == 3 and by[(3, "CG2")] == 3 and by[(4, "CB")] == 2
    assert (4, "CG") not in by                                                       # ring carbons are not in the aliphatic window
    assert [x["res"] for x in S13.sites_for("GAVF", {2})] == [2, 2]                  # only the residues asked for


def test_the_offset_of_a_list_is_found_from_the_peaks():
    rng = np.random.default_rng(1)
    ref = np.column_stack([rng.uniform(15, 65, 60), rng.uniform(0.8, 4.8, 60)])
    pts = np.vstack([ref[:40] + [-0.12, 0.011], rng.uniform([10, 0.5], [70, 5], (10, 2))])      # 40 on the reference (shifted), 10 junk
    dc, dh, n, sd = S13.align_offset(pts, ref)
    assert abs(dc - 0.12) < 0.03 and abs(dh + 0.011) < 0.004 and n >= 40


def _csv3(path):
    rows = list(csv.reader(open(path)))
    h = rows[0]
    pc = [i for i, x in enumerate(h) if x.startswith("ppm_")]
    hi = h.index("height")
    return np.array([[float(r[pc[0]]), float(r[pc[1]]), float(r[pc[2]]), float(r[hi])] for r in rows[1:] if r])


@pytest.fixture(scope="module")
def ub():
    lists, hnn = IO.read_backbone_set(UB)
    sc = IO.read_side_chain_set(UB + "sidechains")
    seq, mu, sg = PR.from_nef(S2)
    bb = run_backbone(lists, seq, mu, sg, hnn_lists=hnn, sidechain_lists=sc)
    res_root = {j + 1: s for s, (j, p) in bb.decision.items() if p >= 0.9 and seq[j] != "P"}
    _, col, cstrip = S13.prepare_15n(lists, sc, bb.roots)
    hs = np.array([[float(p[1]), float(p[2])] for p in (l.split() for l in open(UB + "sidechains/13CHSqc")) if len(p) >= 4 and p[0] == "?-?"])
    toc, noe = _csv3(UB + "sidechains/42-HCCHTOCSY.csv"), _csv3(UB + "sidechains/44-13C-NOESY.csv")
    prior = S13.load_prior(S2)
    return dict(seq=seq, res_root=res_root, col=col, cstrip=cstrip, hs=hs, toc=toc, noe=noe, prior=prior)


def _go(u, **kw):
    return S13.run(u["seq"], u["res_root"], u["col"], u["cstrip"], u["hs"], u["prior"], u["toc"], u["noe"], **kw)


@have
def test_ubiquitin_side_chains(ub):
    r = _go(ub)
    s = r.summary()
    assert s["assigned"] >= 0.78 * s["atoms"]                               # 0.8 before a prior-only guess now gives up a second HSQC peak of a collapsed CH2 (290 of 365)
    assert abs(r.offsets["HSQC vs C(CO)NH 13C"]) < 0.2                      # the 3D carbon axes sit on the HSQC scale: the offset is found, not assumed
    assert -4 < r.offsets["HSQC vs S2CS 13C"] < -1                          # the lists are about 2.7 ppm low against the DSS scale of the predictor
    assert s["both_supported"] >= 150                                       # C and H of the chosen group found in the residue's own 15N-edited data
    assert s["certain"] >= 80 and s["carbons_certain"] >= 70
    rows = r.rows()
    assert len(rows) == s["atoms"] and all(0 <= x["p"] <= 1 for x in rows if x["p"] is not None)


@have
def test_the_same_input_gives_the_same_side_chain_assignment(ub):
    a, b = _go(ub).rows(), _go(ub).rows()
    assert [(x["C"], x["H"], x["p"]) for x in a] == [(x["C"], x["H"], x["p"]) for x in b]


@have
def test_without_the_15n_data_less_is_supported(ub):
    on, off = _go(ub).summary(), _go(ub, use_15n=False).summary()
    assert off["certain"] <= on["certain"] + 5


def test_the_kinds_of_the_13c_experiments():
    assert sv.guess_kind("2D 13C-HSQC aliphatic", 2) == "HSQC13C"
    assert sv.guess_kind("2D 15N-HSQC", 2) == "HSQC"
    assert sv.guess_kind("3D HCCH-TOCSY", 3) == "HCCHTOCSY"
    assert sv.guess_kind("3D 13C-NOESY-HSQC", 3) == "NOESY13C"
    assert sv.guess_kind("3D 15N-TOCSY-HSQC", 3) == "TOCSY"


@have
def test_run_of_the_service_with_the_13c_lists_keeps_the_side_chain_rows(tmp_path, ub):
    from pheasant_nmr import peaktable as pt
    from pheasant_nmr.autoassign.model import EXPERIMENTS, PeakList
    ax = {"H": "1H", "N": "15N", "CALI": "13C", "CO": "13C", "HALI": "1H", "N1": "15N", "HNOE": "1H"}

    def table(pl):
        fr = list(EXPERIMENTS[pl.kind])[::-1]
        t = pt.new_table(dims=[dict(axis=ax[f]) for f in fr])
        for i, (row, h) in enumerate(zip(pl.xyz[:, ::-1], pl.height if pl.height is not None else [None] * len(pl.xyz)), 1):
            t["peaks"].append(pt.new_peak(i, [float(x) for x in row], height=None if h is None else float(h)))
        return t

    lists, hnn = IO.read_backbone_set(UB)
    sc = IO.read_side_chain_set(UB + "sidechains")
    c13 = [PeakList("HSQC13C", "HSQC13C", ub["hs"], None), PeakList("HCCHTOCSY", "HCCHTOCSY", ub["toc"][:, :3], ub["toc"][:, 3]), PeakList("NOESY13C", "NOESY13C", ub["noe"][:, :3], ub["noe"][:, 3])]
    used, n = [], 10
    for pl in lists + sc + c13:
        d = tmp_path / str(n)
        d.mkdir()
        (d / "acqus").write_text("##$PULPROG= <x>\n")
        pt.save(str(d), table(pl))
        used.append(dict(job=str(n), kind=pl.kind))
        n += 1
    body = dict(sequence=ub["seq"], predictor=dict(type="nef", text=open(S2).read()), lists=used, options={})
    out = sv.run(str(tmp_path), body)
    sd = out["result"]["sidechain"]
    assert sd["summary"]["atoms"] > 300 and sd["summary"]["both_supported"] >= 150
    assert all(k in sd["rows"][0] for k in ("residue", "carbon", "C", "H", "p"))
    sp = out["result"]["spectra"]                                                                       # the offsets of every spectrum
    assert len(sp) == len(used) and all(set(x) >= {"job", "kind", "n_peaks", "offsets", "status"} for x in sp)
    assert all(abs((x["offsets"] or {}).get("CALI", 0.0)) < 1 for x in sp if x["kind"] in ("CcoNH", "HNCA", "CBCANH"))   # the offset against the prediction is NOT in the spectra (one 13C baseline, the data's)
    assert abs(out["result"]["offsets"]["CALI"]) > 1                                                    # ... it is estimated (the ubiquitin lists are ~2.5 ppm off the DSS scale) and reported
    rc = out["result"]["reference_check"]
    assert rc["lacs"]["aliphatic"] and rc["lacs"]["aliphatic"]["offset"] < -1 and "CALI" in rc["lacs"]["suggest"]   # LACS-like check sees the same (measured below expected)
    assert any("13C reference" in w for w in out["result"]["warnings"])
    assert any(x["kind"] == "HCCHTOCSY" and "CALI" in x["offsets"] for x in sp)
    assert sv.load_result(str(tmp_path))["result"]["sidechain"]["summary"] == sd["summary"]          # kept in the project
    with pytest.raises(ValueError, match="13C-HSQC"):                                                  # HCCH-TOCSY without the HSQC
        sv.run(str(tmp_path), dict(body, lists=[u for u in used if u["kind"] != "HSQC13C"]))


def test_cells_and_counts_of_the_overview():
    assert S13.atom_counts("GAP") == [2, 2, 7]                                   # Gly CA: x/y; Ala CA + CB (methyl); Pro CA, CB2, CG2, CD2
    rows = [dict(residue=1, carbon="CA", p=0.9), dict(residue=1, carbon="CA", p=0.7), dict(residue=2, carbon="CB", p=0.5)]
    c = S13.cells("GA", rows)
    assert abs(c[0]["HA"] - 0.8) < 1e-9 and c[1]["CB"] == 0.5 and c[1]["HB"] == 0.5 and c[1]["HA"] is None


@have
def test_pair_probability_and_proline_side_chains(ub):
    r = _go(ub)
    assert all(r.posterior[a] >= r.posterior_group[a] - 1e-12 for a in r.posterior)       # the pair-level probability is never below that of the group
    pro = [x for x in r.rows() if ub["seq"][x["residue"] - 1] == "P" and x["C"] is not None]
    assert pro, "the prolines have side-chain atoms too (their carbons are on the strip of the next residue)"


@have
def test_residue_scores_prolines_included(tmp_path, ub):
    from pheasant_nmr.autoassign import score
    from pheasant_nmr.autoassign.backbone import caveat_regions
    lists, hnn = IO.read_backbone_set(UB)
    sc = IO.read_side_chain_set(UB + "sidechains")
    seq, mu, sg = PR.from_nef(S2)
    bb = run_backbone(lists, seq, mu, sg, hnn_lists=hnn, sidechain_lists=sc)
    rows = bb.rows()
    score.apply(rows, seq)
    assert all(r["basis"] == "backbone" for r in rows)
    nonpro = [r for r in rows if r["aa"] != "P" and r["p"] is not None]
    assert all(r["score"] == r["p"] for r in nonpro)                           # backbone only: the confidence of the backbone
    pro = [r for r in rows if r["aa"] == "P" and r["pa"]]
    assert pro and all(r["score"] > 0 for r in pro)                            # a proline is assigned: not 0.0
    side = dict(rows=_go(ub).rows())
    score.apply(rows, seq, side)
    assert all(r["basis"] == "whole residue" and 0 <= r["score"] <= 1 for r in rows)
    n = score.numbers(rows, __import__("pheasant_nmr.autoassign.backbone", fromlist=["x"]).overall(rows), side)
    assert n["side_completeness_pct"] > 70 and n["noesy_completeness_pct"] is None and n["basis"] == "whole residue"
    assert isinstance(caveat_regions(rows), list)


def test_cch_tocsy_is_a_kind_and_its_columns_follow_the_frames():
    from pheasant_nmr import peaktable as pt
    assert sv.guess_kind("3D CCH-TOCSY", 3) == "CCHTOCSY" and sv.guess_kind("3D HCCH-TOCSY", 3) == "HCCHTOCSY"
    assert "CCHTOCSY" in [k for k, _ in sv.KINDS] and "CCHTOCSY" in sv.CARBON_SIDE
    t = pt.new_table(dims=[dict(axis="1H"), dict(axis="13C"), dict(axis="13C")])           # direct first: H, the attached C, the other C
    t["peaks"].append(pt.new_peak(1, [1.2, 30.0, 40.0], height=1.0))
    pl = sv.table_to_peaklist(t, "CCHTOCSY")
    assert pl.xyz[0].tolist() == [30.0, 40.0, 1.2]                                          # (C attached, C other, H)


@have
def test_cch_tocsy_connectivity_is_used(ub):
    base = _go(ub)
    by_res = {}
    for x in base.rows():
        if x["C"] is not None:
            by_res.setdefault(x["residue"], {})[x["carbon"]] = (x["C"], x["H"])
    cch = []
    for r, d in by_res.items():                                     # a synthetic CCH-TOCSY from the first assignment: diagonal + every other carbon of the residue
        for c1, (C1, H1) in d.items():
            cch.append([C1, C1, H1, 1.0])
            cch += [[C1, C2, H1, 1.0] for c2, (C2, _) in d.items() if c2 != c1]
    cch = np.array(cch)
    cch[:, [0, 1]] += base.offsets["HSQC vs S2CS 13C"]               # the groups of the result are on the scale of the predictor: back to the scale of the lists
    r = _go(ub, cch=cch)
    assert any("CCH-TOCSY" in n for n in r.notes) and abs(r.offsets["CCH-TOCSY C"]) < 0.5
    assert r.summary()["certain"] >= base.summary()["certain"] - 5


def _shifted_inputs(ub, d13_hsqc=0.0, d13_toc=0.0):
    u = dict(ub)
    u["hs"] = ub["hs"] + [d13_hsqc, 0.0]
    for k in ("toc", "noe"):
        a = ub[k].copy()
        a[:, 1] += d13_toc
        u[k] = a
    return u


@have
def test_a_hsqc_that_disagrees_with_all_the_3d_lists_is_moved_onto_them_and_reported(ub):
    r = _go(_shifted_inputs(ub, d13_hsqc=3.0))                       # the HSQC alone is 3 ppm off: the other 13C spectra agree with each other
    assert any("13C-HSQC list" in w for w in r.warnings) and not r.skipped
    assert abs(r.offsets["13C-HSQC C"] + 3.0) < 0.3
    assert r.summary()["certain"] >= 0.8 * _go(ub).summary()["certain"]


@have
def test_a_single_3d_list_far_from_the_hsqc_is_skipped_and_reported(ub):
    u = _shifted_inputs(ub, d13_toc=2.5)                              # HCCH-TOCSY and 13C-NOESY both 2.5 ppm off ...
    u["noe"] = ub["noe"]                                              # ... but the 13C-NOESY is fine: the HCCH-TOCSY is the odd one
    r = _go(u)
    assert "HCCH-TOCSY" in r.skipped and "13C-NOESY" not in r.skipped
    assert any("HCCH-TOCSY was NOT used" in w for w in r.warnings)


@have
def test_too_few_peaks_are_reported(ub):
    u = dict(ub)
    u["hs"] = ub["hs"][:60]                                          # a 13C-HSQC with a fraction of its peaks
    r = _go(u)
    assert any("looks incomplete" in w for w in r.warnings)


def test_typical_shifts_cover_every_ch_atom_of_every_residue_in_the_names_cside_reads():
    from pheasant_nmr.autoassign import cside, typical
    seq = "ACDEFGHIKLMNPQRSTVWY"
    pri = typical.prior(seq)
    atoms = cside.make_atoms(S13.sites_for(seq, set(range(1, 21))), pri, set(range(1, 21)))
    assert len(atoms) == sum(S13.atom_counts(seq))                                   # every atom has a prior, a CH2 as two atoms
    assert pri[(6, "HAx")] == pri[(6, "HAy")] and (1, "HB%") in pri and (18, "HG1%") in pri and (11, "HE%") in pri      # Gly CA x / y, methyls
    assert all(a["muH"] != 2.0 or a["sH"] != 1.0 for a in atoms)                    # no atom falls back to the broad default


@have
def test_side_chains_without_a_structure_use_the_typical_shifts_and_still_assign(ub):
    from pheasant_nmr.autoassign import typical
    u = dict(ub, prior=typical.prior(ub["seq"]))
    r = _go(u)
    s = r.summary()
    assert s["assigned"] >= 0.7 * s["atoms"] and s["certain"] >= 0.15 * s["atoms"]
    assert s["both_supported"] >= 100                                                # the measured C and H of the residue still support the groups


def test_a_structure_without_the_tag_fits_the_sequence_and_only_the_ends_may_differ():
    from pheasant_nmr.autoassign import predictors as P
    seq = "GSGGS" + "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    assert P.place(seq, seq[5:]) == (5, 76) and P.place(seq, seq[:-3]) == (0, 78)                                  # no tag; no C-terminal end
    assert P.place(seq[5:], seq) == (-5, 76) and P.place(seq[5:-2], "KK" + seq[5:-2] + "WW") == (-2, 74)             # a structure with more at the ends than the reference: the extras are dropped
    for bad in (seq[5:20] + "W" + seq[21:], seq[5:30] + seq[33:]):                     # a mismatch inside, a gap inside (a missing loop)
        with pytest.raises(ValueError, match="does not fit"):
            P.place(seq, bad)
    assert P.place(seq, seq[5:25]) == (5, 20)                                            # a fragment is fine when it is identical
    mu, sg = P.random_coil_predictor(seq[5:])
    m2, s2, note = P.fit_to_reference(seq, seq[5:], mu + 1.0, sg)
    assert m2.shape == (81, 3) and abs(m2[10, 0] - (mu[5, 0] + 1.0)) < 1e-9 and abs(m2[0, 0] - P.random_coil_predictor(seq)[0][0, 0]) < 1e-9       # the structure where it has residues, random coil at GSGGS
    assert "76 of 81" in note and "1-5" in note


def _nef_without_the_tag(path):
    import re
    out = []
    for ln in open(path).read().splitlines():
        p = ln.split()
        if len(p) >= 4 and p[0] == "A" and p[1].isdigit() and int(p[1]) <= 5:                  # shift rows: A 3 GLY HA ...
            continue
        if len(p) >= 6 and p[1] == "A" and p[0].isdigit() and p[2].isdigit() and int(p[2]) <= 5 and p[4] in ("start", "middle", "end"):         # sequence rows: 3 A 3 GLY middle . .
            continue
        out.append(ln)
    return "\n".join(out) + "\n"


@have
def test_side_chain_prior_and_backbone_predictor_from_a_nef_that_lacks_the_tag(ub):
    from pheasant_nmr.autoassign import service as sv
    text = _nef_without_the_tag(S2)
    body = dict(predictor=dict(type="nef", text=text))
    mu, sg, name = sv._predictor("/nonexistent", body, ub["seq"])
    assert mu.shape == (81, 3) and "76 of 81" in name and "1-5" in name
    prior, src = sv.side_chain_prior("/nonexistent", body, ub["seq"], 1)
    assert src == "S2CS prediction" and (6, "CB") in prior and (1, "CA") in prior and (81, "CA") in prior         # residue numbers are those of the sequence of the assignment: the structure's first residue is 6
    assert abs(prior[(6, "CA")][0][0] - ub["prior"][(6, "CA")][0][0]) < 1e-9                                          # the same value as with the full NEF at the same residue
