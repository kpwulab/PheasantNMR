"""autoPilot (docs/AUTOPILOT.md): the pure parts (tag, expected amides, the needed groups, the HSQC gate) and, on the lab data (skipped without it), the pre-analysis
and a level-b run on a symbolic-link copy of ICV68 (nothing written outside its own folder)."""
import os

import pytest

from pheasant_nmr.autopilot import service as A


def test_tag_and_expected_amides():
    assert A._tag_set("1-4", 1, 81) == {1, 2, 3, 4}
    assert A._tag_set("-2..0, 7", -2, 10) == {-2, -1, 0, 7}
    assert A._tag_set("", 1, 10) == set()
    # GSGN|EKP: no tag -> residues 2..7 minus Pro = 5 backbone amides, + 2 for the Asn NH2
    assert A._expected_amides("GSGNEKP", 1, "") == 5 + 2
    assert A._expected_amides("GSGNEKP", 1, "1-4") == 2           # E, K; the Asn is in the tag


def test_needed_groups_follow_the_level():
    assert A._needed_group("b", "HSQC") is None                  # picking only: nothing later needs a spectrum
    assert A._needed_group("c", "HSQC")[0] == "HSQC"
    assert A._needed_group("c", "HSQC13C") is None
    assert A._needed_group("d", "HCCHTOCSY")[0] == "side-chain spectra"
    assert A._needed_group("d", "NOESY") is None
    assert A._needed_group("e", "NOESY13C")[0] == "NOESY"


def test_gates_are_marked_trial_values():
    assert A.GATES["backbone"] == 85.0 and A.GATES["side"] == 60.0 and A.GATES["precision"] == 3.0      # side: 60 % with one retry
    assert A.GATES["hsqc_hold"][0] == 0.7 and A.GATES["hsqc_hold"][1] is None      # too many amides only warns
    assert A.STRUCTURE_PS == 200


ICV68 = "/path/to/lab-data"


@pytest.mark.skipif(not os.path.isdir(ICV68), reason="lab data not here")
def test_preanalysis_finds_duplicates_and_caps_without_template(tmp_path):
    P = str(tmp_path / "proj")
    os.makedirs(P)
    for j in ("10", "11", "25", "31", "32"):
        os.symlink(os.path.join(ICV68, j), os.path.join(P, j))
    setup = dict(sequence="GSGNEKITIKVRNEKGEAF", first=1, tag="", template=None, level="f",
                 spectra=[dict(job="11", kind="HSQC", process="existing", peaks="auto"), dict(job="25", kind="HNCA", process="existing", peaks="auto"),
                          dict(job="10", kind="HSQC", process="existing", peaks="auto"),
                          dict(job="31", kind="HNCANNH", process="existing", peaks="auto"), dict(job="32", kind="HNCANNH", process="existing", peaks="auto")])
    pa = A.preanalysis(P, setup)
    assert setup["level"] == "c"                                  # no template: stop after the backbone
    texts = " | ".join(f["text"] for f in pa["findings"])
    assert "nuclei" in texts                                       # job 10 (13C) set to the 15N-HSQC type
    assert not any(g["kind"] == "HNCANNH" for g in pa["groups"])  # two HNN tables are allowed


def test_kind_from_pulse_program():
    from pheasant_nmr.autoassign.service import kind_from_pulprog as K
    assert K("hncagpwg3d", ["15N", "13C"]) == "HNCA" and K("hncogpwg3d", ["15N", "13C"]) == "HNCO"
    assert K("hncocagpwg3d", ["15N", "13C"]) == "HNcoCA" and K("hncacogpwg3d", ["15N", "13C"]) == "HNcaCO"
    assert K("hncacbgpwg3d", ["15N", "13C"]) == "CBCANH" and K("cbcaconhgpwg3d", ["15N", "13C"]) == "CBCAcoNH"
    assert K("hccconhgpwg3d3", ["15N", "13C"]) == "CcoNH" and K("hccconhgp3d2", ["15N", "1H"]) == "HcoNH"
    assert K("hcchdigp3d", ["13C", "1H"]) == "HCCHTOCSY" and K("hcchdigp3d2", ["13C", "13C"]) == "CCHTOCSY"
    assert K("noesyhsqcfpf3gpsi3d", ["15N", "1H"]) == "NOESY" and K("noesyhsqcetgpsi3d", ["13C", "1H"]) == "NOESY13C"
    assert K("hsqcetfpf3gpsi", ["15N"]) == "HSQC" and K("hsqcetgpsi", ["13C"]) == "HSQC13C" and K("hncannhgpwg3d.kpw", ["15N", "15N"]) == "HNCANNH"
    assert K("hsqct1etf3gpsi", ["15N", ""]) is None                       # a relaxation series is not an assignment list


def test_hcch_cosy_is_not_a_tocsy():
    from pheasant_nmr.autoassign.service import kind_from_pulprog as K
    assert K("hcchcogp3d", ["13C", "1H"]) == "HCCHCOSY"                   # HCCH-COSY: its own kind, not an HCCH-TOCSY
    assert K("hcchdigp3d", ["13C", "1H"]) == "HCCHTOCSY"


def test_a_4d_is_not_typed_as_a_3d_noesy():
    from pheasant_nmr.autoassign.service import kind_from_pulprog as K
    assert K("noesyhsqcfpf3gpsi3d", ["15N", "1H"]) == "NOESY"
    assert K("hsqcnoesyhsqcgp4d", ["15N", "1H", "15N"]) is None            # 4D NN NOESY: the 4D kinds decide


def test_every_method_the_run_calls_exists():
    import inspect, re as _re
    src = inspect.getsource(A._Run)
    called = set(_re.findall(r"self\.(_?[a-z][a-z0-9_]*)\(", src))
    missing = [m for m in called if not hasattr(A._Run, m)]
    assert not missing, missing                                           # _backup was lost in an edit and a run failed at picking


def test_align_isolated_crowded():
    """a crowded list where the grid count has maxima on both sides of the true offset; the isolated peaks give the true one (ICV84 HNCACB +0.36 -> +0.27)"""
    import numpy as np
    from pheasant_nmr.autoassign.sidechain13c import align_isolated, align_offset
    rng = np.random.default_rng(1)
    crowd = np.c_[rng.uniform(115, 125, 220), rng.uniform(7.8, 8.6, 220)]
    lone = np.c_[np.linspace(104, 132, 30), np.r_[np.linspace(6.6, 7.4, 15), np.linspace(9.0, 10.0, 15)]]
    roots = np.r_[crowd, lone]
    true = np.array([0.27, 0.0012])
    keep = rng.random(len(roots)) < 0.8
    ref = roots[keep] + true + rng.normal(0, [0.03, 0.002], (int(keep.sum()), 2))
    r = align_isolated(roots, ref, tol=(0.3, 0.02), span=(1.5, 0.1))
    assert r["how"] == "isolated" and abs(r["dc"] - true[0]) < 0.03 and abs(r["dh"] - true[1]) < 0.002
    dc, dh, n, _ = align_offset(roots, ref, tol=(0.3, 0.02), span=(1.5, 0.1), step=(0.05, 0.005))
    assert abs(dc - true[0]) < 0.03


def test_parallel_plan_half_for_ist():
    """at most half of the cores run spectra (one core each), the rest is the IST pool"""
    from pheasant_nmr.autopilot import service as S
    from pheasant_nmr.parallel import max_workers
    n = max_workers()
    npar, ist, note = S._parallel_plan(40, 40, n)
    assert npar == max(1, n // 2) and ist == max(1, n - npar) and "half" in note
    assert S._parallel_plan(3, 8, n)[0] == min(3, max(1, n // 2))


def test_autopick_sign_and_root_decoys():
    """autopick.py: the contrast by decoys. Sign decoys: noise maxima of both signs, real peaks of one sign with high contrast; root decoys: real peaks on
    the HSQC roots, noise anywhere"""
    import numpy as np
    from pheasant_nmr import autopick as AP
    rng = np.random.default_rng(3)
    noise_h = rng.normal(0, 1, 4000); noise_c = np.exp(rng.normal(np.log(8), 0.6, 4000))
    real_h = np.abs(rng.normal(50, 10, 150)); real_c = np.exp(rng.normal(np.log(200), 0.4, 150))
    r = AP.sign_decoy(np.r_[noise_h, real_h], np.r_[noise_c, real_c])
    assert r and r["sign"] == 1 and 20 < r["contrast"] < 150 and 120 <= r["n"] <= 170

    class Ax:
        def __init__(self, label, dppm): self.label, self.dppm = label, dppm
    axes = [Ax("13C", 0.3), Ax("15N", 0.25), Ax("1H", 0.005)]
    roots = np.c_[rng.uniform(105, 130, 80), rng.uniform(7, 9.5, 80)]
    k = rng.integers(0, 80, 300)
    real = np.c_[rng.uniform(40, 70, 300), roots[k, 0] + 0.27, roots[k, 1] + 0.001]
    junk = np.c_[rng.uniform(40, 70, 6000), rng.uniform(104, 131, 6000), rng.uniform(6.9, 9.6, 6000)]
    cand = dict(pos=np.r_[real, junk], con=np.r_[np.exp(rng.normal(np.log(150), 0.4, 300)), np.exp(rng.normal(np.log(8), 0.7, 6000))], height=np.ones(6300), snr=np.full(6300, 10.0))
    d = AP.root_decoy(cand, roots, "HNCA", axes)
    assert d and abs(d["offset"][0] - 0.27) < 0.06 and d["n_on"] >= 250 and d["n"] - d["n_on"] < 100 and d["p"][:300].mean() > 0.9


def test_template_chain_by_sequence(tmp_path):
    """a template of several chains - the chain that matches the project sequence is used, extracted to a file of its own"""
    from pheasant_nmr import projects as PR
    from pheasant_nmr.autoassign import template as T

    def chain(cid, seq3, x0):
        out = []
        for i, rn in enumerate(seq3):
            for an, dx in (("N", 0.0), ("CA", 1.2), ("C", 2.4)):
                out.append("ATOM  %5d  %-3s %3s %s%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s\n" % (len(out) + 1, an, rn, cid, i + 1, x0 + 3.8 * i + dx, 0.0, 0.0, an[0]))
        return out
    lys = ["MET", "LYS", "LYS", "ALA", "GLY", "LEU", "VAL", "SER"]
    other = ["TRP", "TRP", "PRO", "HIS", "HIS", "TYR"]
    text = "".join(chain("A", other, 0.0) + ["TER\n"] + chain("B", lys, 50.0) + ["TER\n", "END\n"])
    assert [c for c, _ in T.chain_sequences(text)] == ["A", "B"]
    ch = PR.chain_choice(text, "MKKAGLVS")
    assert ch["chain"] == "B" and ch["how"] == "sequence"
    one = T.chain_text(text, "B")
    assert [c for c, _ in T.chain_sequences(one)] == ["B"]
    (tmp_path / "PheasantNMR").mkdir()
    (tmp_path / "t.pdb").write_text(text)
    PR.set_settings(str(tmp_path), sequence="MKKAGLVS", template=None)
    import json
    d = json.load(open(tmp_path / "PheasantNMR" / "project-settings.json")); d["template"] = "t.pdb"
    json.dump(d, open(tmp_path / "PheasantNMR" / "project-settings.json", "w"))
    t = PR.template_text(str(tmp_path))
    assert t["chain"] == "B" and t["name"] == "t_chainB.pdb" and (tmp_path / "t_chainB.pdb").exists()
    assert PR.chain_choice(text, "MKKAGLVS", "A")["chain"] == "A"


def test_recheck_cnnshift_atypical_residue():
    """recheck.py (R4-pH3 E51): a CNNShift-atypical residue takes the only alternative that fits its -6..+6 neighbours; two fitting -> unresolved"""
    from pheasant_nmr.autoassign import recheck as RK
    seq = "KVLEDDKAVLEDK"
    rows = [dict(residue=i + 1, aa=a, CA=RK.RC[a][0] - 0.5, CB=None) for i, a in enumerate(seq)]
    rows[4].update(CA=30.7, alts=dict(CA=[55.7, 30.7]), stats=dict(CA=dict(mean=30.7, sd=0.05, n=2)))   # D5: its CA is a CB value, the true CA among the alternatives
    rec = RK.recheck(rows, {5: "very strongly atypical"})[0]
    assert rec["status"] == "changed" and abs(rows[4]["CA"] - 55.7) < 1e-6 and "CA" not in rows[4]["stats"]
    rows[6].update(CA=56.0, alts=dict(CA=[56.0, 55.0]))                 # K7: both candidates fit -> no solution, nothing changes
    rec = RK.recheck(rows, {7: "strongly atypical"})[0]
    assert rec["status"] == "unresolved" and rows[6]["CA"] == 56.0
    assert RK.recheck(rows, {9: "x"})[0]["status"] == "no alternatives"


def test_recheck_side_chain_rules():
    """recheck.py, CA and CB found: side-chain spectra agree -> kept; they agree on another CB and the backbone CB has none -> the final call takes it;
    nothing supports the values and nothing passes -> dropped"""
    from pheasant_nmr.autoassign import recheck as RK
    seq = "KVLEDDKAVLEDK"
    def mk():
        return [dict(residue=i + 1, aa=a, CA=RK.RC[a][0] - 0.5, CB=(RK.RC[a][1] + 0.5) if RK.RC[a][1] else None) for i, a in enumerate(seq)]
    rows = mk()
    side = [dict(residue=5, carbon="CA", C=rows[4]["CA"], evidence=["cconh", "hcch"]), dict(residue=5, carbon="CB", C=rows[4]["CB"], evidence=["cch"])]
    assert RK.recheck(rows, {5: "strongly atypical"}, side)[0]["status"] == "kept"
    rows = mk(); true_cb = rows[4]["CB"]; rows[4]["CB"] = 25.0                # D5: a wrong CB; C(CO)NH + HCCH + CCH agree on the true one
    side = [dict(residue=5, carbon="CA", C=rows[4]["CA"], evidence=[]), dict(residue=5, carbon="CB", C=true_cb, evidence=["cconh", "hcch", "cch"])]
    rec = RK.recheck(rows, {5: "strongly atypical"}, side)[0]
    assert rec["status"] == "changed" and abs(rows[4]["CB"] - true_cb) < 1e-6
    rows = mk(); rows[4].update(CA=80.0, CB=10.0)                            # nonsense values, no side-chain support at all
    rec = RK.recheck(rows, {5: "very strongly atypical"}, [])[0]
    assert rec["status"] == "dropped" and rows[4]["CA"] is None and rows[4]["CB"] is None
    rows = mk(); ca = rows[4]["CA"]; rows[4]["CB"] = 59.5                      # a good CA with a wrong CB (ubiquitin E24 of an old run): only the CB goes
    rec = RK.recheck(rows, {5: "outside the range of the residue type"}, [])[0]
    assert rec["status"] == "CB dropped" and rows[4]["CA"] == ca and rows[4]["CB"] is None


def test_crossfill_cb_from_side_chain_spectra():
    """crossfill.py: a backbone row with a CA and no CB takes the side-chain CB that the TOCSY / C(CO)NH spectra show; one spectrum -> low pa"""
    from pheasant_nmr.autoassign import crossfill as CF
    rows = [dict(residue=1, aa="E", CA=55.7, CB=None, pa={"CA": 1.0}), dict(residue=2, aa="G", CA=45.1, CB=None, pa={}), dict(residue=3, aa="K", CA=56.0, CB=None, pa={})]
    side = [dict(residue=1, carbon="CB", C=30.6, evidence=["cconh", "hcch", "cch"], pa=0.99), dict(residue=2, carbon="CB", C=30.0, evidence=["cch"], pa=0.9),
            dict(residue=3, carbon="CB", C=33.0, evidence=["hcch"], pa=1.0)]
    out = CF.fill(rows, side)
    assert rows[0]["CB"] == 30.6 and rows[0]["support"]["CB"]["n"] == 3 and rows[0]["pa"]["CB"] == 0.99
    assert rows[1]["CB"] is None                                         # glycine: no CB
    assert rows[2]["CB"] == 33.0 and abs(rows[2]["pa"]["CB"] - 0.6) < 1e-9 and len(out) == 2


def test_links_hnn_and_carbons():
    """links.py: a link seen in the HNN strips is confirmed; one with no HNN partner and no carbon i-1 support is flagged"""
    import numpy as np
    from pheasant_nmr.autoassign import links as LK
    from pheasant_nmr.autoassign.model import PeakList
    roots = np.array([[120.0, 8.0], [118.0, 8.3], [125.0, 7.6]])
    xyz = np.array([[118.0, 120.0, 8.0], [120.0, 118.0, 8.3]])             # (origin N, detected N, H): 1 <-> 2 seen, 2 - 3 not
    pl = PeakList(name="hnn", kind="HNCANNH", xyz=xyz)
    rows = [dict(residue=1, aa="A", root=0, support={"CA": dict(n=2, lists=["HNCA", "HNcoCA (i-1)"])}), dict(residue=2, aa="K", root=1, support={}), dict(residue=3, aa="E", root=2, support={})]
    rep = LK.check(rows, roots, [pl])
    assert rep["links"][0]["hnn"] == "confirmed" and not rep["links"][0]["flag"]
    assert rep["links"][1]["flag"] and rep["summary"]["flagged"] == 1


def test_crossfill_protons_ha():
    from pheasant_nmr.autoassign import crossfill as CF
    rows = [dict(residue=1, aa="E", pa={}), dict(residue=2, aa="G", pa={})]
    side = [dict(residue=1, carbon="CA", H=4.30, status="hn", evidence=["hown", "hprev"], pa=0.95),
            dict(residue=2, carbon="CA", tag="x", H=3.95, status="hn", evidence=["hprev"], pa=1.0), dict(residue=2, carbon="CA", tag="y", H=3.80, status="tocsy", evidence=["hcch"], pa=1.0)]
    assert CF.protons(rows, side) == 3
    assert rows[0]["HA"] == 4.30 and rows[0]["support"]["HA"]["n"] == 2 and rows[1]["HA2"] == 3.95 and rows[1]["HA3"] == 3.80 and abs(rows[1]["pa"]["HA2"] - 0.6) < 1e-9


def test_structure_noesy_peak_modes():
    """the structure page offers the saved tables and the two autopick modes; FDR 10 % (kind default) and 20 %"""
    from pheasant_nmr.structure.calc3d import service as S
    assert set(S.AUTOPICK_MODES) == {"autopilot", "weak"}
    assert S.AUTOPICK_MODES["autopilot"]["target"] is None and S.AUTOPICK_MODES["weak"]["target"] == 0.20


def test_noe_combined_upper_rule():
    """structure/calc3d/noe.py: one proton pair in several peaks - one -> its bound; two at most one class apart -> the tighter, else the looser; three or more -> the median"""
    from pheasant_nmr.structure.calc3d import noe as N
    assert N._combined_upper([4.0]) == 4.0
    assert N._combined_upper([3.0, 4.0]) == 3.0 and N._combined_upper([3.0, 6.0]) == 6.0
    assert N._combined_upper([3.0, 5.5, 6.0]) == 5.5 and N._combined_upper([3.0, 3.0, 4.0, 6.0]) == 4.0


def test_hncacb_sign_rules_best_and_flipped():
    """BEST / regular HNCACB-type programs use the CA+ / CB- rule; a list saved with its sign turned is read with its own CB sign"""
    import numpy as np
    from pheasant_nmr.exptype import program_name
    from pheasant_nmr.autoprocess.core import sign_rule
    from pheasant_nmr.autoassign.spinsys import _cb_sign_of
    from pheasant_nmr.autoassign.model import PeakList
    for p in ("hncacbgpwg3d", "b_hncacbgp3d.2", "b_hncocacbgp3d.2", "b_hncacbigp3d"):
        assert sign_rule(program_name(p)) == "hncacb", p
    assert program_name("b_hncacbigp3d") == "intra-HNCACB"
    ca, cb = np.full(20, 55.0), np.full(20, 30.0)
    xyz = np.c_[np.r_[ca, cb], np.full(40, 120.0), np.full(40, 8.0)]
    normal = PeakList("CBCANH", "CBCANH", xyz, np.r_[np.ones(20), -np.ones(20)])
    turned = PeakList("CBCANH [B-21]", "CBCANH", xyz, np.r_[-np.ones(20), np.ones(20)])
    assert _cb_sign_of(normal, -1) == -1 and _cb_sign_of(turned, -1) == 1
