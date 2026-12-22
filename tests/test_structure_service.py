"""Tests of the server side of Structure > Chemical shift (pheasant_nmr/structure/service.py, talostab.py): no model and no real data needed (a random fake bundle)."""
import json, os, sys, tempfile, time

tempfile.tempdir = os.path.realpath(tempfile.gettempdir())
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pheasant_nmr.structure import service, talostab                                         # noqa: E402
from pheasant_nmr.structure.cnnshift import bundle, readers                                 # noqa: E402
from test_structure_cnnshift import FakeBundle                                         # noqa: E402

SEQ = "MQIFVKTLTGKTITLEVEPS"
TAB = """REMARK made up for the test
DATA FIRST_RESID 5
DATA SEQUENCE MQIFVKTLTG KTITLEVEPS
VARS RESID RESNAME ATOMNAME SHIFT
FORMAT %4d %1s %4s %8.3f
   5 M   CA   54.450
   5 M   CB   33.270
   5 M    C  170.540
   6 Q   HN    8.900
   6 Q    N  121.100
   6 Q   CA   55.080
   6 Q   HB    2.000
   7 I   CA   60.900
   7 I   HA    4.100
"""


def test_talos_tab_is_read_with_its_sequence_numbering_and_atoms():
    assert talostab.is_talos_tab(TAB) and not talostab.is_talos_tab("Assignment w1 w2\nA1N-H 120 8\n")
    t, seq, first = talostab.read(TAB, "t.tab")
    assert first == 5 and seq[5] == "M" and seq[24] == "S" and len(seq) == 20
    assert t.residues[5]["vals"] == {"CA": 54.45, "CB": 33.27, "C": 170.54} and t.residues[5]["name"] == "M"
    assert t.residues[6]["vals"]["H"] == 8.9 and t.residues[6]["vals"]["N"] == 121.1 and "HB" not in t.residues[6]["vals"]
    assert any("HB" in w for w in t.warnings)                                         # an atom that is not used is said, not dropped silently


def test_talos_tab_errors_are_readable():
    for bad in ("DATA SEQUENCE AAA\nVARS RESID RESNAME SHIFT\n  1 A 1.0\n", "   1 A CA 50.0\n"):
        try:
            talostab.read(bad)
            raise AssertionError("should fail")
        except ValueError as e:
            assert "VARS" in str(e)


def test_talos_tab_write_round_trip_and_the_warnings():
    t, seq, first = talostab.read(TAB)
    text, warns = talostab.write(t, seq)
    assert "DATA FIRST_RESID 5" in text and "DATA SEQUENCE MQIFVKTLTG KTITLEVEPS" in text and "FORMAT" in text and not warns
    t2, seq2, first2 = talostab.read(text)
    assert seq2 == seq and first2 == 5 and {n: r["vals"] for n, r in t2.residues.items()} == {n: r["vals"] for n, r in t.residues.items()}
    short = {n: c for n, c in seq.items() if n < 7}                                   # residue 7 is outside this sequence
    _, w = talostab.write(t, short)
    assert any("outside the sequence" in x for x in w)
    wrong = dict(seq)
    wrong[6] = "A"                                                                    # residue 6 is a Q in the table
    text3, w3 = talostab.write(t, wrong)
    assert any("another residue type" in x for x in w3) and "   6 " not in text3
    try:
        talostab.write(t, {})
        raise AssertionError("the sequence is required")
    except ValueError:
        pass


def _body(**kw):
    csv = "resnum,resname,atom,shift\n" + "\n".join("%d,%s,%s,%.2f" % (5 + i, c, a, v) for i, c in enumerate(SEQ) for a, v in (("N", 120.0 + i), ("H", 8.0 + 0.01 * i), ("CA", 55.0 + 0.1 * i), ("CB", 30.0), ("C", 175.0), ("HA", 4.3)))
    b = dict(lists=[dict(name="a.csv", text=csv, format="csv")], sequence=SEQ, first_residue=5)
    b.update(kw)
    return b


def test_the_sequence_is_required_and_the_lists_too():
    for body, word in ((_body(sequence=""), "sequence is required"), (_body(sequence="   "), "sequence is required"), (_body(lists=[]), "no shift list")):
        try:
            service.build_table(body, service.sequence_of(body)[1]) if body.get("sequence", "").strip() else service.sequence_of(body)
            raise AssertionError("should fail")
        except ValueError as e:
            assert word in str(e)
    seq, text, first = service.sequence_of(_body())
    assert first == 5 and min(seq) == 5 and seq[5] == "M" and len(seq) == 20               # a plain sequence is numbered from the first residue


def test_talos_tab_export_of_the_given_shifts_needs_the_sequence():
    body = dict(lists=[dict(name="t.tab", text=TAB, format="auto")], sequence=SEQ, first_residue=5)
    out = service.talos_tab(body)
    assert out["text"].startswith("REMARK") and "VARS" in out["text"] and out["filename"].endswith(".tab")
    body["sequence"] = ""
    try:
        service.talos_tab(body)
        raise AssertionError("the sequence is required")
    except ValueError:
        pass


def test_a_missing_model_is_a_status_not_an_error_and_a_run_stores_its_result(monkeypatch=None):
    real = bundle.load_bundle
    try:
        bundle.load_bundle = lambda path=None: (_ for _ in ()).throw(bundle.BundleNotFound("no model here"))
        st = service.status()
        assert st["ok"] is False and "no model here" in st["error"] and "talos" in st["formats"] and st["install"]
        with tempfile.TemporaryDirectory() as proj:
            try:
                service.start(proj, _body())
                raise AssertionError("no model: should be refused")
            except bundle.BundleNotFound:
                pass
        fb = FakeBundle()
        bundle.load_bundle = lambda path=None: fb
        assert service.status()["ok"] is True
        with tempfile.TemporaryDirectory() as proj:
            assert service.load_result(proj) is None
            try:
                service.start(proj, _body(use_plddt=True))
                raise AssertionError("pLDDT needs a structure")
            except ValueError as e:
                assert "structure" in str(e)
            assert service.start(proj, _body())["started"] is True
            for _ in range(200):
                p = service.progress()
                if p["state"] in ("done", "error"):
                    break
                time.sleep(0.05)
            assert p["state"] == "done", p
            run = service.load_result(proj)
            assert run["format"] == "pheasant-cnnshift-run" and run["inputs"]["lists"] == [dict(name="a.csv", format="csv")] and run["inputs"]["sequence_length"] == 20
            assert "text" not in json.dumps(run["inputs"]) and "resnum" not in json.dumps(run["inputs"])         # names only, never the contents
            assert len(run["result"]["residues"]) == 20 and run["result"]["residues"][0]["resnum"] == 5
            tsv, mime, fn = service.export(proj, "tsv")
            assert tsv.splitlines()[0].startswith("resnum\tresname") and "phi_cs_mode" in tsv.splitlines()[0] and len(tsv.splitlines()) == 21
            assert service.export(proj, "txt")[0].startswith("chemical shift check") and json.loads(service.export(proj, "json")[0])["residues"]
            assert os.path.isfile(os.path.join(proj, "PheasantNMR", "structure", "cnnshift.json"))
    finally:
        bundle.load_bundle = real


def test_a_list_without_usable_shifts_is_refused_with_a_message():
    fb = FakeBundle()
    real = bundle.load_bundle
    try:
        bundle.load_bundle = lambda path=None: fb
        with tempfile.TemporaryDirectory() as proj:
            bad = _body(lists=[dict(name="x.csv", text="resnum,resname,atom,shift\n1,GLY,N,not-a-number\n2,ALA,HB,1.2\n", format="csv")])
            try:
                service.start(proj, bad)
                raise AssertionError("should be refused")
            except ValueError as e:
                assert "x.csv" in str(e) and "no backbone shifts" in str(e)
            assert service.load_result(proj) is None
    finally:
        bundle.load_bundle = real



def test_ramachandran_contours_of_the_reference():
    import numpy as np
    from pheasant_nmr.structure import ramaref
    # marching squares on a periodic grid with a known level set: a circle of 20 degrees around (-100, 100)
    ii = np.arange(180)
    phi, psi = -179.0 + 2 * ii[:, None], -179.0 + 2 * ii[None, :]
    g = np.sqrt((phi + 100.0) ** 2 + (psi - 100.0) ** 2)
    segs = ramaref.segments(-g, -20.0)                                               # the level -20 of -distance: the circle of radius 20
    assert len(segs) > 40
    r = [np.hypot(s[0] + 100, s[1] - 100) for s in segs] + [np.hypot(s[2] + 100, s[3] - 100) for s in segs]
    assert abs(np.mean(r) - 20.0) < 0.2 and max(r) - min(r) < 0.6                     # every end point lies on the circle
    wrap = ramaref.segments(np.roll(-g, 135, axis=0), -20.0)                           # a circle that crosses +-180 continues on the other side (the padding)
    assert any(s[0] > 180 or s[0] < -180 for s in wrap)
    ref = ramaref.reference()
    assert set(ref["classes"]) == set(ramaref.CLASSES) and all(c["fav"] and c["alw"] and c["n"] > 1000 for c in ref["classes"].values()) and "ifacekit" in ref["source"]
    for pt, want in (((-63, -43), "favored"), ((-120, 130), "favored"), ((0, 0), "outlier")):
        d, f, a = ramaref.density("general", *pt)
        assert ("favored" if d >= f else ("allowed" if d >= a else "outlier")) == want, pt
    assert service.rama_region("glycine", 80, 0)["cls"] == "glycine"
    try:
        service.rama_region("nonsense", 0, 0)
        raise AssertionError("unknown class")
    except ValueError:
        pass


def _helix_strand_pdb(nh=18, ns=8):
    """a made-up chain: an ideal alpha helix of nh residues, a loop, then an extended stretch of ns residues (N, CA, C of each residue)"""
    import numpy as np
    from test_structure_cnnshift import _build_backbone, _pdb_text
    phi = [np.nan] + [-57.0] * (nh - 1) + [-80.0, -90.0] + [-120.0] * ns
    psi = [-47.0] * (nh - 1) + [-30.0, 120.0, 130.0] + [130.0] * ns
    phi = np.array(phi[:len(psi)])
    psi = np.array(psi)
    xyz = _build_backbone(np.nan_to_num(phi), np.nan_to_num(psi))
    names = ["ALA"] * len(psi)
    return _pdb_text(xyz, names, np.arange(1, len(psi) + 1)), len(psi)


def test_dssp_finds_an_ideal_helix_and_no_strand_in_a_single_extended_chain():
    from pheasant_nmr.structure import dssp
    text, n = _helix_strand_pdb()
    d = dssp.assign(text)
    assert d["chain"] == "A" and len(d["ss3"]) == n and d["nums"][0] == 1
    helix = dssp.segments(d["ss3"], d["nums"], "H")
    assert helix and int(helix[0].split("-")[0]) <= 3 and int(helix[0].split("-")[1]) >= 12             # the helix is found (its two ends are a turn short, as in DSSP)
    assert d["ss3"][-6:] == "LLLLLL" and not dssp.segments(d["ss3"], d["nums"], "E")                      # one extended strand makes no bridge with itself
    assert dssp.segments("HHHHLHHHHH", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "H") == ["1-4", "6-10"]
    assert dssp.segments("HHHHHH", [1, 2, 3, 4, 7, 8], "H") == ["1-4"]                                  # a gap in the numbering ends a segment


def test_a_run_with_a_structure_stores_its_secondary_structure_for_the_comparison():
    fb = FakeBundle()
    real = bundle.load_bundle
    try:
        bundle.load_bundle = lambda path=None: fb
        text, n = _helix_strand_pdb()
        seq = "".join("A" for _ in range(n))
        rows = "resnum,resname,atom,shift\n" + "\n".join("%d,A,%s,%.2f" % (i + 1, a, v) for i in range(n) for a, v in (("N", 120.0 + i * 0.1), ("H", 8.0), ("CA", 55.0), ("CB", 18.0), ("C", 177.0), ("HA", 4.2)))
        with tempfile.TemporaryDirectory() as proj:
            body = dict(lists=[dict(name="a.csv", text=rows, format="csv")], sequence=seq, first_residue=1, structure=dict(name="m.pdb", text=text))
            service.start(proj, body)
            for _ in range(200):
                p = service.progress()
                if p["state"] in ("done", "error"):
                    break
                time.sleep(0.05)
            assert p["state"] == "done", p
            run = service.load_result(proj)
            ss = run["structure_ss"]
            assert ss["chain"] == "A" and len(ss["nums"]) == n and ss["helix"] and "Kabsch" in ss["method"] and ss["strand"] == []
            assert "ATOM" not in json.dumps(run)                                                       # only the assignments are stored, not the coordinates
    finally:
        bundle.load_bundle = real


def test_a_fasta_sequence_loses_its_header_and_must_have_one_record():
    ok = ">sp|P0CG48|UBC_HUMAN Polyubiquitin-C OS=Homo sapiens\nMQIFVKTLTG KTITLEVEPS\nDTIENVKAKI\n"
    seq, text, first = service.sequence_of(dict(sequence=ok))
    assert "".join(seq[i] for i in sorted(seq)) == "MQIFVKTLTGKTITLEVEPSDTIENVKAKI" and ">" not in text
    assert "".join(service.sequence_of(dict(sequence=">x\r\nmqifv*\r\n"))[0].values()) == "MQIFV"                 # CRLF, lower case, the stop mark
    assert "".join(service.sequence_of(dict(sequence="MQI-FV*"))[0].values()) == "MQIFV"                         # gaps and the stop mark of plain letters
    assert "".join(service.sequence_of(dict(sequence="MQIFVKTLTG KTITLEVEPS\nDTIENVKAKI"))[0].values()) == "MQIFVKTLTGKTITLEVEPSDTIENVKAKI"      # blocks of ten (GenBank style)
    assert "".join(service.sequence_of(dict(sequence="GLY\nALA\nSER\n"))[0].values()) == "GAS" and "".join(service.sequence_of(dict(sequence="GLY 1\nALA 2\n"))[0].values()) == "GA"      # three-letter lists stay
    try:
        service.sequence_of(dict(sequence=">A\nMQIFV\n>B\nGGGGG\n"))
        raise AssertionError("two records would be one chain")
    except ValueError as e:
        assert "2 FASTA records" in str(e)


def test_two_fasta_records_are_matched_to_the_shifts_and_the_analysis_stops_without_a_match():
    ubq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    other = "GSHMKKLAVALLAGGSALAQAAPSSDTKVEFGLTYRNPPDQ"
    rows = "resnum,resname,atom,shift\n" + "\n".join("%d,%s,%s,%.2f" % (i + 1, c, a, v) for i, c in enumerate(ubq) for a, v in (("N", 120.0), ("H", 8.0), ("CA", 55.0)))
    body = lambda fa, **kw: dict(lists=[dict(name="a.csv", text=rows, format="csv")], sequence=fa, first_residue=1, **kw)
    for fa in (">other\n%s\n>ubq\n%s\n" % (other, ubq), ">ubq\n%s\n>other\n%s\n" % (ubq, other)):               # the used one is found wherever it is, the other is discarded
        b = body(fa)
        seq, text, first = service.sequence_of(b)
        c = b["_sequence_choice"]
        assert "".join(seq[i] for i in sorted(seq)) == ubq and c["name"] == "ubq" and c["agreement"] == 1.0 and c["discarded"] == ["other"] and c["of"] == 2
    shifted = "resnum,resname,atom,shift\n" + "\n".join("%d,%s,%s,%.2f" % (i + 101, c, a, v) for i, c in enumerate(ubq) for a, v in (("N", 120.0), ("H", 8.0), ("CA", 55.0)))
    b = dict(lists=[dict(name="s.csv", text=shifted, format="csv")], sequence=">other\n%s\n>ubq\n%s\n" % (other, ubq), first_residue=1)
    service.sequence_of(b)
    assert b["_sequence_choice"]["name"] == "ubq" and b["_sequence_choice"]["offset"] == -100                      # a shift list numbered from 101: the offset is found (shift number n is sequence residue n - 100)
    for fa, word in ((">o1\n%s\n>o2\n%s\n" % (other, other[::-1]), "none of the 2 sequences matches"), (">wt\n%s\n>mut\n%s\n" % (ubq, ubq.replace("Q", "N", 2)), "about equally")):
        try:
            service.sequence_of(body(fa))
            raise AssertionError("should stop")
        except ValueError as e:
            assert word in str(e) and "stopped" in str(e)
    try:                                                                                                       # a list without residue names cannot decide
        service.sequence_of(dict(lists=[dict(name="a.prot", text="1 120.0 0.1 N 5\n", format="xeasy")], sequence=">a\nMQIFV\n>b\nGGGGG\n", first_residue=1))
        raise AssertionError("no names: should stop")
    except ValueError as e:
        assert "no residue names" in str(e)
    fb = FakeBundle()
    real = bundle.load_bundle
    try:                                                                                                       # in a run the choice is stored with the result
        bundle.load_bundle = lambda path=None: fb
        with tempfile.TemporaryDirectory() as proj:
            r = service.start(proj, body(">other\n%s\n>ubq\n%s\n" % (other, ubq)))
            assert r["sequence_choice"]["index"] == 2
            for _ in range(200):
                p = service.progress()
                if p["state"] in ("done", "error"):
                    break
                time.sleep(0.05)
            assert p["state"] == "done" and service.load_result(proj)["sequence_choice"]["name"] == "ubq" and len(service.load_result(proj)["result"]["residues"]) == len(ubq)
    finally:
        bundle.load_bundle = real


if __name__ == "__main__":
    n = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("ok   " + k)
            n += 1
    print("0 failed (%d)" % n)


def test_ss_propensity_export():
    res = dict(residues=[dict(resnum=5, resname="ALA", ss="H", p_helix=.81234, p_strand=.05, p_loop=.13766), dict(resnum=6, resname="GLY", ss="L", p_helix=.1, p_strand=.2, p_loop=.7)])
    rows = [l.split("\t") for l in service.to_ssp(res).strip().split("\n")]
    assert rows[0] == ["resnum", "resname", "ss", "p_helix", "p_strand", "p_loop"] and rows[1] == ["5", "ALA", "H", "0.812", "0.050", "0.138"] and rows[2][2] == "L"
