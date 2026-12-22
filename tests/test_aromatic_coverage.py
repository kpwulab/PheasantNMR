from pheasant_nmr import aromatic_coverage as AC


def test_no_aromatic_residue_gives_none(tmp_path):
    assert AC.check(str(tmp_path), [], "GSAKLV") is None


def test_unprocessed_spectra_are_listed(tmp_path):
    (tmp_path / "10").mkdir()
    r = AC.check(str(tmp_path), [dict(job="10", kind="HSQC13C")], "GSFY")
    assert r["residues"] == ["F", "Y"] and not r["covered"]
    assert "not processed" in r["spectra"][0]["text"] and "no aromatic experiment" in r["lines"][0]


def test_covers():
    assert AC._covers(8.0, -0.9, AC.RING_H) == "full" and AC._covers(7.0, -0.9, AC.RING_H) == "partial" and AC._covers(5.8, -1.2, AC.RING_H) == "none"
