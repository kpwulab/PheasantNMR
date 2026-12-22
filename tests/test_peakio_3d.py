"""Sparky / POKY peak lists in 3D (4D is not done yet): axis order, labels, a round trip, and a clear refusal for other dimensions."""
import pytest

from pheasant_nmr import peakio, peaktable as pt

DIMS3 = [dict(axis="1H", sf_mhz=600.0), dict(axis="13C", sf_mhz=150.0), dict(axis="15N", sf_mhz=60.0)]      # the table keeps the direct dimension first


def _table():
    t = pt.new_table(dims=DIMS3)
    t["peaks"].append(pt.new_peak(1, [8.31, 55.2, 120.5], height=1.5e6, label="M1N-M1CA-M1H"))        # [1H (w3), 13C (w2), 15N (w1)]
    t["peaks"].append(pt.new_peak(2, [7.90, 63.0, 110.2], height=2.5e5))
    q = pt.new_peak(3, [8.0, 40.1, 118.0], height=1e5)
    q["assignment"] = dict(chain=None, resn=5, resname="ALA", atoms={"15N": "N", "13C": "CB", "1H": "H"}, label=None)
    t["peaks"].append(q)
    return t


def test_3d_list_has_w1_as_the_slowest_axis_and_w3_as_the_direct_one():
    text, w = peakio.write_poky(_table())
    lines = text.splitlines()
    assert lines[0].split() == ["Assignment", "w1", "w2", "w3", "Data", "Height"]
    first = lines[2].split()
    assert first[0] == "M1N-M1CA-M1H" and [float(x) for x in first[1:4]] == [120.5, 55.2, 8.31] and float(first[4]) == pytest.approx(1.5e6)       # w1 = 15N, w2 = 13C, w3 = 1H
    assert lines[3].split()[0] == "?-?-?"                                                      # unassigned
    assert lines[4].split()[0] == "A5N-A5CB-A5H"                                                # made from the structured assignment, w1 first
    assert any("w1 = 15N" in x and "w2 = 13C" in x and "w3 = 1H" in x for x in w)


def test_3d_list_round_trip():
    t = _table()
    text, _ = peakio.write_poky(t)
    back, w, fmt = peakio.read(text, "poky", DIMS3)
    assert fmt == "poky" and len(back["peaks"]) == 3
    for a, b in zip(t["peaks"], back["peaks"]):
        assert [x["ppm"] for x in b["pos"]] == pytest.approx([x["ppm"] for x in a["pos"]], abs=1e-3)
        assert b["height"] == pytest.approx(a["height"], rel=1e-3)
    assert pt.label_of(back["peaks"][0]["assignment"]) == "M1N-M1CA-M1H" or back["peaks"][0]["assignment"].get("label") == "M1N-M1CA-M1H"
    assert not pt.is_assigned(back["peaks"][1]["assignment"])


def test_3d_list_with_volume_and_a_wrong_number_of_columns():
    t = _table()
    t["peaks"][0]["volume"] = 123.0
    text, _ = peakio.write_poky(t)
    assert "Volume" in text.splitlines()[0]
    two = "      Assignment         w1         w2   Data Height\n\n          ?-?      120.5      8.3     1e6\n"
    with pytest.raises(ValueError, match="needs w1, w2, w3"):
        peakio.read(two, "poky", DIMS3)


def test_2d_output_is_the_same_as_before():
    t = pt.new_table(dims=[dict(axis="1H"), dict(axis="15N")])
    t["peaks"].append(pt.new_peak(1, [8.31, 120.5], height=1.5e6, label="M1N-H"))
    text, w = peakio.write_poky(t)
    assert text.splitlines()[0] == "      Assignment         w1         w2   Data Height"
    assert text.splitlines()[2] == "           M1N-H    120.500      8.310      1.5e+06"
    assert w == ["axis order: w1 = 15N, w2 = 1H"]


def test_4d_poky_list_round_trip():
    """4D lists since (the peaks of a 4D NOESY): w1 = the last position of the table (F1), w4 = the direct dimension; a 5D table is refused"""
    t = pt.new_table(dims=[dict(axis="1H"), dict(axis="15N"), dict(axis="1H"), dict(axis="13C")])
    t["peaks"].append(pt.new_peak(1, [8.25, 120.1, 4.31, 55.2], height=1.5e6))
    text, w = peakio.write_poky(t)
    assert "w4" in text.splitlines()[0] and "w1 = 13C" in w[0]
    back, w2 = peakio.read_poky(text, t["dims"])
    assert [round(x["ppm"], 2) for x in back["peaks"][0]["pos"]] == [8.25, 120.1, 4.31, 55.2]
    t5 = pt.new_table(dims=[dict(axis="1H")] * 5)
    with pytest.raises(ValueError, match="2D, 3D and 4D"):
        peakio.write_poky(t5)
