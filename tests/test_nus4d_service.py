"""The read-only part of the tab '4D spectra': listing 4D experiments, reading their parameters, the completeness check, the sizes, the schedule preview."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr.nus4d import schedule, service as SV, synthetic as S      # noqa: E402


def write_params(path, **kw):
    with open(path, "w") as f:
        f.write("##TITLE= Parameter file\n##JCAMPDX= 5.0\n")
        for k, v in kw.items():
            f.write("##$%s= %s\n" % (k, v))
        f.write("##END=\n")


def make_4d(root, grid=(6, 8, 6), nx=16, frac=0.25, nus=True, td4=None, drop_rows=0):
    """a small Bruker-like 4D folder (NN, States-TPPI / echo-antiecho) with a nuslist and a ser"""
    os.makedirs(root, exist_ok=True)
    modes = (6, 5, 5)
    sched = schedule.poisson_gap(grid, frac, seed=1) if nus else S.full_grid_index(grid)
    rows = S.make_rows(S.random_peaks(3, seed=1, dynamic_range=10), sched, nx, modes)
    rows = rows[:len(rows) - drop_rows]
    data = np.empty((rows.shape[0], 2 * nx), np.int32)
    data[:, 0::2] = np.rint(rows.real * 1000)
    data[:, 1::2] = np.rint(rows.imag * 1000)
    data.astype("<i4").tofile(os.path.join(root, "ser"))
    if nus:
        np.savetxt(os.path.join(root, "nuslist"), sched, fmt="%d")
    write_params(os.path.join(root, "acqus"), TD=2 * nx, SW_h=8000.0, SFO1=800.0, O1=3760, NUC1="<1H>", PULPROG="<hsqcnoesyhsqcnngp4d>", NusAMOUNT=int(100 * frac) if nus else 100, NusSEED=1)
    for name, nuc, td, m, sfo in (("acqu2s", "15N", 2 * grid[0], 6, 80.0), ("acqu3s", "1H", 2 * grid[1], 5, 800.0), ("acqu4s", "15N", 2 * grid[2], 5, 80.0)):
        write_params(os.path.join(root, name), TD=(td4 if (name == "acqu4s" and td4) else td), NusTD=td, SW_h=2400.0, SFO1=sfo, O1=sfo * 8.0, NUC1="<%s>" % nuc, FnMODE=m)
    return root


def test_a_complete_nus_4d(tmp_path):
    d = make_4d(str(tmp_path / "7"))
    i = SV.info(d)
    assert i["complete"] and i["preset"] == "NN" and i["grid"] == [6, 8, 6] and i["total_points"] == 288
    assert i["nus"]["is_nus"] and i["nus"]["n"] == len(schedule.read_nuslist(d + "/nuslist")) and abs(i["nus"]["fraction"] - 0.25) < 0.02
    assert i["nus"]["hash"] == schedule.schedule_hash(schedule.read_nuslist(d + "/nuslist"), (6, 8, 6))
    assert i["ser_rows"] == i["expected_rows"] == 8 * i["nus"]["n"]
    assert [x["mode_name"] for x in i["dims"]] == ["Echo-Antiecho", "States-TPPI", "States-TPPI"]
    assert i["warnings"] == [] and len(i["unverified"]) == 2 and i["mc"] is None    # no pulse program in the synthetic experiment: the mc line cannot be compared
    p = i["nus"]["projections"]
    assert np.array(p["t2_t3"]).sum() == np.array(p["t2_t4"]).sum() == np.array(p["t3_t4"]).sum() == i["nus"]["n"]
    assert np.array(p["t2_t3"]).shape == (6, 8) and np.array(p["t3_t4"]).shape == (8, 6)


def test_incomplete_experiments_are_flagged_and_say_why(tmp_path):
    short = make_4d(str(tmp_path / "a"), drop_rows=3)                              # rows missing
    i = SV.info(short)
    assert not i["complete"] and any(w.startswith("INCOMPLETE") and "rows" in w for w in i["warnings"])
    half = make_4d(str(tmp_path / "b"), nus=False, td4=2)                          # like job 39: TD of the last dimension 2, NusTD 12
    i = SV.info(half)
    assert not i["complete"] and any("TD = 2" in w and "NusTD" in w for w in i["warnings"])
    one = make_4d(str(tmp_path / "c"), nus=False, td4=1)
    assert not SV.info(one)["complete"] and any("not an evolution dimension" in w for w in SV.info(one)["warnings"])
    full = make_4d(str(tmp_path / "d"), nus=False)                                 # a uniform 4D whose ser holds TD2 x TD3 x TD4 rows
    i = SV.info(full)
    assert i["complete"] and not i["nus"]["is_nus"] and i["ser_rows"] == i["expected_rows"] == 12 * 16 * 12


def test_listing_and_not_4d(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    make_4d(str(proj / "3"))
    make_4d(str(proj / "12"), drop_rows=1)
    (proj / "5").mkdir()
    (proj / "5" / "ser").write_bytes(b"\0" * 8)                                    # no acqu4s: not 4D
    ex = SV.list_experiments(str(proj))
    assert [e["job"] for e in ex] == ["3", "12"] and ex[0]["complete"] and not ex[1]["complete"] and ex[0]["preset"] == "NN"
    with pytest.raises(ValueError):
        SV.info(str(proj / "5"))
    assert SV.list_experiments(str(tmp_path / "nothing")) == []


def test_unsupported_modes_are_reported(tmp_path):
    d = make_4d(str(tmp_path / "e"))
    write_params(d + "/acqu3s", TD=16, NusTD=16, SW_h=2400.0, SFO1=800.0, O1=6400, NUC1="<1H>", FnMODE=3)
    i = SV.info(d)
    assert any("not supported" in w for w in i["warnings"])
    write_params(d + "/acqu4s", TD=12, NusTD=12, SW_h=2400.0, SFO1=80.0, O1=640, NUC1="<15N>", FnMODE=6)
    write_params(d + "/acqu3s", TD=16, NusTD=16, SW_h=2400.0, SFO1=800.0, O1=6400, NUC1="<1H>", FnMODE=5)
    assert any("only accepted in the first indirect dimension" in w for w in SV.info(d)["warnings"])


def test_estimate_and_schedule_preview(tmp_path):
    i = SV.info(make_4d(str(tmp_path / "f"), grid=(24, 30, 24), nus=True, frac=0.15))
    e = SV.estimate(i, zf=2.0, batch=64)
    assert e["ok"] and e["frequency_grid"] == [48, 60, 48] and e["voxels"] == 138240
    assert e["rows"] == 8 * i["nus"]["n"] and e["per_1h_point_mb"] == pytest.approx((3 * 138240 * 8 + 4 * 17280 * 8) / 1e6, abs=0.01)
    assert e["cube_gb_float16"] == pytest.approx(e["cube_gb"] / 2, abs=0.01) and "time" not in " ".join(e)
    pr = SV.schedule_preview([14, 30, 14], 0.15, seed=2)
    assert abs(pr["fraction"] - 0.15) < 0.01 and np.array(pr["projections"]["t2_t3"]).sum() == pr["n"]
    assert SV.schedule_preview([14, 30, 14], 0.15, seed=2)["hash"] == pr["hash"]
    with pytest.raises(ValueError):
        SV.schedule_preview([14, 30], 0.15)
    with pytest.raises(ValueError):
        SV.schedule_preview([14, 30, 14], 0.001)


def test_mc_line_of_the_pulse_program(tmp_path):
    """the quadrature as the mc line writes it (F1 = acqu4s, F3 = acqu2s), compared with FnMODE"""
    from pheasant_nmr.nus4d import service as S
    d = tmp_path / "pp"
    (d / "lists" / "pp").mkdir(parents=True)
    (d / "lists" / "pp" / "x4d").write_text("ze\n  d11 do:f3 mc #0 to 2 \n     F1PH(calph(ph3, +90), caldel(d31, +in31))\n     F2PH(calph(ph11, +90), caldel(d32, +in32))\n"
                                            "     F3EA(calgrad(EA) & calph(ph6, +180), caldel(d33, +in33))\n\nexit\n")
    assert S.mc_line(str(d), "x4d") == (("PH", "PH", "EA"), "x4d")
    assert S.mc_line(str(d), "missing") is None


def test_strip_labels_and_local_maxima():
    """strips: the assigned atoms that fit a peak (closest first), and the local maxima of a plane above a floor"""
    import numpy as np
    from pheasant_nmr.nus4d import service as S
    atoms = [(120.0, 8.0, "K10"), (120.3, 8.01, "E11"), (110.0, 7.0, "G12")]
    assert S._labels(atoms, 120.1, 8.0, 0.5, 0.05) == ["K10", "E11"]
    assert S._labels(atoms, 100.0, 8.0, 0.5, 0.05) == []
    a = np.zeros((10, 10))
    a[2, 3], a[7, 7], a[5, 5] = 10, 5, 0.5
    assert sorted(map(tuple, S._local_max(a, (3, 3), 1.0))) == [(2, 3), (7, 7)]
