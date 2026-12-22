"""HDX (hdx.py): times from audita.txt, the series and its reference, the unit, the decay fit and the classes. Made-up jobs (acqus / acqu2s / audita.txt)."""
import datetime
import math
import os

import numpy as np
import pytest

from pheasant_nmr import hdx


def _job(root, name, start, dur_s=330, pulprog="hsqcetfpf3gpsi", td2=64, ns=4, rg=101, audita=True):
    d = root / name
    d.mkdir(parents=True)
    end = start + datetime.timedelta(seconds=dur_s)
    (d / "acqus").write_text("##TITLE= Parameter file\n##$PULPROG= <%s>\n##$NUC1= <1H>\n##$TD= 2048\n##$SW_h= 6578.9\n##$NS= %d\n##$RG= %g\n##$DATE= %d\n##END=\n" % (
        pulprog, ns, rg, int(end.timestamp())))
    (d / "acqu2s").write_text("##TITLE= Parameter file\n##$NUC1= <15N>\n##$TD= %d\n##$SW_h= 1945.9\n##END=\n" % td2)
    if audita:
        f = "%Y-%m-%d %H:%M:%S.000 +0000"
        (d / "audita.txt").write_text("(   2,<x>,\n       <created by zg\n       started at %s, POWCHK enabled,\n       completed at %s\n>)\n##END=\n" % (
            start.astimezone(datetime.timezone.utc).strftime(f), end.astimezone(datetime.timezone.utc).strftime(f)))
    return d


T0 = datetime.datetime(2023, 12, 21, 6, 41, 1, tzinfo=datetime.timezone.utc)


def test_acq_times(tmp_path):
    d = _job(tmp_path, "12", T0)
    t = hdx.acq_times(str(d))
    assert t["source"] == "audita.txt" and t["start"] == T0.timestamp() and t["end"] - t["start"] == 330
    e = _job(tmp_path, "13", T0, audita=False)
    t = hdx.acq_times(str(e))
    assert t["start"] is None and t["end"] == int((T0 + datetime.timedelta(seconds=330)).timestamp())


def test_series_ref_timing_dead(tmp_path):
    _job(tmp_path, "11", T0 - datetime.timedelta(minutes=30), td2=128)                       # the full reference (more points), same experiment
    for k in range(5):
        _job(tmp_path, str(12 + k), T0 + datetime.timedelta(minutes=6 * k))
    _job(tmp_path, "14b", T0, pulprog="zgesgp")                                             # another experiment in between: skipped
    S = hdx.series(str(tmp_path), "12", timing="mid")
    assert S["jobs"] == ["12", "13", "14", "15", "16"] and S["ref"] == "11" and S["unit"] == "min"
    assert S["skipped"] == ["14b"]
    assert abs(S["t"][0] - 2.75) < 1e-9 and abs(S["t"][1] - 8.75) < 1e-9                      # middle of each experiment, from the start of the first
    E = hdx.series(str(tmp_path), "12", timing="end", dead_min=5.0)
    assert abs(E["t"][0] - (5 + 5.5)) < 1e-9
    N = hdx.series(str(tmp_path), "12", ref=None)
    assert N["ref"] is None
    L = hdx.series(str(tmp_path), "12", last="14")
    assert L["jobs"] == ["12", "13", "14"]


def test_hours_after_three_days(tmp_path):
    _job(tmp_path, "12", T0)
    _job(tmp_path, "13", T0 + datetime.timedelta(days=1))
    _job(tmp_path, "14", T0 + datetime.timedelta(days=2.9))
    assert hdx.series(str(tmp_path), "12")["unit"] == "min"
    _job(tmp_path, "15", T0 + datetime.timedelta(days=3.2))
    S = hdx.series(str(tmp_path), "12")
    assert S["unit"] == "h" and abs(S["t"][-1] - (3.2 * 24 + 2.75 / 60)) < 1e-6


def test_gain_note(tmp_path):
    _job(tmp_path, "12", T0)
    _job(tmp_path, "13", T0 + datetime.timedelta(minutes=6), ns=8)
    _job(tmp_path, "14", T0 + datetime.timedelta(minutes=12))
    S = hdx.series(str(tmp_path), "12")
    assert S["gain"] == [1.0, 2.0, 1.0] and any("NS x RG" in n for n in S["notes"])


def test_fit_decay_and_offset():
    rng = np.random.default_rng(1)
    t = np.linspace(3, 2900, 300)
    y = 100 * np.exp(-0.002 * t) + rng.normal(0, 1, t.size)
    f = hdx.fit_decay(t, y, np.ones_like(t))
    assert f["model"] == "zero" and abs(f["k"] - 0.002) < 4 * f["k_err"] and f["k_err"] < 1e-4
    y2 = 100 * np.exp(-0.01 * t) + 20 + rng.normal(0, 1, t.size)
    g = hdx.fit_decay(t, y2, np.ones_like(t))
    assert g["model"] == "offset" and abs(g["C"] - 20) < 1 and abs(g["k"] - 0.01) < 5 * g["k_err"]


def test_classes():
    fit = dict(k=1e-5, k_err=2e-6, decay=0.03, model="zero", A=1.0, C=0.0)
    assert hdx.classify(fit, 200, 300, 2.7, 2875)["cls"] == "slow"
    assert hdx.classify(None, 1.0, 300, 2.7, 2875)["cls"] == "fast"
    f = hdx.classify(None, 1.0, 300, 2.7, 2875)
    assert f["bound"] == "<" and f["t_half_bound"] == 2.7
    assert hdx.classify(None, 1.0, 8, 2.7, 2875)["cls"] == "weak"
    assert hdx.classify(fit, 200, 300, 2.7, 2875, overlap=True)["cls"] == "overlap"
    ok = hdx.classify(dict(k=0.01, k_err=0.001, decay=0.99, model="zero", A=1.0, C=0.0), 100, 300, 2.7, 2875)
    assert ok["cls"] == "fit" and abs(ok["t_half"] - math.log(2) / 0.01) < 1e-9 and not ok["uncertain"]


def test_half_life_below_first_point_is_a_bound():
    # (R4 D58): signal only in the first spectrum, fitted half-life 1.5 min with the first point at 15.8 min -> a bound, not a rate
    L2 = math.log(2.0)
    f = hdx.classify(dict(k=L2 / 1.5, k_err=0.1, decay=1.0, exchanged=1.0, model="offset", A=5.0, C=0.01), 27, 288, 15.8, 2885)
    assert f["cls"] == "fast" and f["bound"] == "<" and f["k"] is None
    assert abs(f["k_bound"] - L2 / 15.8) < 1e-12 and abs(f["t_half_fit"] - 1.5) < 1e-9
    ok = hdx.classify(dict(k=L2 / 20.0, k_err=0.001, decay=1.0, exchanged=1.0, model="zero", A=1.0, C=0.0), 100, 300, 15.8, 2885)
    assert ok["cls"] == "fit" and abs(ok["t_half"] - 20.0) < 1e-9


def test_phase_runs():
    tr = [dict(job=str(i), dir=0.0, ind=0.0) for i in range(10)]
    tr[2]["dir"] = 15.0                                                                      # one job: noise, not a change
    assert hdx._phase_runs(tr) == []
    for i in (5, 6, 7):
        tr[i]["ind"] = -12.0
    assert hdx._phase_runs(tr) == ["5", "6", "7"]


def test_written_spectrum_is_het_by_1h(tmp_path):
    from pheasant_nmr.core import Axis, Spectrum
    from pheasant_nmr.ucsf import read_ucsf
    d = tmp_path / "12"
    d.mkdir()
    ax = [Axis(label="15N", n=8, sw_hz=1000.0, obs_mhz=60.8, hi_ppm=130.0, dppm=2.0, domain="freq"),
          Axis(label="1H", n=16, sw_hz=3000.0, obs_mhz=600.1, hi_ppm=10.0, dppm=0.3, domain="freq")]
    sp = Spectrum(data=np.arange(128, dtype=np.float32).reshape(8, 16), axes=ax)
    assert hdx._write(str(d), sp, dict(p0=0.0), "test", allow_replace=True) == "written"
    r = read_ucsf(str(d / "PheasantNMR" / "12-PheasantNMR.ucsf"))
    assert [a.label for a in r.axes] == ["15N", "1H"] and r.data.shape == (8, 16) and float(r.data[1, 2]) == 18.0
    assert hdx._write(str(d), sp, dict(p0=0.0), "test", allow_replace=True) == "written"           # written by HDX before: replaced
    assert hdx._write(str(d), sp, dict(p0=0.0), "test", allow_replace=False) == "kept"


def _synth(peaks, dppm_h=0.01, seed=0):
    from pheasant_nmr.core import Axis, Spectrum
    ax = [Axis(label="15N", n=64, sw_hz=1945.9, obs_mhz=60.8, hi_ppm=132.0, dppm=0.5, domain="freq"),
          Axis(label="1H", n=400, sw_hz=3000.0, obs_mhz=600.1, hi_ppm=10.0, dppm=dppm_h, domain="freq")]
    D = np.random.default_rng(seed).normal(0, 1, (64, 400)).astype(np.float32)
    ii, jj = np.meshgrid(np.arange(64), np.arange(400), indexing="ij")
    for x, h in peaks:
        D += 500 * np.exp(-(((ii - (132.0 - x) / 0.5) / 1.2) ** 2 + ((jj - (10.0 - h) / dppm_h) / 2.0) ** 2))
    return Spectrum(data=D, axes=ax)


TRUE = [(112.0, 8.74), (109.0, 8.17), (118.0, 7.20), (121.5, 8.40), (125.0, 9.10), (115.0, 7.70), (106.0, 8.95), (128.0, 7.45), (110.5, 9.40),
        (123.0, 7.00), (116.5, 8.55), (119.5, 9.70)]


def _list(rows, dh=0.0, dn=0.0):
    return "      Assignment         w1         w2\n\n" + "".join("   %s    %.3f      %.3f\n" % (a, x + dn, h + dh) for a, (x, h) in rows)


def test_transfer_labels():
    spec = _synth(TRUE)
    rows = [("R%dN-H" % (k + 1), p) for k, p in enumerate(TRUE[:10])] + [("X99N-H", (100.0, 6.0))]
    peaks = [dict(id=k + 1, label="", x=x, h=h) for k, (x, h) in enumerate(TRUE)]
    r = hdx.transfer_labels(peaks, spec, ("a.list", _list(rows, 0.05, 0.6)))           # a common offset of the list
    assert [p["label"] for p in peaks[:10]] == ["R%dN-H" % (k + 1) for k in range(10)] and peaks[10]["label"] == "" and r["labelled"] == 10
    assert r["unmatched"] == ["X99N-H"] and abs(r["dh"] + 0.05) < 0.01 and abs(r["dx"] + 0.6) < 0.1


def test_list_peaks_snap():
    spec = _synth(TRUE)
    rows = [("R%dN-H" % (k + 1), p) for k, p in enumerate(TRUE)] + [("X99N-H", (100.0, 6.0))]
    peaks, info = hdx.list_peaks(spec, ("a.list", _list(rows)))
    assert len(peaks) == 13 and info["snapped"] == 12 and info["unmatched"] == ["X99N-H"] and peaks[12]["snapped"] is False
    assert abs(peaks[0]["x"] - 112.0) < 0.1 and abs(peaks[0]["h"] - 8.74) < 0.005


def test_list_must_line_up():
    """a list that cannot be shifted onto the reference stops the run (another protein, or beyond the search range)"""
    import pytest
    spec = _synth(TRUE)
    other = [("Z%dN-H" % k, (105.0 + 1.7 * k, 6.6 + 0.29 * k)) for k in range(12)]
    with pytest.raises(ValueError, match="does not line up"):
        hdx.list_peaks(spec, ("other.list", _list(other)))
    with pytest.raises(ValueError, match="does not line up"):
        hdx.list_peaks(spec, ("far.list", _list([("R%dN-H" % k, p) for k, p in enumerate(TRUE)], dh=0.5)))


def test_sequence_inputs():
    """FASTA, plain text and Poky three-letter .seq; labels checked against it"""
    assert hdx.clean_sequence(">sp|x\nMQIF VK*\n12 TLTG\n>second\nAAAA") == "MQIFVKTLTG"
    assert hdx.seq3("GLY     1\nSER     2\nPRO     3\n") == ("GSP", 1) and hdx.clean_sequence("MET -2\nGLN -1\nILE 0\n") == "MQI"
    assert hdx.seq3("MQIFVK") is None
    c = hdx.sequence_check("GSGGSMT", 1, [dict(label="G4N-H"), dict(label="M6N-H"), dict(label="K7N-H"), dict(label="")])
    assert c["labels"] == 3 and c["agree"] == 2 and c["mismatch"] == ["K7 (sequence: T)"]


def test_speed_bands_and_ratio_sd():
    """< 10 % exchanged super slow, 10-25 slow, 25-50 medium, 50-80 fast, >= 80 very fast; the sd of a ratio as for a hetNOE"""
    assert [hdx.speed_of(v) for v in (0.0, 0.099, 0.10, 0.3, 0.6, 0.8, 1.0)] == ["super slow", "super slow", "slow", "medium", "fast", "very fast", "very fast"]
    assert hdx.speed_of(None) is None
    assert abs(hdx.ratio_sd(50.0, 1.0, 100.0, 2.0) - math.sqrt(1 + 0.25 * 4) / 100) < 1e-12
    assert hdx.ratio_sd(0.0, 1.0, 100.0, 2.0) == 0.01 and hdx.ratio_sd(None, 1, 1, 1) is None


def test_methods_sections():
    """the equations and references of an HDX run (page, PDF, report.txt)"""
    from pheasant_nmr import hdx as H
    res = dict(series=dict(unit="min", timing="end", dead_min=10.4), reference=dict(job="11"), ref_scale=dict(s=0.7, s_n=15),
               sample=dict(ph=6.3, pf=dict(done=True, pD=6.7, temp_K=300.0)))
    M = H.methods(res)
    assert [s["title"] for s in M][-1] == "References"
    txt = H.methods_text(res)
    for key in ("I0 = A + C", "t1/2 = ln 2 / k", "pD = pH reading + 0.4", "PF = k_int / k", "Nguyen", "pD 6.70"):
        assert key in txt, key
    res["sample"] = {}
    assert "Not calculated for this run" in H.methods_text(res)
