"""autoCSP-Kd (cspauto.py): titles, the typical height, the classes, and following synthetic fast-exchange peaks to the true Kd."""
import numpy as np

from pheasant_nmr import cspauto as C
from pheasant_nmr import analysis as AN
from pheasant_nmr.core import Axis, Spectrum


def test_titles():
    t = C.parse_title("2D 15N HSQC hsqcetfpf3gpsi 15N-Y-XYZ at 288K, 80 uM titration 1:0.5 (15N-Y-XYZ:Ub) 25mM HEPES pH7")
    assert t == dict(P=80.0, ratio=0.5, ligand="Ub")
    t0 = C.parse_title("15N-Y-XYZ at 288K, 80 uM titration 1:0 (15N-Y-XYZ only) 25mM HEPES pH7, 100mM NaCl")
    assert t0["ratio"] == 0.0 and t0["ligand"] is None and t0["P"] == 80.0          # 25mM is not taken: only uM
    assert C.parse_title("plain HSQC") == dict(P=None, ratio=None, ligand=None)


def _spec(peaks, nx=128, nh=512):
    ax = [Axis(label="15N", n=nx, hi_ppm=132.0, dppm=24.0 / nx, obs_mhz=60.8), Axis(label="1H", n=nh, hi_ppm=10.0, dppm=4.0 / nh, obs_mhz=600.0)]
    i, j = np.mgrid[0:nx, 0:nh]
    D = np.random.default_rng(1).normal(0, 1.0, (nx, nh))
    for x, h, a in peaks:
        fi, fj = (ax[0].hi_ppm - x) / ax[0].dppm, (ax[1].hi_ppm - h) / ax[1].dppm
        D += a * np.exp(-0.5 * (((i - fi) / 1.2) ** 2 + ((j - fj) / 2.0) ** 2))
    return Spectrum(data=D.astype(np.float32), axes=ax, meta={})


def test_follow_fast_exchange_gives_the_kd():
    P, kd = 80.0, 150.0
    L = [0, 16, 40, 80, 120, 160, 240, 320, 400, 640]
    f = AN.bound_fraction(np.full(len(L), P), np.array(L, float), kd)
    base = [(118.0, 8.2, 400.0, 0.12, 0.6), (122.0, 7.6, 300.0, -0.08, 0.4), (110.0, 8.9, 350.0, 0.0, 0.0), (125.0, 8.6, 300.0, 0.05, -0.5)]
    specs = [_spec([(x + fk * dn, h + fk * dh, a) for x, h, a, dh, dn in base]) for fk in f]
    tr = C.follow(specs, [dict(x=x, h=h) for x, h, a, dh, dn in base], [1.0] * len(L))
    typ = C.typical_ratio(tr)
    assert all(abs(v - 1) < 0.1 for v in typ)
    for i, (x, h, a, dh, dn) in enumerate(base):
        assert C.classify(tr, i, typ)["cls"] == "traced"
        got_h = tr[-1][i]["h"] - tr[0][i]["h"]
        assert abs(got_h - f[-1] * dh) < 0.004
    ser, w = [], []
    for i in (0, 1, 3):
        ser += [[row[i]["h"] - tr[0][i]["h"] for row in tr], [row[i]["x"] - tr[0][i]["x"] for row in tr]]
        w += [1.0, C.ALPHA]
    g = AN.fit_kd_shifts([P] * len(L), L, ser, w)
    assert abs(g["kd"] - kd) / kd < 0.15


def test_a_broadened_peak_is_followed_and_a_lost_peak_is_not():
    """a peak that weakens (below 30 % of the typical one) but stays above the noise keeps its path ("broadened"); one that disappears is not traced"""
    L = [0, 50, 100, 200]
    amp = lambda k: [400.0, 400.0, 400.0, 400.0]
    specs = [_spec([(118.0, 8.2, 400.0), (122.0, 7.6, 300.0 * (1 if k < 2 else 0.1)), (110.0, 8.9, 300.0 * (1 if k < 2 else 0.0))]) for k in range(len(L))]
    tr = C.follow(specs, [dict(x=118.0, h=8.2), dict(x=122.0, h=7.6), dict(x=110.0, h=8.9)], [1.0] * len(L))
    typ = C.typical_ratio(tr)
    assert C.classify(tr, 0, typ)["cls"] == "traced"
    assert C.classify(tr, 1, typ)["cls"] == "broadened"
    assert C.classify(tr, 2, typ)["cls"] == "not traced"


def test_strips_cut_the_real_peak_of_every_spectrum(tmp_path, monkeypatch):
    """the contour picture of the page: a window around the followed path, cut from each spectrum, same scale for all."""
    import json, os
    from pheasant_nmr.ucsf import write_ucsf
    proj = str(tmp_path)
    series, pos_h, pos_x = [], [], []
    for k, L in enumerate([0.0, 100.0, 300.0]):
        job = "C-%d" % (11 + k)
        os.makedirs(os.path.join(proj, job, "PheasantNMR"))
        write_ucsf(os.path.join(proj, job, "PheasantNMR", job + "-PheasantNMR.ucsf"), _spec([(118.0 + 0.3 * k, 8.2 - 0.03 * k, 400.0)]))
        series.append(dict(job=job, L=L)); pos_h.append(8.2 - 0.03 * k); pos_x.append(118.0 + 0.3 * k)
    row = dict(label="A1N-A1H", resn=1, cls="traced", pos_h=pos_h, pos_x=pos_x, height=[400.0, 380.0, 360.0])
    d = os.path.join(proj, "PheasantNMR", "autocsp", "csp-test")
    os.makedirs(d)
    json.dump(dict(series=series, rows=[row], P=80.0, typical_height=400.0, global_fit={}), open(os.path.join(d, "result.json"), "w"))
    S = C.strips(proj, "csp-test", "A1N-A1H")
    assert [s["ok"] for s in S["spectra"]] == [True, True, True] and S["window"]["x"][0] < 118.0 < S["window"]["x"][1]
    sp = S["spectra"][2]
    a = np.array(sp["data"]).reshape(sp["rows"], sp["cols"])
    r, c = np.unravel_index(np.argmax(a), a.shape)
    assert abs(sp["x_hi"] - r * sp["dx"] - pos_x[2]) < 0.4 and abs(sp["h_hi"] - c * sp["dh"] - pos_h[2]) < 0.05
    assert a.max() >= S["base"]                                              # the peak is above the lowest contour
    wide = C.strips(proj, "csp-test", "A1N-A1H", zoom=3)
    assert wide["window"]["x"][1] - wide["window"]["x"][0] > 2 * (S["window"]["x"][1] - S["window"]["x"][0])
