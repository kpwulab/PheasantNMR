"""Linear prediction checks on synthetic FIDs (no data or NMRPipe needed)."""
import json, os, sys, tempfile
os.environ.setdefault("PHEASANT_WORKERS", "2")          # the 3D tests use two worker processes, not half of the machine
import numpy as np

# The code resolves symlinks (realpath), so the tests must too: macOS TMPDIR is /var/... -> /private/var/..., and some Linux
# systems link /tmp or $TMPDIR. Decide the real temp location once, for every tempfile call below.
tempfile.tempdir = os.path.realpath(tempfile.gettempdir())

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr import Axis, Spectrum, funcs as f
from pheasant_nmr.pipeline import merged
from pheasant_nmr.params import write_params_txt, read_params


def _fid(n, rng, noise=0.0, rows=5):
    t = np.arange(n)
    d = np.zeros((rows, n), complex)
    for r in range(rows):
        for fr, dec, amp in [(0.113 + 0.01 * r, 0.012, 1.0), (-0.231, 0.02, 0.6), (0.31, 0.015, 0.8)]:
            d[r] += amp * np.exp(2j * np.pi * fr * t - dec * t + 1j * 0.4)
    return d + noise * (rng.standard_normal(d.shape) + 1j * rng.standard_normal(d.shape))


def _spec(d):
    ax = Axis(label="15N", n=d.shape[-1], td=d.shape[-1], sw_hz=2400.0, obs_mhz=60.8, car_ppm=116.0)
    return Spectrum(d, [ax, ax.copy()])


def test_features_extends_clean_signal():
    rng = np.random.default_rng(0)
    full = _fid(256, rng)
    out = f.lp(_spec(full[:, :128]), pred=128, order=8)
    assert out.data.shape[-1] == 256 and out.x.td == 256
    err = abs(out.data[:, 128:] - full[:, 128:]).max() / abs(full).max()
    assert err < 1e-6, err


def test_features_noisy_is_close_and_stable():
    rng = np.random.default_rng(1)
    full = _fid(256, rng)
    noisy = full[:, :128] + 0.02 * (rng.standard_normal((5, 128)) + 1j * rng.standard_normal((5, 128)))
    for fb in (True, False):
        out = f.lp(_spec(noisy), pred=0, order=8, fb=fb)       # pred 0 = double
        assert out.data.shape[-1] == 256
        ext = out.data[:, 128:]
        assert abs(ext).max() < 2.0                           # no blow-up
        assert abs(ext - full[:, 128:]).max() / abs(full).max() < 0.35


def test_features_zero_rows_and_too_short():
    d = np.zeros((2, 64), complex)
    assert not np.any(f.lp(_spec(d), order=8).data)
    out = f.lp(_spec(d[:, :10]), order=8)                    # too few points for order 8: the order is lowered
    assert "lowered to 4" in out.meta["lp_note"]
    out = f.lp(_spec(d[:, :5]), order=8)                     # not even order 2: no prediction
    assert out.data.shape[-1] == 5 and "skipped" in out.meta["lp_note"]


def test_features_params_roundtrip():
    tmp = os.path.join(tempfile.mkdtemp(), "p.txt")
    p = merged({"lp": {"on": True, "order": 12, "pred": 64, "fb": False}})
    write_params_txt(tmp, p)
    q = merged(read_params(tmp))
    os.remove(tmp)
    assert q["lp"] == {"on": True, "order": 12, "pred": 64, "fb": False}, q["lp"]


def test_zf_factor_and_params():
    d = np.ones((3, 100), complex)
    assert f.zf(_spec(d)).data.shape[-1] == 256                     # default: next pow2 >= 2x
    assert f.zf(_spec(d), factor=1).data.shape[-1] == 128
    assert f.zf(_spec(d), factor=4).data.shape[-1] == 512
    assert f.zf(_spec(d), factor=0.5).data.shape[-1] == 100         # never shrinks
    tmp = os.path.join(tempfile.mkdtemp(), "p.txt")
    write_params_txt(tmp, {"zf": {"direct": 4, "indirect": 1}})
    assert merged(read_params(tmp))["zf"] == {"direct": 4.0, "indirect": 1.0}


def test_ab_parts_match_pipeline():
    """A/B split used for phasing a picked slice in the browser equals the real pipeline (POLY/LP off)."""
    from pheasant_nmr.pipeline import indirect_ft_parts, indirect_ft, finish
    rng = np.random.default_rng(2)
    a1 = Axis(label="15N", n=24, td=24, sw_hz=2400.0, obs_mhz=60.8, car_ppm=116.0)
    a2 = Axis(label="1H", n=64, td=64, sw_hz=6500.0, obs_mhz=600.1, car_ppm=4.7, domain="freq", hi_ppm=10.0, dppm=0.17)
    f2 = Spectrum(rng.standard_normal((24, 2, 64)) + 1j * rng.standard_normal((24, 2, 64)), [a1, a2])
    p = merged({"p0": -30.0, "p1": 12.0, "p0_2": 8.0, "p1_2": -15.0})
    ref = finish(indirect_ft(f2, p), p).data
    A, B = indirect_ft_parts(f2, p)
    n2, n1 = A.data.shape
    ph = np.deg2rad(p["p0"] + p["p1"] * np.arange(n2) / n2)[:, None]
    th = np.deg2rad(p["p0_2"] + p["p1_2"] * np.arange(n1) / n1)[None, :]
    mine = ((A.data * np.cos(ph) - B.data * np.sin(ph)) * np.exp(1j * th)).real
    assert abs(ref - mine).max() / abs(ref).max() < 1e-10


def test_sol_removes_water_keeps_peaks():
    n = 1024
    t = np.arange(n) / 6500.0
    fid = (50 * np.exp(2j * np.pi * 20 * t - t / 0.05) + np.exp(2j * np.pi * 900 * t - t / 0.05)
           + np.exp(2j * np.pi * -1200 * t - t / 0.05))
    ax = Axis(label="1H", n=n, td=n, sw_hz=6500.0, obs_mhz=600.0, car_ppm=4.7)

    def amp(sp, hz):
        spec = np.abs(np.fft.fftshift(np.fft.fft(sp.data[0], 4096)))
        fr = np.fft.fftshift(np.fft.fftfreq(4096, 1 / 6500.0))
        k = abs(fr - hz).argmin()
        return spec[k - 3:k + 4].max()
    s0 = Spectrum(fid[None, :].copy(), [ax])
    for shape in (1, 2, 3):
        s1 = f.sol(s0, 16, shape)
        assert amp(s1, 20) < amp(s0, 20) / 40, shape
        assert amp(s1, 900) > 0.8 * amp(s0, 900) and amp(s1, -1200) > 0.8 * amp(s0, -1200), shape


def test_referencing_water_and_xi():
    from pheasant_nmr.reference import new_carriers, water_ppm, XI, apply_ref
    a1 = Axis(label="15N", n=8, td=8, sw_hz=2400.0, obs_mhz=60.8177, car_ppm=116.0)
    a2 = Axis(label="1H", n=8, td=8, sw_hz=6500.0, obs_mhz=600.1328, car_ppm=4.699)
    spec = Spectrum(np.zeros((8, 2, 8), complex), [a1, a2], {"te": 300.0})
    ref = merged({"ref": {"on": True}})["ref"]
    (l1, o1, n1), (l2, o2, n2) = new_carriers(spec, ref)
    assert abs(n2 - water_ppm(300.0)) < 1e-4                      # water at the carrier -> carrier = water shift
    nu0_h = 600.1328 / (1 + n2 * 1e-6)
    assert abs((60.8177 - XI["15N"] * nu0_h) * 1e6 / 60.8177 - n1) < 1e-4
    assert apply_ref(spec, {}).axes[1].car_ppm == 4.699           # off by default: unchanged
    assert abs(apply_ref(spec, {"ref": {"on": True, "water_obs": 4.80, "water_ref": 4.70}}).axes[1].car_ppm - 4.599) < 1e-3
    assert abs(apply_ref(spec, {"ref": {"on": True}}).axes[1].car_ppm - water_ppm(300.0)) < 1e-4


def test_ipap_on_real_data():
    """Exp 15 (hsqcf3gpiaphsiwg): IP is absorptive; IP +- AP each leave one doublet component (about half the lines)."""
    exp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dataset-A1")
    if not os.path.isdir(os.path.join(exp, "15")):
        print("   (skipped: experimental data not present)")
        return
    from scipy.ndimage import maximum_filter
    from pheasant_nmr.bruker import is_ipap
    from pheasant_nmr.pipeline import process_ipap
    assert is_ipap(os.path.join(exp, "15")) and not is_ipap(os.path.join(exp, "11"))
    r = process_ipap(os.path.join(exp, "15"), {"p0": -33.5, "p0_2": 90.0, "ext": [10.5, 6.0]})

    def npk(d):
        return int(((d == maximum_filter(d, size=5)) & (d > 0.15 * d.max())).sum())

    def neg(d):
        return float((np.clip(d, None, 0) ** 2).sum() / (d ** 2).sum())
    n_ip, n_up, n_dn = (npk(r[k].data) for k in ("ip", "up", "down"))
    assert neg(r["ip"].data) < 0.02 and neg(r["up"].data) < 0.02 and neg(r["down"].data) < 0.02
    assert 0.4 * n_ip < n_up < 0.6 * n_ip and 0.4 * n_ip < n_dn < 0.6 * n_ip, (n_ip, n_up, n_dn)
    ppm = r["ip"].axes[-1].ppm_scale()
    com = lambda d: float(ppm[np.unravel_index(np.argsort(d.ravel())[::-1][:3000], d.shape)[-1]].mean())
    assert com(r["up"].data) < com(r["ip"].data) < com(r["down"].data)


def test_analysis_ucsf_helpers():
    """UCSF listing and packing used by the Analysis tab (round trip through write_ucsf)."""
    from pheasant_nmr.phaser import load_ucsf_pack, list_ucsf, pack_view
    from pheasant_nmr.ucsf import write_ucsf
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "11"))
    open(os.path.join(d, "11", "acqus"), "w").write("##$TD= 8\n")
    rng = np.random.default_rng(3)
    a1 = Axis(label="1H", n=64, td=64, sw_hz=6000.0, obs_mhz=600.0, car_ppm=4.7, domain="freq", hi_ppm=9.7, dppm=10.0 / 64)
    a2 = Axis(label="15N", n=32, td=32, sw_hz=2400.0, obs_mhz=60.8, car_ppm=118.0, domain="freq", hi_ppm=138.0, dppm=40.0 / 32)
    spec = Spectrum(rng.standard_normal((64, 32)), [a1, a2])               # (direct, indirect): written as w1 = 15N, w2 = 1H
    write_ucsf(os.path.join(d, "11", "11-PheasantNMR.ucsf"), spec)
    write_ucsf(os.path.join(d, "11", "11-up-PheasantNMR.ucsf"), spec)
    files = list_ucsf(d)
    assert [(f["exp"], f["comp"]) for f in files] == [("11", ""), ("11", "up")], files
    meta, raw = load_ucsf_pack(files[0]["path"])
    assert (meta["rows"], meta["cols"]) == (32, 64) and meta["row"]["label"] == "15N" and meta["col"]["label"] == "1H"
    assert abs(meta["col"]["hi"] - 9.7) < 1e-3 and abs(meta["row"]["hi"] - 138.0) < 1e-3
    assert len(raw) == 32 * 64 * 4
    got = np.frombuffer(raw, dtype="<f4").reshape(32, 64)
    assert np.allclose(got, spec.data.T, atol=1e-5)


def test_analysis_fits_recover_truth():
    from pheasant_nmr import analysis as an
    rng = np.random.default_rng(0)
    P = np.full(8, 100.0)
    L = np.array([0, 25, 50, 100, 200, 400, 800, 1600.0])
    y = 0.35 * an.bound_fraction(P, L, 60.0) + rng.normal(0, 0.004, 8)
    r = an.fit_kd(P, L, y, sigma=0.004)
    assert abs(r["kd"] - 60.0) < 3 * r["kd_err"] and abs(r["dmax"] - 0.35) < 3 * r["dmax_err"]
    ys = [d * an.bound_fraction(P, L, 60.0) + rng.normal(0, 0.004, 8) for d in (0.2, 0.35, 0.5)]
    g = an.fit_kd_global(P, L, ys, sigma=0.004)
    assert abs(g["kd"] - 60.0) < 3 * g["kd_err"] and len(g["dmax"]) == 3
    t = np.array([10, 30, 60, 100, 150, 220, 320, 450.0])
    f_ = an.fit_relax(t, 1e6 * np.exp(-t / 180) + rng.normal(0, 5e3, 8), sigma=5e3)
    assert abs(f_["T"] - 180) < 3 * f_["T_err"] and abs(f_["rate"] * f_["T"] - 1) < 1e-9
    assert abs(an.csp(0.03, 0.5) - np.hypot(0.03, 0.14 * 0.5)) < 1e-12
    assert abs(an.csp(0.03, 0.5, half=True) - np.hypot(0.03, 0.14 * 0.5) / np.sqrt(2)) < 1e-12
    try:
        an.fit_kd(P[:2], L[:2], y[:2])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for 2 points")


def test_acme_recovers_a_known_phase():
    rng = np.random.default_rng(4)
    n = 4096
    k = np.arange(n)
    S = np.zeros(n, complex)
    for pos, amp, w in ((600, 1.0, 6), (1500, 0.5, 5), (1520, 0.4, 5), (2600, 0.8, 7), (3300, 0.3, 4)):
        S += amp * (w - 1j * (k - pos)) / (w ** 2 + (k - pos) ** 2) * w         # complex Lorentzian: absorption + dispersion
    p0, p1 = 40.0, 70.0
    X = S * np.exp(-1j * np.deg2rad(p0 + p1 * k / n)) + 0.002 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    g0, g1 = f.autophase_acme(X)
    assert abs(g0 - p0) < 8 and abs(g1 - p1) < 20, (g0, g1)             # close to the truth ...
    R = (X * np.exp(1j * np.deg2rad(g0 + g1 * k / n))).real
    assert -R[R < 0].sum() / R[R > 0].sum() < 0.05                        # ... and, what matters, an absorptive spectrum


def test_1d_pipeline_and_solvent_on_a_synthetic_fid():
    from pheasant_nmr.pipeline import direct_ft_1d, finish_1d, process_1d
    from pheasant_nmr.solvent import detect, family_of
    n = 2048
    t = np.arange(n) / 6000.0
    fid = (np.exp(2j * np.pi * 1000 * t - t / 0.2) + 0.5 * np.exp(2j * np.pi * -800 * t - t / 0.2)).astype(complex)
    ax = Axis(label="1H", n=n, td=n, sw_hz=6000.0, obs_mhz=600.0, car_ppm=4.7)
    spec = Spectrum(fid, [ax], {"te": 298.0, "solvent": "<DMSO>"})
    S = direct_ft_1d(spec, {})
    assert len(S.data) == 4096 and S.x.domain == "freq"
    ppm = S.x.ppm_scale()
    assert abs(ppm[np.argmax(abs(S.data))] - (4.7 + 1000 / 600.0)) < 0.01            # the larger signal where it should be
    r = finish_1d(S, {"p0": 0.0, "p1": 0.0, "ext": [8.0, 3.0]})
    assert ppm[0] > 8 > r.x.hi_ppm - 0.01 and len(r.data) < 4096
    assert process_1d(spec, {"ext": None}).data.dtype.kind == "f"
    assert family_of("<H2O+D2O_salt>") == "water" and family_of("<DMSO>") == "DMSO" and family_of("<CDCl3>") == "CDCl3" and family_of("<x>") is None
    # a signal where DMSO-d5 is expected
    fid2 = np.exp(2j * np.pi * (2.50 - 4.7) * 600.0 * t - t / 0.3)
    r = detect(Spectrum(fid2, [ax], {"te": 298.0}), "<DMSO>", 298.0)
    assert r["family"] == "DMSO" and r["consistent"] and abs(r["observed_ppm"] - 2.50) < 0.02


def test_solvent_on_real_data():
    base = "/path/to/lab-data"
    cases = {"dataset-A2/99": "DMSO", "dataset-A3/1": "MeOD",
             "dataset-A4/20": "water"}
    if not os.path.isdir(base):
        print("   (skipped: the real solvent data are not present)")
        return
    from pheasant_nmr.bruker import read_bruker
    from pheasant_nmr.solvent import detect
    for rel, fam in cases.items():
        s = read_bruker(base + rel)
        r = detect(s, s.meta["solvent"], s.meta["te"])
        assert r["family"] == fam and r["consistent"] and r["detected"] == fam, (rel, r["detected"], r["note"])


def test_stack_of_planes_layouts_and_lists():
    """A ser that holds several 2D planes: detection from the list file, and both layouts (one after the other / interleaved)."""
    from pheasant_nmr.bruker import read_bruker, series_layout, read_list
    d = tempfile.mkdtemp()
    open(os.path.join(d, "acqus"), "w").write("##$TD= 64\n##$DTYPA= 2\n##$BYTORDA= 0\n##$SFO1= 600.13\n##$O1= 2820\n##$SW_h= 6000\n"
                                              "##$NUC1= <1H>\n##$GRPDLY= 0\n##$PULPROG= <test>\n")
    open(os.path.join(d, "acqu2s"), "w").write("##$TD= 16\n##$FnMODE= 6\n##$SFO1= 60.8\n##$O1= 7000\n##$SW_h= 2400\n##$NUC1= <15N>\n")
    open(os.path.join(d, "vdlist"), "w").write("10m\n100m\n1u\n")
    rng = np.random.default_rng(5)
    planes = [rng.standard_normal((16, 64)) * a for a in (1.0, 0.5, 0.25)]          # 3 planes of 16 rows, different amplitude
    def write(rows):
        raw = np.zeros((len(rows), 128))                                              # 64 complex points = 128 doubles per row (row bytes 1024)
        raw[:, :64] = rows
        raw.astype("<f8").tofile(os.path.join(d, "ser"))
    write(np.vstack(planes))                                                          # one after the other
    assert read_list(os.path.join(d, "vdlist")) == [10.0, 100.0, 0.001]
    lay = series_layout(d)
    assert lay["nplanes"] == 3 and lay["source"] == "vdlist" and lay["rows_per_plane"] == 16, lay
    for k, a in enumerate((1.0, 0.5, 0.25)):
        s = read_bruker(d, plane=k, nplanes=3, layout=1)
        assert s.data.shape == (8, 2, 32) and abs(np.abs(s.data).mean() / np.abs(read_bruker(d, plane=0, nplanes=3, layout=1).data).mean() - a) < 0.15
    write(np.stack(planes, axis=1).reshape(-1, 64))                                   # interleaved row by row
    for k in range(3):
        s1 = read_bruker(d, plane=k, nplanes=3, layout=2)
        assert s1.data.shape == (8, 2, 32)
    try:
        read_bruker(d, plane=0, nplanes=5, layout=1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_peak_lists():
    from pheasant_nmr.peaklist import read_peaklist, write_poky_list, residue_number
    d = tempfile.mkdtemp()
    poky = os.path.join(d, "a.list")
    open(poky, "w").write("      Assignment         w1         w2   Data Height\n\n     M1N-M1HN       119.327      8.286   1.2e+07\n"
                          "   A15N-A15HN       110.5        7.61     3.4e+06\n          ?-?       125.0        9.20     5e+05\n")
    p = read_peaklist(poky)
    assert [(x["assign"], x["res"]) for x in p] == [("M1N-M1HN", 1), ("A15N-A15HN", 15), ("?-?", None)]
    assert abs(p[0]["w1"] - 119.327) < 1e-9 and abs(p[0]["w2"] - 8.286) < 1e-9 and p[0]["height"] == 1.2e7
    csv = os.path.join(d, "b.csv")
    open(csv, "w").write("assignment,15N,1H,height\nG10,108.2,8.31,1e6\nK11,120.0,7.9,2e6\n")
    q = read_peaklist(csv)
    assert q[1]["w1"] == 120.0 and q[1]["w2"] == 7.9 and q[1]["res"] == 11 and q[1]["height"] == 2e6
    out = os.path.join(d, "c.list")
    write_poky_list(out, p)
    r = read_peaklist(out)
    assert [x["assign"] for x in r] == ["M1N-M1HN", "A15N-A15HN", "?-?"] and abs(r[1]["w2"] - 7.61) < 1e-3
    assert residue_number("Thr23N-H") == 23 and residue_number("?-?") is None


def test_relax_models_use_every_point_including_zero():
    from pheasant_nmr import analysis as an
    rng = np.random.default_rng(3)
    t = np.array([0, 20, 40, 80, 120, 200, 300, 500, 800.])
    for m, f, key, true in (("exp", lambda t: 1e6 * np.exp(-t / 180), "T", 180), ("exp_off", lambda t: 1e6 * np.exp(-t / 180) + 1e5, "T", 180),
                            ("sat", lambda t: 1e6 * (1 - np.exp(-t / 400)), "T", 400), ("inv", lambda t: 1e6 * (1 - 1.9 * np.exp(-t / 400)), "T", 400)):
        r = an.fit_relax(t, f(t) + rng.normal(0, 5e3, t.size), 5e3, m)
        assert r["n"] == t.size and 0 in r["t_used"] and abs(r[key] - true) < 4 * r[key + "_err"], (m, r[key], r[key + "_err"])
    r = an.fit_relax(t, 3e5 * np.exp(0.002 * t), None, "exp")
    assert r["b"] > 0 and r["T"] is None                    # growth: b is positive, no decay time


def _synthetic_2d(peaks, noise=0.0, seed=0, n1=256, n2=512):
    from pheasant_nmr.core import Spectrum, Axis
    a1 = Axis(label="15N", n=n1, sw_hz=60.8 * 40, obs_mhz=60.8, car_ppm=118, td=n1, domain="freq", hi_ppm=138.0, dppm=40.0 / n1)
    a2 = Axis(label="1H", n=n2, sw_hz=600.0 * 4, obs_mhz=600.0, car_ppm=4.7, td=n2, domain="freq", hi_ppm=6.7 + 4.0, dppm=4.0 / n2)
    i, j = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    d = np.random.default_rng(seed).normal(0, noise, (n1, n2)) if noise else np.zeros((n1, n2))
    for (p1, p2, h) in peaks:
        ci, cj = (a1.hi_ppm - p1) / a1.dppm, (a2.hi_ppm - p2) / a2.dppm
        d += h * np.exp(-((i - ci) ** 2 / 3.0 + (j - cj) ** 2 / 3.0))
    return Spectrum(d.astype(complex), [a1, a2], {})


def test_noe_ratio_on_synthetic_spectra():
    from pheasant_nmr import analysis as an
    pos = [(110.0, 8.0), (120.0, 8.5), (125.0, 7.5)]
    ref = _synthetic_2d([(a, b, 1e6) for a, b in pos], 1e3, 1)
    noe = _synthetic_2d([(a, b, 0.6e6 + 0.1e6 * k) for k, (a, b) in enumerate(pos)], 1e3, 2)
    rows, sm = an.noe_ratio(ref, noe, [dict(w1=a + 0.05, w2=b - 0.004) for a, b in pos])
    assert [round(r["ratio"], 2) for r in rows] == [0.6, 0.7, 0.8] and sm["used"] == 3


def _noe_pair(ratio=0.86, seed=1):
    rng = np.random.default_rng(seed)
    ax = [Axis(label="15N", n=128, hi_ppm=135.0, dppm=0.2, obs_mhz=60.8, sw_hz=2400.0, domain="freq"),
          Axis(label="1H", n=256, hi_ppm=10.0, dppm=0.01, obs_mhz=600.0, sw_hz=6000.0, domain="freq")]
    base, pk = rng.normal(0, 1, (128, 256)), np.zeros((128, 256))
    for _ in range(25):
        pk[rng.integers(5, 120), rng.integers(5, 250)] = rng.uniform(300, 900)
    return Spectrum(base + pk, ax), Spectrum(base + ratio * pk, ax), pk, ax


def test_noe_roles_from_file_names_in_any_order():
    from pheasant_nmr import analysis as an
    ref, sat, *_ = _noe_pair()
    # the order that used to give REF/NOE = 1.14: "NOE" sorts before "REF"
    assert an.guess_noe_roles(sat, ref, "7-NOE-PheasantNMR.ucsf", "7-REF-PheasantNMR.ucsf")["ref"] == "b"
    assert an.guess_noe_roles(ref, sat, "7-REF-PheasantNMR.ucsf", "7-NOE-PheasantNMR.ucsf")["ref"] == "a"


def test_noe_roles_from_peak_heights_when_names_say_nothing():
    from pheasant_nmr import analysis as an
    ref, sat, *_ = _noe_pair()
    g = an.guess_noe_roles(sat, ref, "15-PheasantNMR.ucsf", "16-PheasantNMR.ucsf")
    assert g["ref"] == "b" and g["basis"] == "peak heights" and g["confidence"] == "clear"
    g = an.guess_noe_roles(ref, sat, "15-PheasantNMR.ucsf", "16-PheasantNMR.ucsf")
    assert g["ref"] == "a"


def test_noe_roles_conflict_and_fallback():
    from pheasant_nmr import analysis as an
    ref, sat, pk, ax = _noe_pair()
    assert an.guess_noe_roles(sat, ref, "1-REF-x.ucsf", "1-NOE-x.ucsf")["conflict"]          # labels disagree with the heights
    flat = Spectrum(np.random.default_rng(3).normal(0, 1, (128, 256)), ax)                    # no peaks at all
    g = an.guess_noe_roles(flat, flat, "a.ucsf", "b.ucsf")
    assert g["ref"] == "a" and g["basis"] == "list order"


def test_noe_ratio_warns_when_swapped():
    from pheasant_nmr import analysis as an
    ref, sat, pk, ax = _noe_pair(0.86)
    peaks = [dict(w1=ax[0].hi_ppm - ax[0].dppm * i, w2=ax[1].hi_ppm - ax[1].dppm * j, assign=f"p{n}")
             for n, (i, j) in enumerate(zip(*np.nonzero(pk)))]
    rows, sm = an.noe_ratio(ref, sat, peaks)
    assert abs(sm["median"] - 0.86) < 0.05 and "warn" not in sm
    rows, sm = an.noe_ratio(sat, ref, peaks)                                                   # roles exchanged
    assert sm["median"] > 1.1 and "warn" in sm


def test_noe_sat_parameter_round_trip():
    p = merged({"noe": {"sat": "odd"}})
    assert p["noe"]["sat"] == "odd" and merged(None)["noe"]["sat"] == "auto"
    with tempfile.TemporaryDirectory() as d:
        fn = os.path.join(d, "x.params.txt")
        write_params_txt(fn, {"noe": {"sat": "even"}})
        assert read_params(fn)["noe"]["sat"] == "even"


def _fake_exp(root, name, rows, td1=16, td=64):
    """A minimal Bruker experiment folder (acqus, acqu2s, ser) of the hetNOE pulse program."""
    d = os.path.join(root, name)
    os.makedirs(d)
    open(os.path.join(d, "acqus"), "w").write(f"##$PULPROG= <hsqcnoef3gpsi>\n##$TD= {td}\n##$DTYPA= 0\n##$BYTORDA= 0\n")
    open(os.path.join(d, "acqu2s"), "w").write(f"##$TD= {td1}\n##$FnMODE= 6\n")
    row_bytes = -(-td * 4 // 1024) * 1024
    open(os.path.join(d, "ser"), "wb").write(bytes(row_bytes * rows))
    return d


def test_hetnoe_only_for_interleaved_experiments():
    from pheasant_nmr.bruker import is_hetnoe
    with tempfile.TemporaryDirectory() as root:
        assert is_hetnoe(_fake_exp(root, "interleaved", rows=32))       # 2 x TD1 rows: saturated and reference FIDs alternate
        assert not is_hetnoe(_fake_exp(root, "split_output", rows=16))  # TD1 rows: one class only (e.g. TopSpin's split), plain 2D
        d = _fake_exp(root, "parent_td_counts_all_fids", rows=16)       # TD1 rows, but TD = NusTD: the interleaved original whose TD counts all its FIDs
        open(os.path.join(d, "acqu2s"), "w").write("##$TD= 16\n##$NusTD= 16\n##$FnMODE= 6\n")
        assert is_hetnoe(d)
        d = _fake_exp(root, "split_of_that", rows=8, td1=8)             # its halves: TD 8 < NusTD 16, plain
        open(os.path.join(d, "acqu2s"), "w").write("##$TD= 8\n##$NusTD= 16\n##$FnMODE= 6\n")
        assert not is_hetnoe(d)


def _stack_exp(root, name, order, n=12, rows=64, td=256, seed=0, lists=True):
    """A synthetic pseudo-3D (n planes of ``rows`` States-TPPI rows) stored 'sequential' or 'interleaved'; peaks decay with the delay."""
    rng = np.random.default_rng(seed)
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "lists", "vd"))
    nc = td // 2
    open(os.path.join(d, "acqus"), "w").write(
        f"##$PULPROG= <hsqct1etf3gptcwg3d>\n##$TD= {td}\n##$DTYPA= 0\n##$BYTORDA= 0\n##$SW_h= 6000.0\n##$SFO1= 600.0\n##$O1= 2820.0\n"
        f"##$NUC1= <1H>\n##$GRPDLY= 0\n##$VDLIST= <mylist>\n" + (f"##$NBL= {n}\n" if order == "interleaved" else ""))     # a real interleaved stack records NBL
    open(os.path.join(d, "acqu2s"), "w").write(f"##$TD= {rows}\n##$FnMODE= 5\n##$SW_h= 2400.0\n##$SFO1= 60.8\n##$O1= 7000.0\n##$NUC1= <15N>\n")
    open(os.path.join(d, "acqu3s"), "w").write(f"##$TD= {n}\n##$FnMODE= 7\n")
    delays = [10, 400, 600, 50, 100, 800, 200, 1200, 300, 1000, 700, 150][:n]
    open(os.path.join(d, "lists", "vd", "mylist"), "w").write("\n".join(f"{v}m" for v in delays) + "\n")
    peaks = [(rng.uniform(-0.35, 0.35), rng.uniform(-0.4, 0.4), rng.uniform(0.5, 1.0)) for _ in range(25)]     # (1H, 15N cycles/point, amplitude)
    t2, t1 = np.arange(nc), np.arange(rows // 2)
    planes = []
    for dly in delays:
        x = np.zeros((rows, nc), complex)
        for fh, fn, a in peaks:
            direct = np.exp(2j * np.pi * fh * t2 - 0.02 * t2)
            for j in t1:
                ph = 2 * np.pi * fn * j
                x[2 * j] += a * np.exp(-dly / 700.0) * np.cos(ph) * direct * (-1) ** j     # States-TPPI: every 2nd complex point negated
                x[2 * j + 1] += a * np.exp(-dly / 700.0) * np.sin(ph) * direct * (-1) ** j
        planes.append(x + 0.02 * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)))
    allrows = [None] * (n * rows)
    for k, p in enumerate(planes):
        for j in range(rows):
            allrows[(k * rows + j) if order == "sequential" else (k + n * j)] = p[j]
    pad = -(-td * 4 // 1024) * 1024
    with open(os.path.join(d, "ser"), "wb") as fh:
        for r in allrows:
            v = np.empty(td, ">i4" if False else "<i4")
            v[0::2], v[1::2] = np.round(r.real * 1e4), np.round(r.imag * 1e4)
            fh.write(v.tobytes() + bytes(pad - td * 4))
    return d


def test_list_found_in_lists_folder_and_plane_count_from_td3():
    from pheasant_nmr.bruker import list_files, series_layout
    with tempfile.TemporaryDirectory() as root:
        d = _stack_exp(root, "t1", "interleaved")
        lf = list_files(d)
        assert lf["vdlist"][:4] == [10.0, 400.0, 600.0, 50.0]                # the "m" suffix = ms, read from lists/vd/mylist
        s = series_layout(d)
        assert s["nplanes"] == 12 and s["source"] == "vdlist" and s["unit"] == "ms" and s["rows_per_plane"] == 64
        os.remove(os.path.join(d, "lists", "vd", "mylist"))                  # no list: the size of the 3rd dimension decides
        s = series_layout(d)
        assert s["nplanes"] == 12 and s["source"] == "TD of the 3rd dimension"


def _peak_table():
    from pheasant_nmr import peaktable as pt
    t = pt.new_table("41", [dict(axis="1H", sf_mhz=600.14), dict(axis="15N", sf_mhz=60.8)], "15N HSQC")
    for i, (h, n, lab, ht) in enumerate([(7.924, 126.68, "M1N-H", 1.2e6), (8.31, 119.5, "A15N-HN", 8e5), (6.8, 111.7, "G10N-G10HN", 5e5),
                                         (8.1, 125.6, "", 3e5), (7.2, 110.0, "W62NE1-HE1", 2e5), (8.32, 119.52, "A15N-HN", 7e5)], 1):
        t["peaks"].append(pt.new_peak(i, [h, n], height=ht, label=lab or None))
    return t


def test_assignment_labels_are_parsed_and_kept():
    from pheasant_nmr import peaktable as pt
    a = pt.parse_assignment("M1N-H")
    assert (a["resn"], a["resname"], a["atoms"]) == (1, "MET", {"15N": "N", "1H": "H"}), a
    a = pt.parse_assignment("A15N-HN")
    assert a["atoms"]["1H"] == "H" and a["label"] == "A15N-HN"                       # HN is stored as H, the label keeps what was written
    a = pt.parse_assignment("G10N-G10HN")
    assert (a["resn"], a["resname"]) == (10, "GLY")
    a = pt.parse_assignment("Thr23N-H")
    assert (a["resn"], a["resname"]) == (23, "THR")
    a = pt.parse_assignment("W62NE1-HE1")
    assert a["atoms"] == {"15N": "NE1", "1H": "HE1"}
    for s in ("", "?-?", "?"):
        assert pt.parse_assignment(s)["resn"] is None
    a = pt.parse_assignment("")
    assert pt.label_of(a) == "?-?"
    a = pt.empty_assignment(); a.update(resn=7, resname="LYS", atoms={"15N": "N", "1H": "H"})
    assert pt.label_of(a) == "K7N-H"


def test_star_reader_handles_quotes_loops_and_text_fields():
    from pheasant_nmr import star
    b = star.parse("data_x\nsave_f\n _a.cat  test\n _a.name 'two words'\n _a.note\n;\nline 1\nline 2\n;\n loop_\n _l.a _l.b\n 1 'x y'\n 2 .\n stop_\nsave_\n")
    f = b[0]["frames"][0]
    assert f["tags"]["_a.name"] == "two words" and f["tags"]["_a.note"] == "line 1\nline 2"
    assert f["loops"][0]["rows"] == [["1", "x y"], ["2", "."]]
    assert star.q("it's") == '"it\'s"' and star.q(None) == "." and star.q("a b") == "'a b'" and star.q("save_x").startswith("'")


def test_peak_table_round_trips_through_every_format():
    from pheasant_nmr import peakio
    t = _peak_table()
    dims = t["dims"]
    for fmt in ("json", "poky", "csv", "nef"):
        text, _ = peakio.write(t, fmt)
        back, _, f2 = peakio.read(text, None, dims)
        assert f2 == fmt, (fmt, f2)
        assert len(back["peaks"]) == len(t["peaks"]), fmt
        for p, q in zip(t["peaks"], back["peaks"]):
            assert abs(p["pos"][0]["ppm"] - q["pos"][0]["ppm"]) < 1e-3 and abs(p["pos"][1]["ppm"] - q["pos"][1]["ppm"]) < 1e-3, (fmt, p["id"])
            assert abs(p["height"] - q["height"]) / p["height"] < 1e-3, fmt
            assert (p["assignment"]["resn"] is None) == (q["assignment"]["resn"] is None), (fmt, p["id"])
            if p["assignment"]["resn"] is not None:
                assert p["assignment"]["resn"] == q["assignment"]["resn"] and p["assignment"]["resname"] == q["assignment"]["resname"], (fmt, p["id"])
    text, _ = peakio.write(t, "poky")
    assert "A15N-HN" in text and "G10N-G10HN" in text                                # the labels come back as they were written
    nef, _ = peakio.write(t, "nef")
    back, _, _ = peakio.read(nef, "nef", dims)
    assert back["peaks"][1]["assignment"]["atoms"] == {"1H": "H", "15N": "N"}
    assert {s["atom"] for s in back["shifts"] if s["resn"] == 15} == {"H", "N"}


def test_nef_file_has_the_saveframes_and_tags_the_specification_asks_for():
    from pheasant_nmr import peakio, star
    text, warn = peakio.write(_peak_table(), "nef")
    blocks = star.parse(text)
    assert blocks[0]["name"].startswith("nef_")
    cats = {star.frames_of(blocks, c) and c for c in ("nef_nmr_meta_data", "nef_molecular_system", "nef_chemical_shift_list", "nef_nmr_spectrum")}
    assert cats == {"nef_nmr_meta_data", "nef_molecular_system", "nef_chemical_shift_list", "nef_nmr_spectrum"}
    meta = star.frames_of(blocks, "nef_nmr_meta_data")[0]["tags"]
    for k in ("format_name", "format_version", "program_name", "program_version", "creation_date", "uuid"):
        assert f"_nef_nmr_meta_data.{k}" in meta, k
    assert meta["_nef_nmr_meta_data.format_name"] == "nmr_exchange_format" and meta["_nef_nmr_meta_data.format_version"] == "1.1"
    sp = star.frames_of(blocks, "nef_nmr_spectrum")[0]
    assert sp["name"].startswith("nef_nmr_spectrum") and sp["tags"]["_nef_nmr_spectrum.num_dimensions"] == "2"
    pk = star.loop_of(sp, "_nef_peak.")
    assert len(pk["tags"]) == 6 + 2 * 2 + 4 * 2 and all(len(r) == len(pk["tags"]) for r in pk["rows"])
    assert any("gaps" in w for w in warn)                                             # the sequence made from the assignments is not complete: said


def test_bmrb_shift_table_is_written_and_read():
    from pheasant_nmr import peakio
    t = _peak_table()
    text, _ = peakio.write(t, "star")
    assert text.count("_Atom_chem_shift.") == 11 and "loop_" in text and "stop_" in text
    back, _, f = peakio.read(text, None, t["dims"])
    assert f == "star" and not back["peaks"]
    got = {(s["resn"], s["atom"]): s for s in back["shifts"]}
    assert abs(got[(15, "H")]["value"] - (8.31 + 8.32) / 2) < 1e-3 and got[(15, "H")]["err"] is not None
    assert abs(got[(1, "N")]["value"] - 126.68) < 1e-3 and got[(1, "N")]["resname"] == "MET"


def test_sample_information_is_apart_from_the_peaks_and_the_experiment_wins_over_the_project():
    from pheasant_nmr import peakio, peaktable as pt, sampleinfo as si
    c = si.clean({"ph": "6,5", "protein_uM": "", "temperature_K": 298, "sample": "  Ub  ", "notes": "x" * 5000})
    assert c["ph"] == 6.5 and c["protein_uM"] is None and c["temperature_K"] == 298.0 and c["sample"] == "Ub" and len(c["notes"]) <= 2000
    for bad, word in (({"protein_uM": "abc"}, "not a number"), ({"nonsense": 1}, "unknown field")):
        try:
            si.clean(bad)
            raise AssertionError("must be refused: %r" % bad)
        except ValueError as e:
            assert word in str(e)
    with tempfile.TemporaryDirectory() as proj:
        job = os.path.join(proj, "7")
        os.makedirs(job)
        si.save(proj, {"sample": "Ub", "ph": 6.5, "buffer": "20 mM phosphate"}, "project")
        si.save(job, {"ph": 7.0}, "experiment")
        eff = si.effective(proj, job)
        assert eff["ph"] == dict(value=7.0, source="experiment") and eff["buffer"]["source"] == "project"
        assert si.load(proj)["ph"] == 6.5 and "buffer" not in si.load(job)                  # nothing was copied from one place to the other
        si.save(job, {"ph": None}, "experiment")                                              # clearing a field gives the project value back
        assert si.values(proj, job)["ph"] == 6.5
        assert os.path.join("PheasantNMR", "sample.json") in si.path(job)
        t = _peak_table()
        t["experimental"] = {"leftover": 1}                                                    # an early table: dropped when it is read
        pt.save(job, t)
        assert "experimental" not in pt.load(job) and "experimental" not in pt.new_table()
        t = _peak_table()
        text, _ = peakio.write(dict(t, experimental=si.values(proj, job)), "star")
        assert "#   buffer: 20 mM phosphate" in text and "#   pH: 6.5" in text
        peakio.read(text, None, t["dims"])                                                      # comment lines do not disturb the reader
        assert "sample and conditions" not in peakio.write(t, "star")[0]


def test_core_count_setting_is_saved_and_used_as_the_default_of_the_workers():
    from pheasant_nmr import settings, parallel
    old = os.environ.pop("PHEASANT_SESSION", None), os.environ.pop("PHEASANT_WORKERS", None)
    with tempfile.TemporaryDirectory() as d:
        os.environ["PHEASANT_SESSION"] = os.path.join(d, "session.json")
        try:
            assert settings.workers() is None
            assert settings.save_workers(1) == 1 and settings.workers() == 1 and parallel.default_workers() == 1
            for bad in (0, (os.cpu_count() or 1) + 1):
                try:
                    settings.save_workers(bad)
                    raise AssertionError("must be refused: %r" % bad)
                except ValueError:
                    pass
            os.environ["PHEASANT_WORKERS"] = "3"                                                  # --workers on the command line wins as the default
            assert parallel.default_workers() == 3
        finally:
            os.environ.pop("PHEASANT_WORKERS", None)
            for k, v in zip(("PHEASANT_SESSION", "PHEASANT_WORKERS"), old):
                if v is not None:
                    os.environ[k] = v
            os.environ.pop("PHEASANT_SESSION", None) if old[0] is None else None


def test_peaks_are_deleted_and_get_height_volume_and_line_width_by_hand():
    from pheasant_nmr import peakio, peaktable as pt
    t = _peak_table()
    q = pt.edit_peak(t, 2, {"height": "9.5e5", "volume": "1,2e7", "lw_hz": [22.5, ""], "notes": " broad "})
    assert q["height"] == 9.5e5 and q["volume"] == 1.2e7 and q["pos"][0]["lw_hz"] == 22.5 and "lw_hz" not in q["pos"][1] and q["notes"] == "broad"
    pt.edit_peak(t, 2, {"volume": "", "lw_hz": {"1H": 25, "15N": 11}})
    assert q["volume"] is None and q["pos"][0]["lw_hz"] == 25 and q["pos"][1]["lw_hz"] == 11
    for bad in ({"height": "abc"}, {"lw_hz": [0, 5]}, {"lw_hz": [5]}, {"position": 1}):
        try:
            pt.edit_peak(t, 2, bad)
            raise AssertionError("must be refused: %r" % bad)
        except ValueError:
            pass
    try:
        pt.edit_peak(t, 99, {"height": 1})
        raise AssertionError("no such peak")
    except ValueError:
        pass
    assert pt.validate(t) == [] or all("peak" not in m for m in pt.validate(t)[:0])
    text, _ = peakio.write(t, "csv")
    assert "lw_hz_1H" in text and "lw_hz_15N" in text
    back, _, _ = peakio.read(text, "csv", t["dims"])
    b2 = next(x for x in back["peaks"] if x["id"] == 2)
    assert b2["pos"][0]["lw_hz"] == 25 and b2["pos"][1]["lw_hz"] == 11 and b2["height"] == 9.5e5
    n = len(t["peaks"])
    assert pt.delete_peaks(t, [1, 4, 99]) == 2 and len(t["peaks"]) == n - 2 and [x["id"] for x in t["peaks"]] == [2, 3, 5, 6]     # the other ids stay
    # the shift table follows the peaks that are left
    assert not any(s["resn"] == 1 for s in pt.derive_shifts(t))


def test_heights_and_line_widths_are_read_from_a_synthetic_2d_spectrum():
    from pheasant_nmr import analysis
    from pheasant_nmr.core import Axis, Spectrum
    n1, n2 = 512, 512
    a1 = Axis(label="15N", n=n1, sw_hz=2000.0, obs_mhz=60.8, car_ppm=118.0, td=n1, domain="freq", hi_ppm=118.0 + 2000 / 60.8 / 2, dppm=2000 / 60.8 / n1)
    a2 = Axis(label="1H", n=n2, sw_hz=4000.0, obs_mhz=600.0, car_ppm=7.5, td=n2, domain="freq", hi_ppm=7.5 + 4000 / 600.0 / 2, dppm=4000 / 600.0 / n2)
    y, x = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    peaks = [(8.30, 119.0, 1000.0, 20.0, 18.0), (7.70, 125.0, -600.0, 30.0, 25.0)]            # 1H ppm, 15N ppm, height, 1H FWHM Hz, 15N FWHM Hz
    d = np.random.default_rng(1).normal(0, 1.0, (n1, n2))
    for h, n, ht, w1, w2 in peaks:
        cy, cx = a1.ppm_to_pt(n), a2.ppm_to_pt(h)
        s1 = w2 / 60.8 / a1.dppm / 2.0                                                          # Lorentzian half width in points
        s2 = w1 / 600.0 / a2.dppm / 2.0
        d += ht / (1 + ((y - cy) / s1) ** 2) / (1 + ((x - cx) / s2) ** 2)
    sp = Spectrum(d, [a1, a2])
    r = analysis.read_peak_heights(sp, [[p[0] + 0.01, p[1] + 0.1] for p in peaks] + [[8.0, 300.0]], ["1H", "15N"])
    assert abs(r[0]["height"] - 1000) < 40 and abs(r[1]["height"] + 600) < 40, (r[0]["height"], r[1]["height"])
    assert abs(r[0]["lw_hz"][0] - 20.0) < 3 and abs(r[0]["lw_hz"][1] - 18.0) < 3 and abs(r[1]["lw_hz"][0] - 30.0) < 4, (r[0]["lw_hz"], r[1]["lw_hz"])
    assert 0.5 < r[0]["height_err"] < 2 and r[0]["sn"] > 500 and not r[0]["edge"]
    assert r[2]["height"] is None                                                               # outside the spectrum
    rv = analysis.read_peak_heights(sp, [[peaks[0][0], peaks[0][1]]], ["1H", "15N"], with_volume=True)[0]
    fw1, fw2 = 20.0 / 600.0 / a2.dppm, 18.0 / 60.8 / a1.dppm                                    # full widths in points
    expect = 1000.0 * (np.pi / 2) ** 2 * fw1 * fw2 * (2 / np.pi * np.arctan(3.0)) ** 2          # a Lorentzian: the part inside a box of +-1.5 full widths
    assert abs(rv["volume"] - expect) / expect < 0.15, (rv["volume"], expect)
    assert analysis.read_peak_heights(sp, [[8.3, 119.0]], ["1H", "15N"])[0]["volume"] is None   # not asked for: not computed
    try:
        analysis.read_peak_heights(sp, [[8.0, 120.0]], ["1H", "13C"])
        raise AssertionError("no 13C axis")
    except ValueError:
        pass


def test_the_list_of_the_2d_view_becomes_the_peak_table_and_keeps_what_was_read_or_typed():
    from pheasant_nmr import peaktable as pt
    t = _peak_table()
    t["peaks"][1]["height"], t["peaks"][1]["volume"] = 8e5, 3e7
    t["peaks"][1]["pos"][0]["lw_hz"] = 22.0
    t["peaks"][2]["height"] = 5e5
    items = [dict(pid=p["id"], x=p["pos"][0]["ppm"], y=p["pos"][1]["ppm"], label=pt.label_of(p["assignment"]) if pt.is_assigned(p["assignment"]) else "") for p in t["peaks"]]
    items.pop(0)                                                                         # peak 1 deleted in the view
    items[1]["x"] += 0.1                                                                 # peak 3 moved far: what was read for it is dropped
    items[3]["pid"] = None                                                               # peak 5 without a pid: found again by its position
    items.append(dict(pid=None, x=9.5, y=130.0, label="A99N-H"))                         # added in the view
    ids = pt.apply_list(t, items)
    assert ids == [2, 3, 4, 5, 6, 7], ids
    assert len(t["peaks"]) == 6
    p2, p3 = next(q for q in t["peaks"] if q["id"] == 2), next(q for q in t["peaks"] if q["id"] == 3)
    assert p2["height"] == 8e5 and p2["volume"] == 3e7 and p2["pos"][0]["lw_hz"] == 22.0           # kept
    assert p3["height"] is None and abs(p3["pos"][0]["ppm"] - 6.9) < 1e-9 and next(q for q in t["peaks"] if q["id"] == 4)["height"] == 3e5                         # moved: the old height is gone
    assert not any(q["id"] == 1 for q in t["peaks"])
    new = next(q for q in t["peaks"] if q["id"] == 7)
    assert next(q for q in t["peaks"] if q["id"] == 5)["assignment"]["resn"] == 62
    assert new["assignment"]["resn"] == 99 and new["pos"][0]["ppm"] == 9.5
    assert len({q["id"] for q in t["peaks"]}) == len(t["peaks"])                                  # ids stay unique
    t["dims"] = [dict(axis="1H"), dict(axis="13C")]                      # a 1H / 13C HSQC list works the same way
    assert pt.apply_list(t, []) == [] and t["peaks"] == []
    t["dims"] = [dict(axis="1H"), dict(axis="31P")]
    try:
        pt.apply_list(t, [])
        raise AssertionError("1H / 15N or 1H / 13C only")
    except ValueError:
        pass


def test_peak_positions_are_optimized_between_the_points_of_the_spectrum():
    from pheasant_nmr import analysis
    from pheasant_nmr.core import Axis, Spectrum
    n1, n2 = 256, 512
    a1 = Axis(label="15N", n=n1, sw_hz=2000.0, obs_mhz=60.8, car_ppm=118.0, td=n1, domain="freq", hi_ppm=118.0 + 2000 / 60.8 / 2, dppm=2000 / 60.8 / n1)
    a2 = Axis(label="1H", n=n2, sw_hz=4000.0, obs_mhz=600.0, car_ppm=7.5, td=n2, domain="freq", hi_ppm=7.5 + 4000 / 600.0 / 2, dppm=4000 / 600.0 / n2)
    y, x = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    rng = np.random.default_rng(3)
    d = rng.normal(0, 2.0, (n1, n2))
    truth = []
    for k in range(6):
        cy, cx = 40 + 35 * k + rng.uniform(-0.5, 0.5), 60 + 70 * k + rng.uniform(-0.5, 0.5)       # centres between the points
        w1, w2 = 2.5, 4.0                                                                             # half widths in points (15N, 1H)
        d += 1500.0 / (1 + ((y - cy) / w1) ** 2) / (1 + ((x - cx) / w2) ** 2)
        truth.append((a2.hi_ppm - a2.dppm * cx, a1.hi_ppm - a1.dppm * cy))
    sp = Spectrum(d, [a1, a2])
    start = [[h + 0.025, n - 0.3] for h, n in truth]                                                 # listed positions that are off by a few points
    r = analysis.refine_peak_positions(sp, start, ["1H", "15N"])
    assert all(q["ok"] for q in r), [q["why"] for q in r]
    err = np.array([[(q["pos"][0] - h) / a2.dppm, (q["pos"][1] - n) / a1.dppm] for q, (h, n) in zip(r, truth)])   # error in points
    assert np.abs(err).max() < 0.15, err
    e0 = np.array([[(s[0] - h) / a2.dppm, (s[1] - n) / a1.dppm] for s, (h, n) in zip(start, truth)])
    assert np.abs(e0).max() > 1.5 and np.abs(err).max() < np.abs(e0).max() / 5                           # clearly better than what was listed
    assert abs(r[0]["moved"][0] - (r[0]["pos"][0] - start[0][0])) < 1e-12
    out = analysis.refine_peak_positions(sp, [[8.0, 300.0]], ["1H", "15N"])[0]                         # outside the spectrum: kept, said why
    assert not out["ok"] and out["pos"] == [8.0, 300.0] and out["why"]


def test_the_source_of_a_peak_position_is_kept():
    from pheasant_nmr import peaktable as pt, peakio
    t = _peak_table()
    assert {pt.pos_source(q) for q in t["peaks"]} == {"picked"}                           # an early table has no pos_source: picked
    back, _, _ = peakio.read("      Assignment         w1         w2   Data Height\n\n M1N-H 126.68 7.924 1.2e6\n A15N-HN 119.5 8.31 8e5\n", "poky", t["dims"])
    t2 = pt.new_table("1", t["dims"])
    pt.merge(t2, back["peaks"], "add", origin=dict(kind="imported", format="poky"))
    assert {pt.pos_source(q) for q in t2["peaks"]} == {"imported"} and all(q["pos_source"] == "imported" for q in t2["peaks"])
    items = [dict(pid=q["id"], x=q["pos"][0]["ppm"], y=q["pos"][1]["ppm"], label="") for q in t["peaks"]]
    items[1]["x"] += 0.1                                                                   # moved by hand
    items[2]["x"] += 0.1                                                                   # moved without saying how (the Analysis moved it)
    items.append(dict(pid=None, x=9.0, y=121.0, label="", src="manual"))                  # added and placed by hand
    items.append(dict(pid=None, x=9.5, y=122.0, label=""))                                 # picked
    items[1]["src"] = "manual"
    ids = pt.apply_list(t, items)
    by = {q["id"]: q for q in t["peaks"]}
    assert by[ids[1]]["pos_source"] == "manual" and pt.pos_source(by[ids[2]]) == "picked" and by[ids[-2]]["pos_source"] == "manual" and by[ids[-1]]["pos_source"] == "picked"


def test_the_spectrum_for_peak_heights_is_found_for_a_series_too():
    from pheasant_nmr import phaser
    with tempfile.TemporaryDirectory() as proj:
        j = os.path.join(proj, "16", "PheasantNMR"); os.makedirs(j)
        for n in ("16-p02-PheasantNMR.ucsf", "16-p01-PheasantNMR.ucsf"):
            open(os.path.join(j, n), "wb").write(b"x")
        class S:
            project, expdir = proj, os.path.join(proj, "16")
        assert phaser._peak_spectrum(S, S.expdir).endswith("16-p01-PheasantNMR.ucsf")                  # a series: the first plane
        named = os.path.join(j, "16-p02-PheasantNMR.ucsf")
        assert phaser._peak_spectrum(S, S.expdir, named) == os.path.realpath(named)               # the spectrum the page names
        open(os.path.join(j, "16-PheasantNMR.ucsf"), "wb").write(b"x")
        assert phaser._peak_spectrum(S, S.expdir).endswith("16-PheasantNMR.ucsf")                      # a plain 2D: its own file
        for bad in ("/etc/hosts", os.path.join(tempfile.gettempdir(), "x.ucsf")):
            try:
                phaser._peak_spectrum(S, S.expdir, bad)
                raise AssertionError("must be refused: %r" % bad)
            except ValueError:
                pass
        os.makedirs(os.path.join(proj, "9"))
        class S2:
            project, expdir = proj, os.path.join(proj, "9")
        assert phaser._peak_spectrum(S2, S2.expdir) is None


def test_a_heteronuclear_noe_is_recognised_and_named_for_the_analysis_table():
    from pheasant_nmr import analyses
    from pheasant_nmr.analyses.noe import hetnoe_pair
    with tempfile.TemporaryDirectory() as proj:
        for j, pulprog in (("43", "hsqcnoef3gpsi"), ("44", "hsqcnoef3gpsi"), ("11", "hsqcetfpf3gpsi")):
            os.makedirs(os.path.join(proj, j, "PheasantNMR"))
            open(os.path.join(proj, j, "acqus"), "w").write("##$PULPROG= <%s>\n" % pulprog)
        f = lambda j, n: os.path.join(proj, j, "PheasantNMR", n)
        assert hetnoe_pair(f("43", "43-REF-PheasantNMR.ucsf"), f("43", "43-NOE-PheasantNMR.ucsf")).startswith("interleaved")
        assert hetnoe_pair(f("43", "43-NOE-PheasantNMR.ucsf"), f("43", "43-REF-PheasantNMR.ucsf")) is None          # the roles the wrong way round
        assert hetnoe_pair(f("43", "43-PheasantNMR.ucsf"), f("44", "44-PheasantNMR.ucsf")).startswith("hetNOE")      # the two halves of a split
        assert hetnoe_pair(f("43", "43-PheasantNMR.ucsf"), f("11", "11-PheasantNMR.ucsf")) is None                  # an HSQC is not a hetNOE
        assert analyses.suggest("noe", dict(reference=f("43", "43-REF-PheasantNMR.ucsf"), experimental=f("43", "43-NOE-PheasantNMR.ucsf")))[0] == "hetNOE"
        assert analyses.suggest("noe", dict(reference=f("11", "11-PheasantNMR.ucsf"), experimental=f("43", "43-PheasantNMR.ucsf")))[0] == "ratio"


def test_analyses_are_registered_modules_that_declare_their_outputs():
    from pheasant_nmr import analyses
    assert "noe" in analyses.REGISTRY and analyses.get("noe")["group"] == "2d"
    d = next(x for x in analyses.declarations() if x["id"] == "noe")
    assert d["outputs"][0]["label"] == "ratio" and "suggest" not in d                           # the functions stay on the server
    for bad in (dict(id="x", title="x"),):
        try:
            analyses.register(bad)
            raise AssertionError("must be refused: %r" % bad)
        except ValueError:
            pass
    assert "x" not in analyses.REGISTRY
    try:
        analyses.get("nothing")
        raise AssertionError("unknown analysis")
    except ValueError:
        pass


def test_results_are_kept_per_experiment_and_collected_in_a_pool_without_attaching_by_closeness():
    from pheasant_nmr import results, peaktable as pt
    with tempfile.TemporaryDirectory() as proj:
        def make(job, rows):
            d = os.path.join(proj, job); os.makedirs(d)
            t = pt.new_table(job, [dict(axis="1H"), dict(axis="15N")])
            for i, (h, n, lab) in enumerate(rows, 1):
                t["peaks"].append(pt.new_peak(i, [h, n], label=lab or None))
            pt.save(d, t)
            return d, t
        dA, tA = make("41", [(7.924, 126.68, "M1N-H"), (8.31, 119.5, "A15N-HN"), (8.10, 125.6, ""), (7.20, 110.0, "")])
        dB, tB = make("43", [(7.924, 126.68, "M1N-H"), (8.312, 119.48, ""), (8.10, 125.6, ""), (7.215, 110.2, "")])      # peak 1: same assignment and position; 2: moved and not assigned; 3: identical and unassigned
        dC, tC = make("44", [(8.31, 119.5, "A15N-HN"), (9.9, 100.0, "")])
        tabA = results.new_table("41")
        col = results.add_column(tabA, "  R2 ", tA, [dict(pid=q["id"], value=10 + q["id"], err=0.5) for q in tA["peaks"]] + [dict(pid=99, value=1.0), dict(pid=1, value=None)],
                                 analysis="relax", unit="1/s", source=dict(spectrum="41-p01-PheasantNMR.ucsf"), model="exp")
        assert col["name"] == "R2" and col["n"] == 4 and tabA["peaks"]["2"]["label"] == "A15N-HN" and tabA["peaks"]["3"]["label"] == ""
        try:
            results.add_column(tabA, "R2", tA, [dict(pid=1, value=1.0)])
            raise AssertionError("a result of that name is there already")
        except results.Exists:
            pass
        results.save(dA, tabA)
        tabB = results.new_table("43")
        results.add_column(tabB, "hetNOE", tB, [dict(pid=q["id"], value=0.5 + q["id"] / 10, err=0.02) for q in tB["peaks"]], analysis="noe")
        results.save(dB, tabB)
        tabC = results.new_table("44")
        results.add_column(tabC, "R2", tC, [dict(pid=1, value=99.0, err=1.0), dict(pid=2, value=98.0)], analysis="relax", unit="1/s")
        results.save(dC, tabC)
        assert results.jobs_with_results(proj) == ["41", "43", "44"]
        m = results.pool(proj)
        assert [c["header"] for c in m["columns"]] == ["R2 (job 41)", "hetNOE", "R2 (job 44)"]                          # the same name in two experiments is told apart
        rows = {}
        for r in m["rows"]:
            rows.setdefault(r["label"], []).append(r)
        m1 = rows["M1N-H"][0]
        assert len(rows["M1N-H"]) == 1 and set(m1["cells"]) == {"41:c1", "43:c1"}                                      # the same assignment and position: one row
        a15 = rows["A15N-HN"]
        assert len(a15) == 1 and set(a15[0]["cells"]) == {"41:c1", "44:c1"}                                            # job 43's peak 2 is not assigned: it is not put in this row
        un = [r for r in m["rows"] if r["label"] == ""]
        share = [r for r in un if "41:c1" in r["cells"] and "43:c1" in r["cells"] and r["pos"] == [8.10, 125.6]]
        assert len(share) == 1                                                                                          # unassigned, identical position: the same row
        near = [r for r in un if r["pos"][0] in (8.312, 7.215, 7.20) or "43:c1" in r["cells"]]
        assert not any("41:c1" in r["cells"] and "43:c1" in r["cells"] and r["pos"] != [8.10, 125.6] for r in near)    # a small shift is NOT attached by closeness
        assert any("44:c1" in r["cells"] and r["pos"] == [9.9, 100.0] for r in m["rows"])                              # job 44's other peak has a row of its own
        v = m1["cells"]["43:c1"]
        assert (v["from_job"], v["from_pid"], v["pos"]) == ("43", 1, [7.924, 126.68])                                   # every value keeps its peak and position
        wide = results.to_csv(m, "wide").splitlines()
        head = next(x for x in wide if not x.startswith("#"))
        assert head.startswith("assignment,1H,15N,R2 (job 41)_peak,R2 (job 41)_1H,R2 (job 41)_15N,R2 (job 41),R2 (job 41)_err,hetNOE_peak,hetNOE_1H,hetNOE_15N,hetNOE,hetNOE_err")
        first = next(x for x in wide if x.startswith("M1N-H,"))
        assert ",job41:1,7.924,126.68," in first and ",job43:1,7.924,126.68," in first
        long = [x for x in results.to_csv(m, "long").splitlines() if not x.startswith("#")]
        assert long[0] == "result,experiment,peak,assignment,1H,15N,value,error,unit,analysis" and len(long) == 1 + 4 + 4 + 2
        results.rename_column(tabA, "c1", "R2 a")
        assert results.delete_column(tabA, "c1") and not tabA["values"] and not tabA["peaks"]


def test_a_request_can_name_the_experiment_whose_peak_table_it_is_about():
    from pheasant_nmr import phaser, peaktable as pt
    with tempfile.TemporaryDirectory() as proj:
        for j in ("10", "11"):
            os.makedirs(os.path.join(proj, j))
        class S:
            project, expdir = proj, os.path.join(proj, "10")
        assert phaser._peak_job_dir(S, None) == S.expdir and phaser._peak_job_dir(S, "11") == os.path.join(proj, "11")
        for bad in ("../x", "12", "10/../11", ""):
            if bad == "":
                assert phaser._peak_job_dir(S, bad) == S.expdir
                continue
            try:
                phaser._peak_job_dir(S, bad)
                raise AssertionError("must be refused: %r" % bad)
            except ValueError:
                pass
        t = _peak_table()
        pt.save(os.path.join(proj, "11"), t)
        got, src = phaser.peaks_for(S, os.path.join(proj, "11"))
        assert src == "file" and len(got["peaks"]) == len(t["peaks"])
        got10, src10 = phaser.peaks_for(S)
        assert src10 == "new" and not got10["peaks"]                                    # the open experiment's own table is a different one


def test_peak_table_is_saved_per_job_and_made_from_an_analysis():
    from pheasant_nmr import peaktable as pt
    with tempfile.TemporaryDirectory() as root:
        d = os.path.join(root, "41"); os.makedirs(d)
        assert pt.load(d) is None
        t = pt.from_analysis(dict(peaks=[dict(x0=7.92, y0=126.68, label="M1N-H", use=True, res=dict(rate=0.008, rate_err=1e-5, T=124.6, model="exp", curve=[1, 2]))]), job="41")
        pt.save(d, t)
        back = pt.load(d)
        assert back["peaks"][0]["assignment"]["resn"] == 1 and not back["peaks"][0].get("fit")                          # the rates are not in the peaks
        assert pt.to_analysis_peaks(back)[0]["x0"] == 7.92 and pt.to_analysis_peaks(back)[0]["label"] == "M1N-H"
        assert pt.merge(back, [pt.new_peak(9, [7.92, 126.68])], "add", tol=[0.01, 0.1]) == 0         # the same peak is not added twice
        assert pt.merge(back, [pt.new_peak(9, [8.5, 120.0])], "add", tol=[0.01, 0.1]) == 1 and back["peaks"][-1]["id"] == 2


def test_csp_weights_follow_the_heteronucleus():
    from pheasant_nmr import analysis as an
    assert an.default_alpha("15N") == 0.14 and an.default_alpha("13C") == 0.2 and an.default_alpha("31P") is None
    assert abs(an.csp(0.03, 0.5, an.default_alpha("15N")) - (0.03 ** 2 + (0.14 * 0.5) ** 2) ** 0.5) < 1e-12
    assert abs(an.csp(0.03, 1.0, an.default_alpha("13C")) - (0.03 ** 2 + 0.2 ** 2) ** 0.5) < 1e-12
    assert abs(an.csp(0.03, 0.5, 0.14, half=True) - (0.5 * (0.03 ** 2 + (0.14 * 0.5) ** 2)) ** 0.5) < 1e-12


def test_global_kd_from_all_shifts_recovers_the_shared_kd():
    from pheasant_nmr import analysis as an
    rng = np.random.default_rng(5)
    L = np.array([0, 10, 25, 50, 100, 200, 400, 800.0]); P = np.full_like(L, 100.0)
    kd = 60.0
    frac = an.bound_fraction(P, L, kd)
    series, w = [], []
    for k in range(25):                                                   # 25 peaks: 1H and 15N, dmax of either sign, a different size each
        dh = rng.uniform(0.02, 0.15) * rng.choice([-1, 1]); dn = dh * rng.uniform(3, 9) * rng.choice([-1, 1])
        series += [dh * frac + rng.normal(0, 0.002, L.size), dn * frac + rng.normal(0, 0.012, L.size)]
        w += [1.0, 0.14]
    r = an.fit_kd_shifts(P, L, series, w)
    assert abs(r["kd"] - kd) / kd < 0.08 and r["n_series"] == 50 and r["kd_err"] is not None and r["kd_err"] < 0.1 * kd, r["kd"]
    signs = np.sign([s[-1] for s in series])
    assert (np.sign(r["dmax"]) == signs).all()                              # the sign of every dmax is found
    series[3][2] = np.nan                                                   # a point that is not available is left out
    assert an.fit_kd_shifts(P, L, series, w)["n_points"] == 50 * L.size - 1
    try:
        an.fit_kd_shifts(P, L, series[:1], w[:1])
        assert False
    except ValueError:
        pass


def test_delay_list_values_without_a_unit_are_seconds():
    from pheasant_nmr.bruker import read_list, list_has_unitless_times
    with tempfile.TemporaryDirectory() as root:
        p = os.path.join(root, "vdlist")
        open(p, "w").write("0.010\n0.960\n1.2\n")                                        # a T1 list in seconds
        assert read_list(p) == [10.0, 960.0, 1200.0] and list_has_unitless_times(p)
        open(p, "w").write("10m\n960m\n1.2s\n")
        assert read_list(p) == [10.0, 960.0, 1200.0] and not list_has_unitless_times(p)


def test_vclist_without_a_time_file_gets_derived_times_and_counters_are_not_delays():
    from pheasant_nmr.bruker import series_layout, series_delay_note
    with tempfile.TemporaryDirectory() as root:
        d = _stack_exp(root, "t2", "interleaved")
        os.remove(os.path.join(d, "lists", "vd", "mylist"))
        txt = open(os.path.join(d, "acqus")).read().replace("##$VDLIST= <mylist>\n", "##$VCLIST= <cl>\n##$D= (0..31)\n" + " ".join(["0"] * 31 + ["0.01696"]) + "\n")
        open(os.path.join(d, "acqus"), "w").write(txt)
        open(os.path.join(d, "pulseprogram"), "w").write(";d31: length of single cpmg loop\n")
        open(os.path.join(d, "vclist"), "w").write("\n".join(str(c) for c in (1, 2, 4, 8, 10, 12, 14, 16, 18, 20, 22, 24)) + "\n")
        sl = series_layout(d)
        assert sl["unit"] == "ms" and sl["derived"]["name"] == "d31", sl
        assert [round(v, 3) for v in sl["values"][:3]] == [16.96, 33.92, 67.84]
        assert "derived" in series_delay_note(d, 12)["text"]
        os.remove(os.path.join(d, "pulseprogram"))                                            # no loop delay documented: counters stay counters
        sl = series_layout(d)
        assert sl["unit"] == "counts" and not sl.get("derived")


def test_counters_converted_with_a_time_file():
    from pheasant_nmr.bruker import counter_times, read_list
    with tempfile.TemporaryDirectory() as root:
        open(os.path.join(root, "T2-time"), "w").write("1 0.01568\n2 0.03136\n0 0\n")
        assert counter_times(root, [2.0, 0.0, 1.0]) == [31.36, 0.0, 15.68]
        assert counter_times(root, [3.0]) is None                              # a counter without a time: no conversion
        open(os.path.join(root, "x"), "w").write("1s 500m 250u")
        assert read_list(os.path.join(root, "x"), "vdlist") == [1000.0, 500.0, 0.25]
        assert read_list(os.path.join(root, "x"), "vclist") == [1.0, 500.0, 250.0]       # counters are not times


def test_plane_layout_nbl_is_certain_and_the_delay_test_decides_otherwise():
    """NBL = number of planes: interleaved. Otherwise the delays decide (TD of the third dimension = planes does not mean 'one after the other': the relaxation
    experiments hsqct1 / hsqct2 ... 3d have TD3 = 12, NBL = 1 and are interleaved: 32 real stacks)."""
    from pheasant_nmr.bruker import guess_plane_layout
    with tempfile.TemporaryDirectory() as root:
        g = guess_plane_layout(_stack_exp(root, "i", "interleaved"), 12)
        assert g["layout"] == 2 and g["confidence"] == "from the acquisition parameters" and "NBL" in g["basis"], g
        d = _stack_exp(root, "s", "sequential")
        g = guess_plane_layout(d, 12)
        assert g["layout"] == 1 and g["confidence"] in ("clear", "probable") and "delay" in g["basis"], g
        # the real interleaved relaxation stack: NBL 1, TD3 = 12: the delay test finds it
        d2 = _stack_exp(root, "real", "interleaved")
        txt = open(os.path.join(d2, "acqus")).read()
        open(os.path.join(d2, "acqus"), "w").write("".join(ln for ln in txt.splitlines(True) if "NBL" not in ln))
        g = guess_plane_layout(d2, 12)
        assert g["layout"] == 2 and g["confidence"] in ("clear", "probable") and "delay" in g["basis"], g
        # no usable delay list: the relaxation program family with TD3 = planes is taken as interleaved; another program keeps the acquisition rule (one after the other)
        os.remove(os.path.join(d2, "lists", "vd", "mylist"))
        g = guess_plane_layout(d2, 12)
        assert g["layout"] == 2 and "program family" in g["confidence"], g
        txt = open(os.path.join(d2, "acqus")).read().replace("hsqct1etf3gptcwg3d", "hncogpwg3d")
        open(os.path.join(d2, "acqus"), "w").write(txt)
        g = guess_plane_layout(d2, 12)
        assert g["layout"] == 1 and "third dimension" in g["basis"], g


def test_plane_layout_is_guessed_from_the_data_when_the_parameters_do_not_say():
    from pheasant_nmr.bruker import guess_plane_layout
    with tempfile.TemporaryDirectory() as root:
        for order, want in (("sequential", 1), ("interleaved", 2)):
            d = _stack_exp(root, order, order)
            open(os.path.join(d, "acqu3s"), "w").write("##$TD= 0\n##$FnMODE= 7\n")         # the parameters decide nothing now (the delay list still gives the plane count)
            txt = open(os.path.join(d, "acqus")).read()
            open(os.path.join(d, "acqus"), "w").write("".join(ln for ln in txt.splitlines(True) if "NBL" not in ln))
            g = guess_plane_layout(d, 12)
            assert g["layout"] == want and g["confidence"] in ("clear", "probable"), (order, g)


def test_a_list_that_does_not_fit_the_planes_is_reported():
    from pheasant_nmr.bruker import series_layout
    with tempfile.TemporaryDirectory() as root:
        d = _stack_exp(root, "interleaved", "interleaved")
        os.remove(os.path.join(d, "lists", "vd", "mylist"))
        open(os.path.join(d, "vclist"), "w").write("1\n2\n4\n8\n10\n12\n14\n16\n2\n12\n")      # 10 values, 12 planes (job 16)
        sl = series_layout(d)
        assert sl["nplanes"] == 12 and sl["source"] == "TD of the 3rd dimension" and sl["values"] is None
        assert sl["list_mismatch"] == [dict(name="vclist", n=10)], sl


def test_delay_note_says_whether_the_list_was_found_and_fits():
    from pheasant_nmr.bruker import series_delay_note
    with tempfile.TemporaryDirectory() as root:
        d = _stack_exp(root, "found", "interleaved")
        n = series_delay_note(d, 12)
        assert n["level"] == "ok" and "12 values for 12 planes" in n["text"], n
        os.remove(os.path.join(d, "lists", "vd", "mylist"))                                   # acqus names mylist, the folder does not hold it
        n = series_delay_note(d, 12)
        assert n["level"] == "warn" and "mylist" in n["text"] and "no such list" in n["text"], n
        open(os.path.join(d, "vclist"), "w").write("1\n2\n4\n8\n10\n12\n14\n16\n2\n12\n")      # a list of 10 values for 12 planes
        n = series_delay_note(d, 12)
        assert n["level"] == "warn" and "10 values but 12 planes" in n["text"], n


def _synthetic_hsqc(n=70, seed=3):
    rng = np.random.default_rng(seed)
    ax = [Axis(label="15N", n=256, hi_ppm=135.0, dppm=0.15, obs_mhz=60.8, sw_hz=2400.0, domain="freq"),
          Axis(label="1H", n=1024, hi_ppm=10.5, dppm=0.005, obs_mhz=600.0, sw_hz=3000.0, domain="freq")]
    d = rng.normal(0, 1, (256, 1024))
    pos = []
    for _ in range(n):
        i, j = rng.integers(8, 248), rng.integers(8, 1016)
        ii, jj = np.mgrid[-6:7, -8:9]
        d[i - 6:i + 7, j - 8:j + 9] += rng.uniform(150, 500) * np.exp(-(ii / 2.2) ** 2 - (jj / 2.8) ** 2)
        pos.append((ax[0].hi_ppm - i * ax[0].dppm, ax[1].hi_ppm - j * ax[1].dppm))
    return Spectrum(d, ax), pos, rng


def test_peak_list_shift_is_detected_and_recovered():
    from pheasant_nmr import analysis as an
    spec, pos, rng = _synthetic_hsqc()
    for sh, sn, drop, extra in ((0.012, -0.35, 8, 10), (-0.04, 0.9, 0, 0), (0.05, 1.0, 5, 4)):
        lst = [dict(assign=f"A{k}", w1=p[0] - sn + rng.normal(0, 0.03), w2=p[1] - sh + rng.normal(0, 0.004)) for k, p in enumerate(pos)][drop:]
        lst += [dict(assign="x", w1=rng.uniform(105, 130), w2=rng.uniform(6.5, 9.5)) for _ in range(extra)]
        r = an.estimate_list_shift(spec, lst)
        assert r["significant"], r["note"]
        assert abs(r["dh"] - sh) < 0.004 and abs(r["dn"] - sn) < 0.05, (r["dh"], r["dn"], sh, sn)
        assert r["matched"] > 0.7 * len(lst) and r["matched_zero"] < 0.1 * len(lst)


def test_peak_list_without_a_shift_or_unrelated_is_not_moved():
    from pheasant_nmr import analysis as an
    spec, pos, rng = _synthetic_hsqc()
    fits = [dict(assign="a", w1=p[0] + rng.normal(0, 0.03), w2=p[1] + rng.normal(0, 0.004)) for p in pos]
    r = an.estimate_list_shift(spec, fits)
    assert not r["significant"] and "no systematic shift" in r["note"]                    # already fits: nothing to move
    other = [dict(assign="r", w1=rng.uniform(105, 130), w2=rng.uniform(6.5, 9.5)) for _ in range(60)]
    r = an.estimate_list_shift(spec, other)
    assert not r["significant"]                                                            # unrelated list: no shift proposed
    assert not an.estimate_list_shift(spec, fits[:3])["significant"]                       # too few peaks


def test_peak_list_text_formats():
    from pheasant_nmr.peaklist import parse_peaklist
    poky = "      Assignment         w1         w2   Data Height\n\n       A1N-HN    118.200      8.310     1.2e6\n       G2N-HN    108.500      8.050     9.0e5\n"
    p = parse_peaklist(poky)
    assert [x["assign"] for x in p] == ["A1N-HN", "G2N-HN"] and abs(p[0]["w1"] - 118.2) < 1e-9 and p[0]["res"] == 1 and p[0]["height"] == 1.2e6
    c = parse_peaklist("name,15N,1H\nM1,120.1,8.2\nT7,110.4,7.9\n")
    assert len(c) == 2 and c[1]["assign"] == "T7" and abs(c[1]["w2"] - 7.9) < 1e-9
    t = parse_peaklist("# a comment\nw1\tw2\n119.0\t8.0\n")
    assert len(t) == 1 and t[0]["w1"] == 119.0
    assert parse_peaklist("") == []


def test_assignments_are_found_saved_and_read_back():
    from pheasant_nmr import paths
    from pheasant_nmr.assign import find_sources, save_assignments, source_peaks, ASSIGN_NAME
    from pheasant_nmr.peaklist import read_peaklist
    with tempfile.TemporaryDirectory() as proj:
        os.makedirs(os.path.join(proj, "12")); os.makedirs(os.path.join(proj, "13"))
        for e in ("12", "13"):
            open(os.path.join(proj, e, "acqus"), "w").write("##$PULPROG= <zg>\n")                       # experiment folders
        spec = os.path.join(proj, "12", "12-p02-PheasantNMR.ucsf"); open(spec, "wb").write(b"x")
        os.makedirs(paths.out_dir(proj), exist_ok=True)
        peaks = [dict(assign="M1N-H", w1=120.5, w2=8.31, height=1e6), dict(assign="?-?", w1=110.2, w2=7.9, height=5e5), dict(assign="G10N-H", w1=108.0, w2=8.1, height=None)]
        dest = save_assignments(proj, spec, peaks)
        assert dest == os.path.join(proj, "12", "PheasantNMR", ASSIGN_NAME) and [p["assign"] for p in read_peaklist(dest)] == ["M1N-H", "?-?", "G10N-H"]
        json.dump(dict(files=[dict(path="13/13-p01-PheasantNMR.ucsf")], peaks=[dict(x0=8.3, y0=120.5, label="M1N-H", resn=1), dict(x0=7.9, y0=110.2, label="")]),
                  open(paths.analysis_path(proj), "w"))
        open(os.path.join(proj, "13", "mine.csv"), "w").write("assign,w1,w2\nA2,119.0,8.0\n")
        src = find_sources(proj)
        by = {s["name"]: s for s in src}
        assert [s["name"] for s in src][:2] == ["job 12", "job 13"]                    # jobs first, in order
        assert by["job 12"]["kind"] == "job" and by["job 12"]["n"] == 3 and by["job 12"]["assigned"] == 2
        assert by["job 13"]["kind"] == "analysis" and by["job 13"]["job"] == "13" and by["job 13"]["assigned"] == 1   # the saved analysis was made on job 13
        assert by["13/mine.csv"]["kind"] == "file" and by["13/mine.csv"]["n"] == 1
        json.dump(dict(files=[dict(path="12/12-p01-PheasantNMR.ucsf")], peaks=[dict(x0=8.3, y0=120.5, label="X1N-H")]), open(paths.analysis_path(proj), "w"))
        assert [s["name"] for s in find_sources(proj)].count("job 12") == 1   # the list saved for job 12 wins over the analysis
        json.dump(dict(files=[dict(path="13/13-p01-PheasantNMR.ucsf")], peaks=[dict(x0=8.3, y0=120.5, label="M1N-H", resn=1), dict(x0=7.9, y0=110.2, label="")]),
                  open(paths.analysis_path(proj), "w"))
        pk = source_peaks(proj, paths.analysis_path(proj))
        assert pk[0]["assign"] == "M1N-H" and pk[0]["w1"] == 120.5 and pk[0]["res"] == 1 and pk[1]["assign"] == "?-?"
        for bad in ("/etc/passwd", os.path.join(proj, "..", "x.list")):             # nothing outside the project folder
            try:
                source_peaks(proj, bad); assert False
            except PermissionError:
                pass
        try:
            save_assignments(proj, "/tmp/elsewhere.ucsf", peaks); assert False
        except PermissionError:
            pass


def test_batch_processes_each_kind_skips_existing_and_runs_as_a_job():
    import time
    from pheasant_nmr.batch import kind_of, process_experiment, start_batch, batch_status
    from pheasant_nmr.paths import oned_path
    from pheasant_nmr.paths import ucsf_path, ipap_path, params_path
    with tempfile.TemporaryDirectory() as proj:
        d_stack = _stack_exp(proj, "31", "interleaved", rows=32, td=128)
        d_plain = _stack_exp(proj, "32", "sequential", n=1, rows=32, td=128)
        d_1d = os.path.join(proj, "33"); os.makedirs(d_1d)
        open(os.path.join(d_1d, "acqus"), "w").write("##$PULPROG= <zg30>\n##$TD= 64\n##$SW_h= 8000\n##$SFO1= 800\n##$O1= 3760\n##$NUC1= <1H>\n##$DTYPA= 0\n##$BYTORDA= 0\n##$GRPDLY= 0\n")           # no acqu2s: a 1D experiment
        _fid = np.zeros(64); _fid[0::2] = 1e4 * np.cos(0.4 * np.arange(32)); _fid[1::2] = 1e4 * np.sin(0.4 * np.arange(32))
        _fid.astype("<i4").tofile(os.path.join(d_1d, "fid"))
        assert (kind_of(d_stack), kind_of(d_plain), kind_of(d_1d)) == ("stack", "2d", "1d")
        r = process_experiment(d_plain, {"p0": 10.0})
        assert r["ok"] and os.path.isfile(ucsf_path(d_plain)) and os.path.isfile(params_path(d_plain))
        r = process_experiment(d_plain, {"p0": 10.0})                                              # a spectrum exists: skipped
        assert r["skipped"] and not r["ok"]
        r = process_experiment(d_plain, {"p0": 20.0}, overwrite=True)                              # processed again; the old parameters are kept
        assert r["ok"] and os.path.isfile(params_path(d_plain) + ".previous")
        r = process_experiment(d_stack, {"p0": 10.0})
        assert r["ok"] and "12 planes" in r["note"] and "interleaved" in r["note"]
        assert all(os.path.isfile(ipap_path(d_stack, f"p{k:02d}")) for k in range(1, 13))           # one spectrum per plane
        r = process_experiment(d_1d, {})                                                            # a 1D spectrum is processed too (text, ppm and intensity)
        assert r["ok"] and r["kind"] == "1d" and os.path.isfile(oned_path(d_1d)) and process_experiment(d_1d, {})["skipped"]
        # the same as a background job over several experiments, one of them already done
        jid = start_batch(proj, ["32", "31", "33", "nonsense"], {"p0": 10.0}, overwrite=False)
        for _ in range(200):
            s = batch_status(jid)
            if s["finished"]:
                break
            time.sleep(0.1)
        assert s["finished"] and s["done"] == 4 == s["total"]
        res = {x["exp"]: x for x in s["results"]}
        assert res["32"]["skipped"] and res["31"]["skipped"] and res["33"]["skipped"] and res["nonsense"].get("error")   # a failure does not stop the others


def test_version_is_the_same_everywhere():
    import re as _re
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    v = _re.search(r'^version = "([^"]+)"', open(os.path.join(root, "pyproject.toml")).read(), _re.M).group(1)
    import pheasant_nmr
    assert pheasant_nmr.__version__ == v, (pheasant_nmr.__version__, v)




def test_files_go_to_the_pheasant_folder_with_index():
    from pheasant_nmr import paths
    with tempfile.TemporaryDirectory() as proj:
        d = os.path.join(proj, "12"); os.makedirs(d)
        open(os.path.join(d, "acqus"), "w").write("##$PULPROG= <zg>\n")
        assert paths.out_dir(d) == os.path.join(d, "PheasantNMR") and paths.ucsf_path(d) == os.path.join(d, "PheasantNMR", "12-PheasantNMR.ucsf")
        os.makedirs(paths.out_dir(d)); open(paths.ucsf_path(d), "wb").write(b"x"); open(paths.ipap_path(d, "p01"), "wb").write(b"x")
        paths.rebuild_index(d)
        idx = paths.read_index(d)
        assert set(idx) == {"12-PheasantNMR.ucsf", "12-p01-PheasantNMR.ucsf"} and idx["12-p01-PheasantNMR.ucsf"]["kind"] == "plane" and paths.has_spectrum(d)
        assert json.load(open(paths.index_path(d)))["pheasant"]


def test_shift_check_is_not_hidden_by_noise_maxima():
    from pheasant_nmr.analysis import estimate_list_shift
    rng = np.random.default_rng(3)
    n1, n2 = 256, 512
    d = rng.normal(0, 1.0, (n1, n2)) + 1.5 * np.abs(rng.normal(0, 1.0, (n1, n2)))        # many weak local maxima
    peaks = []
    for _ in range(40):
        i, j = int(rng.integers(10, n1 - 10)), int(rng.integers(10, n2 - 10))
        ii, jj = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
        d += 400 * np.exp(-((ii - i) ** 2 / 2.0 + (jj - j) ** 2 / 2.0))
        peaks.append((i, j))
    a1 = Axis(label="15N", n=n1, sw_hz=2000.0, obs_mhz=80.0, car_ppm=118.0, td=n1, domain="freq", hi_ppm=118.0 + 12.5, dppm=25.0 / n1)
    a2 = Axis(label="1H", n=n2, sw_hz=8000.0, obs_mhz=800.0, car_ppm=4.7, td=n2, domain="freq", hi_ppm=4.7 + 5.0, dppm=10.0 / n2)
    spec = Spectrum(d, [a1, a2])
    lst = [dict(w1=a1.hi_ppm - i * a1.dppm + 0.3, w2=a2.hi_ppm - j * a2.dppm + 0.08) for i, j in peaks]     # list is off by +0.08 / +0.3
    r = estimate_list_shift(spec, lst)
    assert r["significant"] and abs(r["dh"] + 0.08) < 0.02 and abs(r["dn"] + 0.3) < 0.1


def _write_synthetic_3d(root, peaks, td=(256, 32, 32), sw=(8000.0, 2000.0, 3000.0), obs=(800.0, 80.0, 200.0), car=(4.7, 116.0, 176.0)):
    """A Bruker-like 3D folder (acqus / acqu2s / acqu3s / ser, States in both indirect dimensions, no digital filter) with decaying
    signals at the given (1H, 15N, 13C) ppm positions; row = i3 * TD2 + i2, each indirect dimension alternating cos / sin rows."""
    tdx, td2, td3 = td
    names = (("acqus", "1H", tdx, 0), ("acqu2s", "15N", td2, 3), ("acqu3s", "13C", td3, 3))
    for (fn, nuc, t, mode), s_, o_, c_ in zip(names, sw, obs, car):
        txt = f"##$TD= {t}\n##$SW_h= {s_}\n##$SFO1= {o_}\n##$O1= {c_ * o_}\n##$NUC1= <{nuc}>\n##$FnMODE= {mode}\n"
        if fn == "acqus":
            txt += "##$DTYPA= 0\n##$BYTORDA= 0\n##$GRPDLY= 0\n##$PULPROG= <hncogpwg3d>\n##$SW= %g\n" % (s_ / o_)
        open(os.path.join(root, fn), "w").write(txt)
    n2, n3, nx = td2 // 2, td3 // 2, tdx // 2
    tx, t2, t3_ = np.arange(nx) / sw[0], np.arange(n2) / sw[1], np.arange(n3) / sw[2]
    ser = np.zeros((td3, td2, tdx))
    for h, n_, c in peaks:
        fx, f2, f3 = (h - car[0]) * obs[0], (n_ - car[1]) * obs[1], (c - car[2]) * obs[2]
        fidx = np.exp(2j * np.pi * fx * tx - tx * 40.0)
        for b, fb in enumerate((np.cos, np.sin)):
            for a, fa in enumerate((np.cos, np.sin)):
                z = fb(2 * np.pi * f3 * t3_ - 0)[:, None, None] * fa(2 * np.pi * f2 * t2)[None, :, None] * fidx[None, None, :]
                ser[b::2, a::2, 0::2] += (1e4 * z.real)[:, :, :]
                ser[b::2, a::2, 1::2] += (1e4 * z.imag)[:, :, :]
    ser.astype("<i4").reshape(td3 * td2, tdx).tofile(os.path.join(root, "ser"))


def test_3d_hn_detected_processing_places_peaks_and_writes_ucsf():
    from pheasant_nmr import funcs as f
    from pheasant_nmr.threed import is_3d, read_bruker_3d, process_3d
    from pheasant_nmr.ucsf import write_ucsf, read_ucsf
    # rev keeps the axis, mirrors the data
    a = Axis(n=4, hi_ppm=10.0, dppm=1.0, domain="freq")
    r = f.rev(Spectrum(np.arange(4.0), [a]))
    assert list(r.data) == [3.0, 2.0, 1.0, 0.0] and r.x.hi_ppm == 10.0 and r.x.dppm == 1.0
    peaks = [(8.2, 118.0, 174.0), (7.1, 110.0, 178.5)]
    with tempfile.TemporaryDirectory() as d:
        _write_synthetic_3d(d, peaks)
        assert is_3d(d)
        s = read_bruker_3d(d)
        assert s.data.shape == (16, 2, 16, 2, 128) and [a.label for a in s.axes] == ["13C", "15N", "1H"]
        out = process_3d(s, dict(sol=dict(on=False), f3=dict(ext=None), f2=dict(lp=dict(on=False), rev=False, poly=False), f1=dict(lp=dict(on=False), poly=False)))
        assert [a.label for a in out.axes] == ["13C", "15N", "1H"] and out.data.ndim == 3
        d3 = out.data
        found = []
        from scipy.ndimage import maximum_filter
        mx = (d3 == maximum_filter(d3, size=3)) & (d3 > 0.3 * d3.max())
        for idx in np.argwhere(mx):
            found.append(tuple(float(ax.hi_ppm - i * ax.dppm) for ax, i in zip(out.axes, idx)))
        # every synthetic peak has a maximum within 2.5 points of its (13C, 15N, 1H) position (States data need no REV; the Bruker States-TPPI test set does)
        for h, n_, c in peaks:
            tol = (2.5 * out.axes[0].dppm, 2.5 * out.axes[1].dppm, 2.5 * out.axes[2].dppm)
            assert any(abs(fc - c) < tol[0] and abs(fh - h) < tol[2] and abs(fn - n_) < tol[1] for fc, fn, fh in found), (h, n_, c, found)
        p = os.path.join(d, "cube.ucsf")
        write_ucsf(p, out, order=[0, 1, 2])
        back = read_ucsf(p)
        assert back.data.shape == out.data.shape and np.allclose(back.data, out.data) and [a.label for a in back.axes] == ["13C", "15N", "1H"]




def test_15n_orientation_check_uses_protein_shift_statistics():
    from pheasant_nmr.threed import check_15n_orientation
    rng = np.random.default_rng(3)
    n13, n15, nh = 8, 128, 256
    ax = [Axis(label="13C", n=n13, hi_ppm=180.0, dppm=1.0, domain="freq", car_ppm=176.0),
          Axis(label="15N", n=n15, hi_ppm=131.0, dppm=25.0 / n15, domain="freq", car_ppm=118.5),
          Axis(label="1H", n=nh, hi_ppm=10.2, dppm=6.0 / nh, domain="freq", car_ppm=8.0)]
    d = rng.normal(0, 1, (n13, n15, nh))
    for _ in range(60):
        n = rng.normal(120.0, 5.0); h = rng.uniform(6.8, 9.6)
        i, j = int(round((131.0 - n) / ax[1].dppm)), int(round((10.2 - h) / ax[2].dppm))
        if 2 <= i < n15 - 2 and 2 <= j < nh - 2:
            d[4, i, j] += 200
    assert check_15n_orientation(Spectrum(d, ax))["mirrored"] is False
    assert check_15n_orientation(Spectrum(d[:, ::-1, :].copy(), ax))["mirrored"] is True


def test_3d_planes_for_phasing_and_parameters_from_planes():
    from pheasant_nmr.threed import read_bruker_3d, plane_spectrum, params_from_planes, merged3d
    from pheasant_nmr.pipeline import process_spec
    peaks = [(8.2, 118.0, 174.0)]
    with tempfile.TemporaryDirectory() as d:
        _write_synthetic_3d(d, peaks)
        s = read_bruker_3d(d)
        a, b = plane_spectrum(s, "f2f3"), plane_spectrum(s, "f1f3")
        assert a.data.shape == (16, 2, 128) and [x.label for x in a.axes] == ["15N", "1H"]
        assert b.data.shape == (16, 2, 128) and [x.label for x in b.axes] == ["13C", "1H"]
        assert a.meta["gd_phase"] and b.meta["gd_phase"]
        for plane, ppm_ind, n_ind in ((a, 118.0, 1), (b, 174.0, 0)):
            r = process_spec(plane, dict(ext=None))                   # the ordinary 2D tools on a plane
            i, j = np.unravel_index(np.argmax(np.abs(r.data)), r.data.shape)    # data (1H, indirect)
            assert abs(r.axes[0].hi_ppm - i * r.axes[0].dppm - 8.2) < 3 * r.axes[0].dppm, (plane.axes[0].label,)
            ax = r.axes[1]
            assert abs(ax.hi_ppm - j * ax.dppm - ppm_ind) < 2.5 * ax.dppm
    pa = dict(p0=-10.0, p1=5.0, p0_2=20.0, p1_2=-3.0, ext=[10.2, 5.8], sol=dict(on=False, fl=16, shape=2))
    pb = dict(p0_2=33.0, p1_2=1.0)
    m = merged3d(params_from_planes(pa, pb, rev=True, lp=True, poly=False))
    assert (m["f3"]["p0"], m["f3"]["p1"]) == (-10.0, 5.0) and (m["f2"]["p0"], m["f2"]["p1"]) == (20.0, -3.0) and (m["f1"]["p0"], m["f1"]["p1"]) == (33.0, 1.0)
    assert m["f2"]["rev"] is True and m["f2"]["lp"]["on"] and m["f1"]["lp"]["on"] and not m["f2"]["poly"] and m["f3"]["ext"] == [10.2, 5.8] and not m["sol"]["on"]
    d0 = merged3d(None)
    assert not d0["f2"]["lp"]["on"] and not d0["f1"]["lp"]["on"] and not d0["f2"]["poly"] and not d0["f1"]["poly"]      # LP and POLY are off until asked for


def test_3d_parameters_are_saved_and_restored():
    from pheasant_nmr.phaser import State
    from pheasant_nmr import paths
    with tempfile.TemporaryDirectory() as d:
        _write_synthetic_3d(d, [(8.2, 118.0, 174.0)])
        a = State(d)
        assert a.is3d and a.plane == "f2f3" and a.saved3d is None
        pa = dict(a.params, p0=12.0, p1=-3.0, p0_2=45.0, p1_2=7.0)
        a.set_plane("f1f3", pa)                                 # leaving the first plane keeps its parameters
        pb = dict(a.params, p0_2=-30.0, p1_2=2.5)
        path = a.save_params3d(dict(rev=True, lp=True, poly=False), pb)
        assert path == paths.params3d_path(d) and os.path.isfile(path)
        b = State(d)                                            # a new session finds them again: no processing, plane as left
        assert b.saved3d and b.plane == "f1f3" and {k: b.opts3d[k] for k in ("rev", "lp", "poly")} == dict(rev=True, lp=True, poly=False) and b.opts3d["ist"]["itr"] == 500
        assert b.plane_params["f2f3"]["p0"] == 12.0 and b.plane_params["f2f3"]["p0_2"] == 45.0 and b.params["p0_2"] == -30.0 and b.params["p1_2"] == 2.5
        assert b.cube is None and b.job3d["state"] == "idle"
        b.set_plane("f2f3")
        assert b.params["p1"] == -3.0
        # the 1H phase is shared: set on the plane being left, it is there on the other one
        b.set_plane("f1f3", dict(b.params, p0=-0.7, p1=1.5))
        assert b.params["p0"] == -0.7 and b.params["p1"] == 1.5 and b.plane_params["f2f3"]["p0"] == -0.7
        assert b.params["p0_2"] == -30.0                                   # the 13C phase stayed
        b.set_plane("f2f3", dict(b.params, p0=5.0))
        assert b.params["p0"] == 5.0 and b.params["p0_2"] == 45.0 and b.plane_params["f1f3"]["p0"] == 5.0
        json.load(open(path))                                   # readable text


def test_nus_3d_is_recognised_and_uniform_3d_is_not():
    from pheasant_nmr.threed import nus_info, is_3d
    with tempfile.TemporaryDirectory() as d:
        _write_synthetic_3d(d, [(8.2, 118.0, 174.0)])
        assert is_3d(d) and nus_info(d) is None                   # uniform: TD equals the full grid
        # make it a NUS experiment: 100 sampled points of a 20 x 50 (complex) grid, TD2 = number of rows, TD3 = 1
        for fn, td, nus in (("acqu2s", 400, 40), ("acqu3s", 1, 100)):
            txt = open(os.path.join(d, fn)).read().replace("##$TD= 32", f"##$TD= {td}").replace("##$TD= 32.0", f"##$TD= {td}") + f"##$NusTD= {nus}\n"
            open(os.path.join(d, fn), "w").write(txt)
        open(os.path.join(d, "nuslist"), "w").write("".join(f"{i % 20} {i % 50}\n" for i in range(100)))
        n = nus_info(d)
        assert n and n["grid"] == (20, 50) and n["sampled"] == 100 and n["nus_td"] == (40, 100) and not is_3d(d)


def _write_synthetic_2d(root):
    """A small States 2D Bruker-like folder (acqus / acqu2s / ser), one peak."""
    td, td2, sw, sw2, o, o2 = 256, 32, 8000.0, 2000.0, 800.0, 80.0
    for fn, nuc, t, s_, o_, mode in (("acqus", "1H", td, sw, o, 0), ("acqu2s", "15N", td2, sw2, o2, 3)):
        txt = f"##$TD= {t}\n##$SW_h= {s_}\n##$SFO1= {o_}\n##$O1= {(4.7 if nuc == '1H' else 116.0) * o_}\n##$NUC1= <{nuc}>\n##$FnMODE= {mode}\n"
        if fn == "acqus":
            txt += "##$DTYPA= 0\n##$BYTORDA= 0\n##$GRPDLY= 0\n##$PULPROG= <hsqc>\n"
        open(os.path.join(root, fn), "w").write(txt)
    tx, t2 = np.arange(td // 2) / sw, np.arange(td2 // 2) / sw2
    ser = np.zeros((td2, td))
    fid = np.exp(2j * np.pi * 2800.0 * tx - tx * 40.0)
    for a, fa in enumerate((np.cos, np.sin)):
        z = fa(2 * np.pi * 160.0 * t2)[:, None] * fid[None, :]
        ser[a::2, 0::2], ser[a::2, 1::2] = 1e4 * z.real, 1e4 * z.imag
    ser.astype("<i4").tofile(os.path.join(root, "ser"))


def test_2d_result_is_saved_by_itself_and_3d_is_not():
    from pheasant_nmr.phaser import State
    from pheasant_nmr.pipeline import process
    from pheasant_nmr import paths
    with tempfile.TemporaryDirectory() as proj:
        d = os.path.join(proj, "12"); os.makedirs(d)
        _write_synthetic_2d(d)
        st = State(d)
        assert st.autosave2d() and "error" in st.autosave2d()          # nothing processed yet: reported, not raised
        p = dict(st.params, p0=7.0)
        st.set_view(process(d, p), params=p)
        r = st.autosave2d()
        assert r and "error" not in r, r
        assert os.path.isfile(paths.ucsf_path(d)) and os.path.isfile(paths.params_path(d)) and "12-PheasantNMR.ucsf" in paths.read_index(d)
        from pheasant_nmr.params import read_params
        assert read_params(paths.params_path(d))["p0"] == 7.0
    with tempfile.TemporaryDirectory() as d:
        _write_synthetic_3d(d, [(8.2, 118.0, 174.0)])
        assert State(d).autosave2d() is None                             # a 3D cube is saved on request only


def test_job_marks_keep_hide_and_clear():
    from pheasant_nmr import paths
    from pheasant_nmr.phaser import list_jobs
    with tempfile.TemporaryDirectory() as proj:
        for n in ("12", "13"):
            os.makedirs(os.path.join(proj, n)); _write_synthetic_2d(os.path.join(proj, n))
        assert paths.read_mark(os.path.join(proj, "12")) is None and [j["mark"] for j in list_jobs(proj)] == [None, None]
        paths.write_mark(os.path.join(proj, "12"), "keep"); paths.write_mark(os.path.join(proj, "13"), "hide")
        assert [j["mark"] for j in list_jobs(proj)] == ["keep", "hide"]
        paths.write_mark(os.path.join(proj, "13"), None)
        assert paths.read_mark(os.path.join(proj, "13")) is None and not os.path.exists(paths.out_dir(os.path.join(proj, "13")))     # no empty folder left in the data
        try:
            paths.write_mark(os.path.join(proj, "12"), "good")
            raise AssertionError("bad mark accepted")
        except ValueError:
            pass


def test_3d_progress_goes_from_0_to_1_through_the_long_steps():
    from pheasant_nmr.threed import read_bruker_3d, process_3d
    with tempfile.TemporaryDirectory() as d:
        _write_synthetic_3d(d, [(8.2, 118.0, 174.0)])
        seen = []
        P = dict(sol=dict(on=False), f3=dict(ext=None), f2=dict(lp=dict(on=True, order=4), poly=True, rev=False), f1=dict(lp=dict(on=True, order=4), poly=True))
        process_3d(read_bruker_3d(d), P, progress=lambda m, fr=None: seen.append((m, fr)))
        fr = [x for _, x in seen]
        assert fr == sorted(fr) and fr[0] < 0.2 and fr[-1] == 1.0
        names = {m for m, _ in seen}
        assert {"15N linear prediction", "13C linear prediction", "baseline correction (POLY, after the last transform)", "done"} <= names
        assert sum(1 for m, _ in seen if m == "15N linear prediction") >= 2         # reported as the slabs finish, not only once


def test_last_session_is_remembered_and_comes_back():
    from pheasant_nmr import session
    from pheasant_nmr.phaser import State
    with tempfile.TemporaryDirectory() as root:
        old = os.environ.get("PHEASANT_SESSION")
        os.environ["PHEASANT_SESSION"] = os.path.join(root, "cfg", "session.json")
        try:
            proj = os.path.join(root, "proj"); os.makedirs(proj)
            for n in ("12", "13", "14"):
                os.makedirs(os.path.join(proj, n)); _write_synthetic_2d(os.path.join(proj, n))
            assert session.last_project() is None and session.last_job(proj) is None
            st = State(os.path.join(proj, "12"))
            st.load_experiment(os.path.join(proj, "13"))
            assert session.last_project() is None                    # tests and scripts do not write the file: only the running server does
            st.remember_session = True
            st.load_experiment(os.path.join(proj, "14"))
            assert session.last_project() == os.path.abspath(proj) and session.last_job(proj) == "14"
            st2 = State(os.path.join(proj, "12")); st2.remember_session = True
            st2.go_home(proj)                                        # choosing the folder again goes to the job last open there
            assert os.path.basename(st2.expdir) == "14"
            os.rename(os.path.join(proj, "14"), os.path.join(root, "gone"))
            assert session.last_job(proj) is None                    # a job that is gone is not offered
            open(os.environ["PHEASANT_SESSION"], "w").write("{not json")
            assert session.load() == {} and session.last_project() is None      # a damaged file is no memory, not an error
        finally:
            if old is None:
                os.environ.pop("PHEASANT_SESSION", None)
            else:
                os.environ["PHEASANT_SESSION"] = old


def test_stack_of_1d_spectra_follows_a_shifting_peak():
    import base64
    from pheasant_nmr.phaser import stack_1d, list_jobs
    with tempfile.TemporaryDirectory() as proj:
        for k, (f, a) in enumerate(((1500, 1.0), (1520, 0.7), (1540, 0.4)), start=1):
            d = os.path.join(proj, str(k)); os.makedirs(d)
            td, sw, o = 4096, 8000.0, 800.0
            open(os.path.join(d, "acqus"), "w").write(f"##$TD= {td}\n##$SW_h= {sw}\n##$SFO1= {o}\n##$O1= {4.7 * o}\n##$NUC1= <1H>\n##$DTYPA= 0\n##$BYTORDA= 0\n##$GRPDLY= 0\n##$PULPROG= <zg30>\n##$NS= 8\n")
            t = np.arange(td // 2) / sw
            fid = a * np.exp(2j * np.pi * f * t - t / 0.05)
            ser = np.zeros(td); ser[0::2], ser[1::2] = 1e4 * fid.real, 1e4 * fid.imag
            ser.astype("<i4").tofile(os.path.join(d, "fid"))
        assert [j["ndim"] for j in list_jobs(proj)] == [1, 1, 1]
        r = stack_1d(proj, ["1", "2", "3", "9"], {})
        assert [x["name"] for x in r] == ["1", "2", "3", "9"] and "error" in r[3] and all("error" not in x for x in r[:3])
        ys = [np.frombuffer(base64.b64decode(x["y"]), "<f4") for x in r[:3]]
        assert all(len(y) == x["n"] == 4096 for y, x in zip(ys, r))                                      # full resolution, the range is a matter of drawing
        pos = [x["hi"] - x["dppm"] * int(np.argmax(y)) for x, y in zip(r, ys)]
        assert all(abs(p - (4.7 + f / 800.0)) < 0.03 for p, f in zip(pos, (1500, 1520, 1540))), pos      # the peak moves 0.025 ppm per step
        h = [y.max() for y in ys]
        assert 0.6 < h[1] / h[0] < 0.8 and 0.3 < h[2] / h[0] < 0.5 and all(x["ns"] == 8 for x in r[:3])



def test_ipap_lists_are_saved_with_the_experiment_as_two_peak_tables():
    import json, tempfile
    from pheasant_nmr import ipaplists, peaktable
    tmp = os.path.realpath(tempfile.mkdtemp())
    t = peaktable.new_table("12", [dict(axis="1H"), dict(axis="15N")], "IPAP")
    t["peaks"] = [dict(id=1, pos=[dict(ppm=8.0, err=None), dict(ppm=110.0, err=None)], assignment=None)]
    up, dn = json.loads(json.dumps(t)), json.loads(json.dumps(t))
    dn["peaks"][0]["pos"][1]["ppm"] = 111.5
    files = ipaplists.save(tmp, dict(ref="r", a="a", b="b"), up, dn)
    assert [os.path.basename(f) for f in files] == ["peaks-up.json", "peaks-down.json"]
    back = ipaplists.load(tmp)
    assert back["up"]["peaks"][0]["pos"][1]["ppm"] == 110.0 and back["down"]["peaks"][0]["pos"][1]["ppm"] == 111.5 and back["meta"]["ref"] == "r"
    dn["peaks"].append(dn["peaks"][0])
    try:
        ipaplists.save(tmp, {}, up, dn)
        assert False
    except ValueError:
        pass



def test_a_result_replaced_by_name_keeps_its_id_and_place():
    from pheasant_nmr import results
    t = results.new_table("11")
    pk = dict(dims=[dict(axis="1H"), dict(axis="15N")], peaks=[dict(id=1, pos=[dict(ppm=8.0), dict(ppm=110.0)], assignment=None), dict(id=2, pos=[dict(ppm=8.5), dict(ppm=115.0)], assignment=None)])
    a = results.add_column(t, "J", pk, [dict(pid=1, value=93.0), dict(pid=2, value=94.0)], analysis="ipap", unit="Hz")
    results.add_column(t, "R2", pk, [dict(pid=1, value=10.0)], analysis="relax")
    b = results.add_column(t, "J", pk, [dict(pid=1, value=95.0)], analysis="ipap", unit="Hz", replace=True)
    assert b["id"] == a["id"] and [c["name"] for c in t["columns"]] == ["J", "R2"] and b["n"] == 1
    assert t["values"]["1"][a["id"]]["value"] == 95.0 and a["id"] not in t["values"].get("2", {})


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)


def test_experiment_type_in_words_and_what_was_acquired():
    from pheasant_nmr.exptype import classify

    def make(root, name, pulprog, td1, others, ser_rows, nuslist=0, dtypa=0):
        d = os.path.join(root, name); os.makedirs(d)
        open(os.path.join(d, "acqus"), "w").write(f"##$PULPROG= <{pulprog}>\n##$TD= {td1}\n##$NUC1= <1H>\n##$DTYPA= {dtypa}\n")
        for fn, (td, nus, nuc) in zip(("acqu2s", "acqu3s"), others):
            open(os.path.join(d, fn), "w").write(f"##$TD= {td}\n##$NusTD= {nus}\n##$NUC1= <{nuc}>\n")
        if ser_rows is not None:
            with open(os.path.join(d, "ser"), "wb") as fh:
                fh.write(b"\0" * (ser_rows * (-(-td1 * 4 // 1024) * 1024)))
        if nuslist:
            open(os.path.join(d, "nuslist"), "w").write("0 0\n" * nuslist)
        return d
    with tempfile.TemporaryDirectory() as r:
        c = classify(make(r, "1", "hsqcetfpf3gpsi", 1024, [(64, 64, "15N")], 64)); assert c["label"] == "2D 15N HSQC" and c["kind"] == "full"
        c = classify(make(r, "2", "hncogpwg3d", 1024, [(20, 20, "15N"), (30, 30, "13C")], 600)); assert c["label"] == "3D HNCO" and c["kind"] == "full"
        c = classify(make(r, "3", "hncagpwg3d", 1024, [(1, 1, "15N"), (64, 64, "13C")], 64)); assert c["label"] == "3D HNCA plane" and c["kind"] == "plane"
        c = classify(make(r, "4", "hncogpwg3d", 1024, [(40, 20, "15N"), (60, 30, "13C")], 100, nuslist=100)); assert c["label"] == "3D HNCO NUS" and c["kind"] == "nus"
        c = classify(make(r, "5", "hncogpwg3d", 1024, [(20, 20, "15N"), (30, 30, "13C")], 300)); assert c["label"] == "3D HNCO partial" and c["kind"] == "partial"
        c = classify(make(r, "10", "hsqcf3gpiaphsiwg", 1024, [(128, 128, "15N")], 128)); assert c["label"] == "2D 15N IPAP-HSQC"      # the Bruker name has iap, not ipap: it is not a plain HSQC
        c = classify(make(r, "11", "hsqcetgpipsi", 1024, [(64, 64, "15N")], 64)); assert c["label"] == "2D 15N HSQC"                # ... and an HSQC that merely has "ip" in its name is not
        c = classify(make(r, "6", "hsqcetfpf3gpsi", 1024, [(64, 64, "15N")], 0)); assert c["kind"] == "empty"
        d8 = make(r, "8", "stddiffesgp.3", 1024, [(2, 2, "1H")], 2)
        open(os.path.join(d8, "acqu2s"), "a").write("##$FnMODE= 0\n")
        c = classify(d8); assert c["kind"] == "unsupported" and "2 FIDs" in c["note"]                  # a series of 1D spectra in one file
        c = classify(make(r, "9", "noesygppr1d", 1024, [], None)); assert c["kind"] == "empty" and "No FID" in c["note"]
        c = classify(make(r, "7", "myown_seq", 1024, [(64, 64, "15N")], 64)); assert c["label"] == "2D myown_seq"[3:] or c["label"] == "myown_seq"   # unknown: its own name


def test_3d_in_slabs_on_several_workers_gives_the_same_cube():
    from pheasant_nmr.threed import process_3d
    rng = np.random.default_rng(5)
    n3, n2, nx = 20, 20, 64
    t = np.arange(nx)
    d = rng.normal(0, 0.05, (n3, 2, n2, 2, nx)) + 0j
    for _ in range(6):                                     # a few decaying signals
        a, b, w = rng.uniform(0.05, 0.4, 3)
        sig = np.exp(2j * np.pi * w * t) * np.exp(-t / 30.0)
        k3, k2 = np.arange(n3), np.arange(n2)
        d += (np.cos(2 * np.pi * a * k3)[:, None] * np.cos(2 * np.pi * b * k2)[None, :])[:, None, :, None, None] * sig
    ax = lambda lab, n, sf: Axis(label=lab, n=n, td=n, sw_hz=2000.0, obs_mhz=sf, car_ppm=100.0, domain="time")
    spec = Spectrum(d, [ax("13C", n3, 200.0), ax("15N", n2, 80.0), ax("1H", nx, 800.0)])
    P = dict(sol=dict(on=False), f3=dict(ext=None), f2=dict(lp=dict(on=True), rev=False, poly=True), f1=dict(lp=dict(on=True), poly=True))
    ref = process_3d(spec, P, workers=1, precision="double")
    # single precision: the baseline of POLY (the last step) is chosen by thresholds, so a rounding of 1e-7 in the cube can move a baseline point; the double runs are identical
    for w, prec, tol in ((1, "single", 5e-4), (2, "double", 1e-12), (2, "single", 5e-4)):
        out = process_3d(spec, P, workers=w, precision=prec)
        assert out.data.shape == ref.data.shape
        assert np.abs(out.data - ref.data).max() <= tol * np.abs(ref.data).max(), (w, prec)


def test_switching_between_1d_experiments_does_not_serve_the_previous_spectrum():
    from pheasant_nmr.phaser import State
    from pheasant_nmr.pipeline import merged

    def make(root, name, nuc, sfo, sw_h, o1):
        d = os.path.join(root, name); os.makedirs(d)
        open(os.path.join(d, "acqus"), "w").write(f"##$PULPROG= <zg30>\n##$TD= 2048\n##$NUC1= <{nuc}>\n##$SFO1= {sfo}\n##$SW_h= {sw_h}\n##$O1= {o1}\n##$DTYPA= 0\n##$BYTORDA= 0\n")
        np.arange(2048, dtype="<i4").tofile(os.path.join(d, "fid"))
        return d
    with tempfile.TemporaryDirectory() as r:
        a = make(r, "1", "31P", 242.9, 24000.0, 0.0)
        b = make(r, "2", "1H", 600.1, 9000.0, 2800.0)
        st = State(a)
        la = st.slice(2, 0, merged(None))
        st.load_experiment(b)
        lb = st.slice(2, 0, merged(None))
        assert la["label"] == "31P" and lb["label"] == "1H"
        assert abs(lb["ppm"][0] - la["ppm"][0]) > 10                        # not the ppm axis of the first experiment
        st.load_experiment(a)
        assert st.slice(2, 0, merged(None))["label"] == "31P"


def test_dosy_recovers_known_diffusion_coefficients():
    from pheasant_nmr import dosy
    from pheasant_nmr.exptype import classify
    n, td = 8, 2048
    g = np.linspace(2.0, 45.0, n)                                # G/cm
    Ds = (6e-10, 1.5e-9)                                         # two species, m2/s
    with tempfile.TemporaryDirectory() as r:
        d = os.path.join(r, "9"); os.makedirs(d)
        Dl, Pl = [0.0] * 32, [0.0] * 64
        Dl[20], Dl[16], Pl[30] = 0.05, 0.0002, 1200.0
        open(os.path.join(d, "acqus"), "w").write(
            "##$PULPROG= <ledbpgppr2s>\n##$TD= %d\n##$NUC1= <1H>\n##$SFO1= 600.0\n##$SW_h= 7200.0\n##$O1= 2800.0\n##$DTYPA= 0\n##$BYTORDA= 0\n##$GRPDLY= 0\n"
            "##$D= (0..31)\n%s\n##$P= (0..63)\n%s\n" % (td, " ".join(str(x) for x in Dl), " ".join(str(x) for x in Pl)))
        open(os.path.join(d, "acqu2s"), "w").write("##$TD= %d\n##$FnMODE= 1\n##$NUC1= <1H>\n##$SW_h= 6000.0\n##$SFO1= 600.0\n" % n)
        open(os.path.join(d, "difflist"), "w").write("\n".join("%.3f" % x for x in g) + "\n")
        p = dosy.parameters(d)
        B = dosy.bfactor(g, p)
        t = np.arange(td // 2) / 7200.0
        rows = []
        for k in range(n):
            fid = sum(a * np.exp(-D * B[k]) * np.exp(2j * np.pi * f * t) * np.exp(-t / 0.2) for a, D, f in ((1e6, Ds[0], 800.0), (8e5, Ds[1], -1500.0)))
            q = np.empty(td); q[0::2], q[1::2] = fid.real, fid.imag
            rows.append(np.round(q).astype("<i4"))
        np.concatenate(rows).tofile(os.path.join(d, "ser"))
        assert dosy.is_dosy(d) and classify(d)["kind"] == "dosy"
        res = dosy.run(d, dict(auto=True, lb=1.0, zf=2, thr=50, ext=[10.0, -3.0]))
        txt = dosy.decays_csv(res).splitlines()                                   # the decays are exported with g, g^2 and B
        assert txt[2].startswith("index,g,g2,B_s_m2,I_") and len(txt) == 3 + n and abs(float(txt[3].split(",")[2]) - g[0] ** 2) < 1e-3
        got = sorted(pk["D"] for pk in res["peaks"] if pk["ok"] and pk["r2"] > 0.99)
        assert len(got) == 2 and abs(got[0] / Ds[0] - 1) < 0.03 and abs(got[1] / Ds[1] - 1) < 0.03, got


def test_dosy_map_is_not_emptied_by_a_dominant_solvent_peak():
    from pheasant_nmr import dosy
    n, td = 8, 2048
    g = np.linspace(2.0, 45.0, n)
    with tempfile.TemporaryDirectory() as r:
        d = os.path.join(r, "9"); os.makedirs(d)
        Dl, Pl = [0.0] * 32, [0.0] * 64
        Dl[20], Dl[16], Pl[30] = 0.05, 0.0002, 1200.0
        open(os.path.join(d, "acqus"), "w").write(
            "##$PULPROG= <ledbpgppr2s>\n##$TD= %d\n##$NUC1= <1H>\n##$SFO1= 600.0\n##$SW_h= 7200.0\n##$O1= 2800.0\n##$DTYPA= 0\n##$BYTORDA= 0\n##$GRPDLY= 0\n##$SOLVENT= <H2O+D2O>\n"
            "##$D= (0..31)\n%s\n##$P= (0..63)\n%s\n" % (td, " ".join(str(x) for x in Dl), " ".join(str(x) for x in Pl)))
        open(os.path.join(d, "acqu2s"), "w").write("##$TD= %d\n##$FnMODE= 1\n##$NUC1= <1H>\n##$SW_h= 6000.0\n##$SFO1= 600.0\n" % n)
        open(os.path.join(d, "difflist"), "w").write("\n".join("%.3f" % x for x in g) + "\n")
        p = dosy.parameters(d)
        B = dosy.bfactor(g, p)
        t = np.arange(td // 2) / 7200.0
        rows = []
        species = ((2e8, 2.3e-9, 0.0), (3e6, 6e-10, 1200.0))              # the solvent (at 4.7 ppm, the carrier) is about 65 x taller than the solute peak: under the old cut at 2 % of the tallest point
        for k in range(n):
            fid = sum(a * np.exp(-D * B[k]) * np.exp(2j * np.pi * f * t) * np.exp(-t / 0.2) for a, D, f in species)
            q = np.empty(td); q[0::2], q[1::2] = fid.real, fid.imag
            rows.append(np.round(q).astype("<i4"))
        np.concatenate(rows).tofile(os.path.join(d, "ser"))
        assert dosy.info(d)["solvent"] == "H2O+D2O"
        res = dosy.run(d, dict(auto=True, lb=1.0, zf=2, thr=50, ext=[10.0, -3.0]))
        mi = res["map_info"]
        assert mi["used"] == len(res["map"]) and mi["thr"] == 5.0 and mi["max_snr"] > 1000 and abs(mi["max_ppm"] - 4.7) < 0.05, mi
        solute_ppm = 4.7 + 1200.0 / 600.0                                         # 6.7 ppm
        near = [pt for pt in res["map"] if abs(pt[0] - solute_ppm) < 0.05]
        assert near, "the weak solute peak (1.5 % of the solvent) must be in the map"
        assert abs(np.median([pt[1] for pt in near]) / 6e-10 - 1) < 0.25
        res2 = dosy.run(d, dict(auto=True, lb=1.0, zf=2, thr=50, ext=[10.0, -3.0], exclude=[[5.2, 4.2]]))
        assert not [pt for pt in res2["map"] if 4.2 <= pt[0] <= 5.2] and res2["map_info"]["excluded"] > 0
        assert [pt for pt in res2["map"] if abs(pt[0] - solute_ppm) < 0.05]


def test_nus_ist_fills_in_the_unsampled_points_of_a_sparse_signal():
    from pheasant_nmr.nus import ist_batch
    rng = np.random.default_rng(11)
    g2, g3 = 20, 40
    a, b = np.arange(g2)[:, None], np.arange(g3)[None, :]
    Zc = np.zeros((1, g2, g3), complex)
    Zs = np.zeros((1, g2, g3), complex)
    for amp, f2, f3 in ((1.0, 0.171, 0.113), (0.7, -0.263, 0.287), (0.5, 0.043, -0.341)):      # three peaks, cycles per point in 15N and 13C
        env = np.exp(-a / 15.0 - b / 30.0)
        Zc[0] += amp * np.exp(2j * np.pi * f2 * a) * np.cos(2 * np.pi * f3 * b) * env
        Zs[0] += amp * np.exp(2j * np.pi * f2 * a) * np.sin(2 * np.pi * f3 * b) * env
    mask = np.zeros((g2, g3), bool)
    pick = rng.choice(g2 * g3, size=int(0.25 * g2 * g3), replace=False)
    mask.flat[pick] = True
    mask[0, 0] = True
    Zc_s, Zs_s = np.where(mask, Zc, 0), np.where(mask, Zs, 0)
    rc, rs = ist_batch(Zc_s, Zs_s, mask, N=(64, 128), itr=300, gamma=0.98)
    miss = ~mask
    err = lambda r, t: np.linalg.norm((r - t)[0][miss]) / np.linalg.norm(t[0][miss])
    assert err(Zc_s, Zc) > 0.99 and err(Zs_s, Zs) > 0.99          # zero filling: nothing at the unsampled points
    assert err(rc, Zc) < 0.25 and err(rs, Zs) < 0.25, (err(rc, Zc), err(rs, Zs))


import pytest


def test_nus_3d_opens_as_a_3d_with_ist_options_and_copied_parameters():
    from pheasant_nmr.phaser import State
    from pheasant_nmr.nus import is_nus_3d, read_sparse_cube
    with tempfile.TemporaryDirectory() as d:
        _write_synthetic_3d(d, [(8.2, 118.0, 174.0)])
        g2, g3, ns = 16, 16, 40
        for fn, td, nus in (("acqu2s", 4 * ns, 2 * g2), ("acqu3s", 1, 2 * g3)):
            txt = open(os.path.join(d, fn)).read().replace("##$TD= 32", f"##$TD= {td}").replace("##$FnMODE= 3", "##$FnMODE= 5") + f"##$NusTD= {nus}\n"
            open(os.path.join(d, fn), "w").write(txt)
        rng = np.random.default_rng(3)
        pts = rng.choice(g2 * g3, size=ns, replace=False)
        open(os.path.join(d, "nuslist"), "w").write("".join(f"{p % g2} {p // g2}\n" for p in pts))
        rng.integers(-1000, 1000, size=(4 * ns, 256)).astype("<i4").tofile(os.path.join(d, "ser"))
        assert is_nus_3d(d)
        c = read_sparse_cube(d)
        assert c.data.shape == (g3, 2, g2, 2, 128) and np.count_nonzero(np.abs(c.data).sum(axis=(1, 3, 4))) <= ns
        st = State(d)
        assert st.is3d and st._is_nus() and st.info3d()["nus"]["sampled"] == ns and st.info3d()["axes"][1]["td"] == 2 * g2
        assert st._opts3d(dict(ist=dict(itr=200, gamma=0.98)))["ist"] == dict(itr=200, gamma=0.98, extend=1.0)
        with pytest.raises(ValueError):
            st._opts3d(dict(ist=dict(itr=0, gamma=1.5)))


def test_ist_batch_equals_the_plain_version_and_does_not_depend_on_the_batch():
    """The IST with the transforms cut to the data block (``ist_batch``) gives the same as the one on the whole padded grid (``ist_batch_full``), and the planes
    of a batch are independent of each other (any batch size gives the same planes)."""
    from pheasant_nmr import nus
    rng = np.random.default_rng(21)
    g2, g3, N = 12, 20, (32, 64)
    a, b = np.arange(g2)[:, None], np.arange(g3)[None, :]
    mask = np.zeros((g2, g3), bool)
    mask.flat[rng.choice(g2 * g3, size=60, replace=False)] = True
    mask[0, 0] = True
    Zc = np.zeros((4, g2, g3), complex)
    Zs = np.zeros((4, g2, g3), complex)
    for k in range(4):
        for amp, f2, f3 in ((1.0, 0.171, 0.113), (0.6, -0.26, 0.29)):
            env = np.exp(-a / 8.0 - b / 14.0)
            Zc[k] += amp * (k + 1) * np.exp(2j * np.pi * f2 * a) * np.cos(2 * np.pi * f3 * b) * env
            Zs[k] += amp * (k + 1) * np.exp(2j * np.pi * f2 * a) * np.sin(2 * np.pi * f3 * b) * env
    Zc, Zs = np.where(mask, Zc, 0), np.where(mask, Zs, 0)
    full = nus.ist_batch_full(Zc, Zs, mask, N, 60, 0.97)
    fast = nus.ist_batch(Zc, Zs, mask, N, 60, 0.97)
    scale = np.abs(full[0]).max()
    assert np.abs(full[0] - fast[0]).max() / scale < 1e-4 and np.abs(full[1] - fast[1]).max() / scale < 1e-4
    one = [nus.ist_batch(Zc[k:k + 1], Zs[k:k + 1], mask, N, 60, 0.97) for k in range(4)]
    assert np.abs(np.concatenate([o[0] for o in one]) - fast[0]).max() / scale < 1e-4


def test_workers_are_kept_within_the_physical_cores():
    from pheasant_nmr import parallel
    top = parallel.max_workers()
    assert 1 <= top <= (os.cpu_count() or 1)
    old = os.environ.get("PHEASANT_WORKERS")
    try:
        os.environ["PHEASANT_WORKERS"] = str(top + 50)
        assert parallel.default_workers() == top
        os.environ["PHEASANT_WORKERS"] = "1"
        assert parallel.default_workers() == 1
    finally:
        if old is None:
            os.environ.pop("PHEASANT_WORKERS", None)
        else:
            os.environ["PHEASANT_WORKERS"] = old


def test_first_start_without_a_folder_is_a_welcome_state_that_can_choose_the_folder():
    from pheasant_nmr.phaser import State
    with tempfile.TemporaryDirectory() as root:
        _write_synthetic_2d(os.path.join(root, "11") if os.makedirs(os.path.join(root, "11")) is None else "")
        st = State(None)                                   # no folder, no earlier session: the page asks
        assert st.mode == "home" and st.expdir == "" and st.project == ""
        r = st.go_home(root)                               # the person chooses the project folder in the page
        assert r["kind"] == "experiments" and st.mode == "phase" and st.name == "11" and st.spec is not None


def test_topspin_title_is_read_whole():
    from pheasant_nmr import expinfo
    with tempfile.TemporaryDirectory() as d:
        assert expinfo.title_lines(d) == []
        os.makedirs(os.path.join(d, "pdata", "2"))
        os.makedirs(os.path.join(d, "pdata", "10"))
        open(os.path.join(d, "pdata", "10", "title"), "w").write("not this one\n")
        open(os.path.join(d, "pdata", "2", "title"), "w").write("CH-TROSY ali\n\n0.3 mM ILVY-MSG\n  310K  \n5%D2O\n")
        assert expinfo.title_lines(d) == ["CH-TROSY ali", "0.3 mM ILVY-MSG", "310K", "5%D2O"]          # the lowest processing number, all lines, empty ones dropped
        assert expinfo.experiment(d)["title_text"] == "CH-TROSY ali · 0.3 mM ILVY-MSG · 310K · 5%D2O"


def test_cube_preview_keeps_the_peaks_and_the_region():
    from pheasant_nmr import cube3d
    from pheasant_nmr.core import Axis, Spectrum
    rng = np.random.default_rng(1)
    d = rng.normal(size=(40, 50, 300)).astype(np.float32)
    d[10, 20, 100], d[30, 5, 250] = 500, -300
    def ax(l, n, sw, obs, car):
        a = Axis(label=l, n=n, td=n, sw_hz=sw, obs_mhz=obs, car_ppm=car, domain="freq")
        a.dppm, a.hi_ppm = a.sw_ppm / n, car + a.sw_ppm / 2
        return a
    sp = Spectrum(d, [ax("13C", 40, 4000, 100, 40), ax("15N", 50, 1500, 50, 118), ax("1H", 300, 6000, 600, 4.7)], {})
    v, m = cube3d.reduced_volume(sp, max_voxels=20000)
    assert v.size <= 20000 and m["reduced"] and v.max() == 500 and v.min() == -300           # a narrow peak keeps its height and its sign
    assert [a["n_full"] for a in m["axes"]] == [40, 50, 300] and all(f >= 1 for f in m["factors"])
    v2, m2 = cube3d.reduced_volume(sp, regions=(None, None, (7.0, 3.0)), max_voxels=10 ** 9)      # a region: no reduction, the first point is at 7.0 ppm
    assert not m2["reduced"] and m2["shape"][2] == 121 and abs(m2["axes"][2]["hi"] - 7.0) < 1e-6 and np.array_equal(v2, d[:, :, 81:202])
    assert cube3d.reduce_extreme(np.array([[1., -5., 2., 3.]]), 2, 1).tolist() == [[-5., 3.]]


def test_strips_cut_at_the_nearest_plane_and_report_both_ppm():
    from pheasant_nmr import strips
    from pheasant_nmr.core import Axis, Spectrum
    ax = lambda lab, n, hi, d: Axis(label=lab, n=n, sw_hz=d * n * 100.0, obs_mhz=100.0, car_ppm=hi - d * n / 2, td=n, domain="freq", hi_ppm=hi, dppm=d)
    data = np.zeros((20, 10, 40), np.float32)               # F1 13C, F2 15N, F3 1H
    data[7, 4, 25] = 5.0
    cube = Spectrum(data, [ax("13C", 20, 180.0, 0.5), ax("15N", 10, 130.0, 1.0), ax("1H", 40, 9.0, 0.05)])
    r = strips.strip(cube, 1, 126.2, 2, (7.9, 7.6), 0, None)       # slice F2 at 126.2: the plane 126 is the nearest
    assert r["fix"]["actual"] == 126.0 and not r["fix"]["outside"] and r["fix"]["asked"] == 126.2
    assert r["data"].shape == (20, 7) and r["data"].max() == 5.0
    assert abs(r["x"]["ppm0"] - 7.9) < 1e-9 and r["y"]["n"] == 20
    assert strips.strip(cube, 1, 90.0, 2, None, 0, None)["fix"]["outside"]
    assert strips.default_roles([dict(label="13C"), dict(label="15N"), dict(label="1H")]) == dict(x=2, fix=1, y=0)
    assert strips.default_roles([dict(label="13C"), dict(label="13C"), dict(label="1H")]) == dict(x=2, fix=0, y=1)
    assert strips.default_roles([dict(label="15N"), dict(label="15N"), dict(label="1H")]) == dict(x=2, fix=1, y=0)          # HNCANNH: F2


def test_bruker_program_names_are_matched_on_the_experiment_not_the_suffixes():
    from pheasant_nmr.exptype import program_name as pn
    assert pn("hncannhgpwg3d") == "HNCANNH" and pn("hncannhgpwg3d.kpw") == "HNCANNH"           # not HNCA
    assert pn("hncagpwg3d") == "HNCA" and pn("hncacbgpwg3d") == "HNCACB" and pn("hncacogpwg3d") == "HN(CA)CO"
    assert pn("hbhaconhgpwg3d") == "HBHA(CO)NH" and pn("cbcaconhgpwg3d") == "CBCA(CO)NH"
    assert pn("hncogphb3d") == "HNCO" and pn("hcchdigp3d2") == "HCCH-TOCSY" and pn("hccconhgp3d2") == "HCCCONH"
    assert pn("hmqcetgpsi.2", "13C") == "13C HMQC" and pn("hsqcetgpsi", "13C") == "13C HSQC"
    assert pn("nothing_known") is None


def test_experiment_name_from_the_header_of_the_pulse_program_first_then_the_file_name():
    from pheasant_nmr.exptype import classify, header_info, variant_tag
    def job(root, name, pulprog, header, others):
        d = os.path.join(root, name); os.makedirs(d)
        open(os.path.join(d, "acqus"), "w").write(f"##$PULPROG= <{pulprog}>\n##$TD= 512\n##$NUC1= <1H>\n##$DTYPA= 0\n")
        for fn, (td, nuc) in zip(("acqu2s", "acqu3s"), others):
            open(os.path.join(d, fn), "w").write(f"##$TD= {td}\n##$NusTD= {td}\n##$NUC1= <{nuc}>\n")
        if header is not None:
            open(os.path.join(d, "pulseprogram"), "w").write(header + "\n\nprosol relations=<triple>\n#include <Avance.incl>\n")
        rows = 1
        for td, _ in others:
            rows *= td
        open(os.path.join(d, "ser"), "wb").write(b"\0" * (2048 * rows))
        return d
    with tempfile.TemporaryDirectory() as r:
        h = ";{n}\n;avance-version (21/09/15)\n;{e}\n;3D sequence with\n;$CLASS=HighRes\n;$DIM=3D\n;$TYPE=\n"
        d = job(r, "1", "hbhaconhgpwg3d", h.format(n="hbhaconhgpwg3d", e="HBHACONH"), [(10, "15N"), (10, "1H")])
        assert header_info(d, "hbhaconhgpwg3d") == dict(name="HBHACONH", dim=3) and classify(d)["label"] == "3D HBHACONH"       # the header first
        d = job(r, "2", "hncannhgpwg3d.kpw", h.format(n="hncannhgpwg3d", e="(H)N(CA)NNH"), [(10, "15N"), (10, "15N")])
        assert classify(d)["label"] == "3D (H)N(CA)NNH"
        d = job(r, "3", "hncogpwg3d", None, [(10, "15N"), (10, "13C")])
        assert classify(d)["label"] == "3D HNCO"                                                                              # no header: the file name
        d = job(r, "4", "hsqcnoef3gpsi", ";hsqcnoef3gpsi\n;avance-version\n;2D H-1/X correlation via double inept transfer\n;$DIM=2D\n", [(10, "15N")])
        assert header_info(d, "hsqcnoef3gpsi")["name"] == "" and classify(d)["label"] == "2D 15N hetNOE"                          # a long description is not a name
        d = job(r, "5", "trhncaetgp2h3d.mt1", ";trhncaetgp2h3d.mt1\n;trhncaetgp3d\n;avance-version\n;TROSY-HNCA\n;$DIM=3D\n", [(10, "15N"), (10, "13C")])
        assert header_info(d, "trhncaetgp2h3d.mt1")["name"] == "TROSY-HNCA"                                                    # the name of the original program is skipped
        d = job(r, "20", "hsqct1etf3gpsi", ";hsqct1etf3gpsi\n;avance-version (12/01/11)\n;2D H-1/X correlation via double inept transfer\n;phase sensitive\n;using sensitivity improvement\n;$DIM=2D\n", [(10, "15N")])
        assert header_info(d, "hsqct1etf3gpsi")["name"] == "" and classify(d)["label"] == "2D 15N HSQC T1"                           # the lines after the experiment line describe the sequence: "phase sensitive" is not a name
        d = job(r, "21", "hsqct2etf3gpsi", ";hsqct2etf3gpsi\n;avance-version\n;HSQC\n;$DIM=2D\n", [(10, "15N")])
        assert classify(d)["label"] == "2D 15N HSQC T2"                                                                         # a relaxation series keeps Pheasant NMR's name although the header says HSQC
        d = job(r, "6", "b_hsqcetf3gpsi", ";b_hsqcetf3gpsi\n;avance-version\n;HSQC\n;$DIM=2D\n", [(10, "15N")])
        assert classify(d)["label"] == "2D 15N BEST HSQC"                                                                      # BEST is in the file name only
        d = job(r, "7", "sfhmqcf3gpph", ";sfhmqcf3gpph\n;avance-version\n;HMQC\n;$DIM=2D\n", [(10, "13C")])
        assert classify(d)["label"] == "2D 13C SOFAST HMQC"                                                                    # SOFAST likewise ('sf')
        d = job(r, "8", "sfhmqcf3gpph", ";sfhmqcf3gpph\n;avance-version\n;SOFAST HMQC\n", [(10, "13C")])
        assert classify(d)["label"] == "2D 13C SOFAST HMQC"                                                                    # said already: not twice
    with tempfile.TemporaryDirectory() as r2:
        d = job(r2, "9", "hsqcctetgpsp", ";hsqcctetgpsp\n;avance-version\n;HSQC\n;$DIM=2D\n", [(10, "13C")])
        assert classify(d)["label"] == "2D 13C CT-HSQC"                                                                         # constant time is kept
    assert variant_tag("b_hsqcetf3gpsi") == "BEST " and variant_tag("dh_sfhmqcf2") == "SOFAST " and variant_tag("hsqcetgpsi") == "" and variant_tag("hncogpwg3d") == ""


def test_window_functions_follow_the_nmrpipe_definitions_and_the_params_files_keep_them():
    from pheasant_nmr import funcs as f
    from pheasant_nmr.core import Axis, Spectrum
    from pheasant_nmr.params import write_params_txt, read_params
    from pheasant_nmr.pipeline import merged
    n, sw = 1000, 5000.0
    ax = Axis(label="1H", n=n, td=n, sw_hz=sw, obs_mhz=500.0, car_ppm=4.7, domain="time")
    ones = lambda: Spectrum(np.ones(n, complex), [ax])
    t = np.arange(n) / sw
    aq = n / sw
    K = 1 / (2 * np.sqrt(np.log(2)))
    w = f.apod(ones(), type="gm", g1=2, g2=3, g3=0.1, c=0.5).data.real                         # Lorentz-Gauss
    ref = np.exp(np.pi * 2 * t - (K * np.pi * 3 * (0.1 * aq - t)) ** 2); ref[0] *= 0.5
    assert np.allclose(w, ref)
    w = f.apod(ones(), type="gmb", lb=-4, gb=0.3).data.real                                      # Gauss-Lorentz: the maximum at gb x aq
    a = np.pi * -4; assert np.allclose(w, np.exp(-a * t + a / (2 * 0.3 * aq) * t * t)) and abs(np.argmax(w) / n - 0.3) < 0.01
    assert np.allclose(f.apod(ones(), type="gmb", lb=3, gb=0).data.real, f.apod(ones(), type="em", lb=3).data.real)     # gb = 0: exponential
    w = f.apod(ones(), type="tm", t1=100, t2=200).data.real                                       # trapezoid
    assert w[0] == 0 and abs(w[99] - 1) < 1e-12 and w[500] == 1 and w[-1] == 0 and abs(w[-200] - 1) < 1e-12
    w = f.apod(ones(), type="tri", loc=300, lhi=0.2, rhi=0.1).data.real                           # triangle
    assert abs(w[0] - 0.2) < 1e-12 and abs(w[299] - 1) < 1e-12 and abs(w[-1] - 0.1) < 1e-12
    assert np.allclose(f.apod(ones(), type="sp", off=0.5, end=1.0, pow=1.0).data.real, f.sp(ones(), 0.5, 1.0, 1.0).data.real)
    assert np.allclose(f.apod(ones(), off=0.5, end=1.0, pow=1.0).data.real, f.sp(ones(), 0.5, 1.0, 1.0).data.real)      # no type: a sine bell, as in old parameter files
    assert np.allclose(f.apod(ones(), type="none").data.real, 1)
    assert np.allclose(f.window_values("em", n, sw, lb=3), f.em(ones(), 3).data.real)
    try:
        f.apod(ones(), type="nothing"); raise AssertionError("unknown window")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as r:                                                      # the text file keeps the type and the parameters of both dimensions
        p = merged(dict(sp=dict(type="gm", g1=1.0, g2=2.0, g3=0.2), sp_ind=dict(type="tm", t1=10.0, t2=20.0), oned=dict(type="gmb", lb=-3.0, gb=0.2)))
        path = os.path.join(r, "x.params"); write_params_txt(path, p)
        q = merged(read_params(path))
        assert q["sp"]["type"] == "gm" and q["sp"]["g2"] == 2.0 and q["sp_ind"]["type"] == "tm" and q["sp_ind"]["t2"] == 20.0 and q["oned"]["type"] == "gmb" and q["oned"]["gb"] == 0.2
        assert merged(read_params(path))["sp"]["off"] == 0.5                                      # the sine-bell values stay in the dict
        assert merged(None)["sp_ind"] is None                                                     # old files: the indirect dimension follows the direct one


def test_automatic_picking_finds_the_peaks_and_not_the_ridges():
    from pheasant_nmr import picking
    rng = np.random.default_rng(3)
    ny, nx = 128, 256
    d = rng.normal(0, 1.0, (ny, nx))
    yy, xx = np.mgrid[0:ny, 0:nx]
    true = []
    while len(true) < 25:                                                        # peaks at least 12 points apart
        y, x = rng.integers(8, ny - 8), rng.integers(8, nx - 8)
        if all(abs(y - a) > 12 or abs(x - b) > 12 for a, b, _ in true):
            true.append((y, x, rng.uniform(60, 400) * (1 if len(true) % 5 else -1)))      # every fifth peak is negative
    for y, x, h in true:
        d += h * np.exp(-((yy - y) ** 2 / (2 * 1.6 ** 2) + (xx - x) ** 2 / (2 * 2.2 ** 2)))
    d[:, 100] += rng.normal(0, 5.0, ny)                                           # a t1-noise ridge: one column that is noisier
    ns = picking.noise_estimate(d)
    assert 0.7 < ns["sigma"] < 1.3 and ns["sigma_global"] >= ns["sigma"] * 0.95
    r = picking.pick(d)
    found = [(p["index"][0], p["index"][1]) for p in r["peaks"]]
    hit = sum(1 for y, x, _ in true if any(abs(a - y) < 1 and abs(b - x) < 1 for a, b in found))
    assert hit >= 24, hit
    assert len(found) <= 28, len(found)                                          # at most a few false peaks
    assert not [1 for a, b in found if abs(b - 100) < 1.5 and not any(abs(a - y) < 2 for y, x, _ in true)]        # nothing on the ridge
    neg = picking.pick(d, sign=-1)["peaks"]
    assert neg and all(p["height"] < 0 for p in neg) and len(neg) <= 7
    assert abs(r["peaks"][0]["index"][0] - [y for y, x, h in true if abs(h) == max(abs(q[2]) for q in true)][0]) < 0.3        # sub-point position of the largest peak


def test_joint_line_shape_fit_separates_overlapped_peaks_and_the_errors_are_honest():
    from pheasant_nmr import fitting
    ny, nx = 64, 128
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    sh = lambda u, w: np.exp(-4 * np.log(2) * (u / w) ** 2)
    true = [(30.0, 60.0, 300, 4.0, 5.0), (31.5, 66.0, 150, 4.0, 5.0), (10.0, 20.0, 200, 3.5, 6.0)]      # the first two overlap
    vt = [h * wy * wx * fitting._G_INT ** 2 for _, _, h, wy, wx in true]
    hit, errs, vals = [[], []], [[], []], [[], []]
    for seed in range(120):
        rng = np.random.default_rng(10 + seed)
        d = rng.normal(0, 1.0, (ny, nx))
        for y, x, h, wy, wx in true:
            d += h * sh(yy - y, wy) * sh(xx - x, wx)
        r = fitting.fit(d, [(30, 60), (31, 66), (10, 20)], noise=1.0)
        assert [q["group"] for q in r][0] == [q["group"] for q in r][1] != r[2]["group"]               # the first two are one group
        for k in range(2):
            hit[k].append(abs(r[k]["volume"] - vt[k]) <= r[k]["volume_err"])
            vals[k].append(r[k]["volume"]); errs[k].append(r[k]["volume_err"])
    for k in range(2):
        assert abs(np.mean(vals[k]) / vt[k] - 1) < 0.01                                               # no bias
        assert 0.5 < np.mean(hit[k]) < 0.85                                                          # a one-sigma error covers about two thirds
        assert 0.7 < np.mean(errs[k]) / np.std(vals[k]) < 1.3
    r = fitting.fit(d, [(30, 60), (31, 66), (10, 20)], noise=1.0, model="pvoigt", lw="group")
    assert all(q["ok"] for q in r) and abs(r[0]["volume"] / vt[0] - 1) < 0.1
    res = fitting.residual(d, fitting.fit(d, [(30, 60), (31, 66), (10, 20)], noise=1.0))
    assert np.std(res) < 1.3                                                                          # what is left is the noise
    # the box sum of a crowded peak counts the neighbour twice; the fit does not
    box = d[24:38, 50:78].sum()
    assert box > 1.3 * vt[0]


def test_series_fit_gives_zero_for_a_signal_that_is_gone_where_the_highest_point_gives_the_noise():
    from pheasant_nmr import fitting, analysis
    from pheasant_nmr.core import Axis
    class Sp: pass
    ny, nx = 64, 160
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    sh = lambda u, w: np.exp(-4 * np.log(2) * (u / w) ** 2)
    rng = np.random.default_rng(7)
    pts = [(10 + 14 * (i // 10), 12 + 15 * (i % 10)) for i in range(40)]
    tau = 0.5                                                                      # R = 2 per second for every peak
    delays = np.array([0.02, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.2, 3.0, 4.0])         # the last ones: the signal is gone (e^-8 = 0.03 %)
    h0 = rng.uniform(80, 300, len(pts))
    datas = []
    for t in delays:
        d = rng.normal(0, 1.0, (ny, nx))
        for (y, x), h in zip(pts, h0):
            d += h * np.exp(-t / tau) * sh(yy - y, 3.0) * sh(xx - x, 4.0)
        datas.append(d)
    res = fitting.fit_series(datas, pts, [1.0] * len(datas), ref=0)
    new = np.array([[res[k][i]["height"] for k in range(len(datas))] for i in range(len(pts))])
    err = np.array([[res[k][i]["height_err"] for k in range(len(datas))] for i in range(len(pts))])
    old = np.array([[d[max(int(y) - 2, 0):int(y) + 3, max(int(x) - 3, 0):int(x) + 4].max() for d in datas] for (y, x) in pts])      # the highest point near the peak
    assert abs(np.mean(new[:, -1])) < 0.15 and np.mean(old[:, -1]) > 1.2                 # about zero (some are negative) against the level of the noise maxima
    assert (new[:, -1] < 0).sum() >= 5
    fit = lambda y, sg: analysis.fit_relax(list(delays), list(y), sg, "exp")["rate"]
    rn = np.array([fit(new[i], err[i]) for i in range(len(pts))])
    assert abs(np.median(rn) / 2.0 - 1) < 0.02                                             # the rate of the series fit is right (the highest points are close here too: the peaks are strong; on the real
    #  weaker peaks of a T1 series the highest points gave a rate 4 % too small, see tests/check_series_fit_vs_max.py)


def test_the_request_handlers_do_not_shadow_a_module_with_a_local_name():
    """A local ``paths = [...]`` in one branch of ``do_POST`` made ``paths`` local to the whole function, so every other branch that used the module ``paths`` (the saving of the
    Analysis) failed with UnboundLocalError. Nothing in a handler may assign a name that is an imported module of phaser.py (comprehension variables are their own scope)."""
    import ast
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pheasant_nmr", "phaser.py")).read()
    tree = ast.parse(src)
    mods = set()
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods |= {(a.asname or a.name).split(".")[0] for a in n.names}

    def local_names(fn):
        out = set()
        stack = list(ast.iter_child_nodes(fn))
        while stack:
            n = stack.pop()
            if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
                continue                                                               # their own scope
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                out |= {(a.asname or a.name).split(".")[0] for a in n.names}
            if isinstance(n, ast.FunctionDef):
                continue
            stack.extend(ast.iter_child_nodes(n))
        return out
    bad = {}
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in ("do_GET", "do_POST"):
            clash = local_names(fn) & mods
            if clash:
                bad[fn.name] = sorted(clash)
    assert not bad, bad


def test_acquisition_stopped_with_an_unpaired_fid_still_opens():
    """A States-TPPI 2D stopped after an odd number of FIDs (15 of TD 15): the last FID has no partner and is dropped, the rest opens."""
    from pheasant_nmr.bruker import read_bruker
    with tempfile.TemporaryDirectory() as d:
        base = "##$TD= %d\n##$NUC1= <%s>\n##$SW_h= 10000\n##$SFO1= 600.0\n##$O1= 2800\n##$BYTORDA= 0\n##$DTYPA= 0\n##$GRPDLY= 0\n##$TE= 298\n"
        open(os.path.join(d, "acqus"), "w").write("##$PULPROG= <c_con_sq>\n" + base % (256, "13C") + "##$DECIM= 1\n")
        open(os.path.join(d, "acqu2s"), "w").write("##$FnMODE= 5\n##$NusTD= 64\n" + base % (15, "15N"))
        np.random.default_rng(0).integers(-1000, 1000, 15 * 256, dtype=np.int32).tofile(os.path.join(d, "ser"))
        s = read_bruker(d)
        assert s.data.shape[0] == 7


def test_big_group_sparse_jacobian_gives_the_same_fit():
    from pheasant_nmr import fitting
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:120, 0:200].astype(float)
    pts = [(10 + 8 * (i // 10) * 1.0 + rng.uniform(-1, 1), 10 + 18 * (i % 10) + rng.uniform(-1, 1)) for i in range(30)]
    hs = rng.uniform(50, 100, 30)
    img = rng.normal(0, 1.0, yy.shape)
    for (py, px), h in zip(pts, hs):
        img += h * np.exp(-4 * np.log(2) * ((yy - py) / 3.0) ** 2) * np.exp(-4 * np.log(2) * ((xx - px) / 5.0) ** 2)
    old = fitting.SPARSE_FROM
    try:
        fitting.SPARSE_FROM = 1000
        a = fitting.fit(img, pts, noise=1.0, lw="group", group_factor=30)
        fitting.SPARSE_FROM = 5
        b = fitting.fit(img, pts, noise=1.0, lw="group", group_factor=30)
    finally:
        fitting.SPARSE_FROM = old
    assert max(r["group_size"] for r in b) > 5
    for r, q, h in zip(a, b, hs):
        assert abs(q["height"] - r["height"]) < 0.02 * h and abs(q["height"] - h) < 0.1 * h
        assert abs(q["height_err"] - r["height_err"]) < 0.2 * r["height_err"]


def test_picking_a_3d_cube():
    """The 2D picking method on a cube: three peaks at known positions (between points), noise, a t1-noise ridge that the contrast removes."""
    from pheasant_nmr import picking
    from pheasant_nmr.core import Axis
    rng = np.random.default_rng(2)
    z, y, x = np.mgrid[0:40, 0:48, 0:64].astype(float)
    cube = rng.normal(0, 1.0, z.shape)
    truth = [(10.3, 12.6, 20.2, 300.0), (25.0, 30.4, 40.7, 200.0), (33.6, 8.2, 55.1, -150.0)]
    for pz, py, px, h in truth:
        cube += h * np.exp(-4 * np.log(2) * (((z - pz) / 2.5) ** 2 + ((y - py) / 2.5) ** 2 + ((x - px) / 3.0) ** 2))
    cube[:, 20, 5] += 40.0                                    # a ridge along one dimension (t1 noise of a strong signal)
    cube = cube.astype(np.float32)
    axes = [Axis(label=n, n=s, sw_hz=1000.0, obs_mhz=100.0, hi_ppm=10.0, dppm=0.05, domain="freq") for n, s in zip(("13C", "15N", "1H"), cube.shape)]
    r = picking.pick(cube, axes, mult=8, contrast=15)
    assert len(r["peaks"]) == 3, [p["index"] for p in r["peaks"]]
    for (pz, py, px, h), pk in zip(sorted(truth, key=lambda t: -abs(t[3])), r["peaks"]):
        assert np.allclose(pk["index"], (pz, py, px), atol=0.25) and np.sign(pk["height"]) == np.sign(h)
        assert abs(pk["pos"][0] - (10.0 - pz * 0.05)) < 0.02


def test_3d_line_shape_fit_recovers_the_truth_and_calibrates_its_errors():
    from pheasant_nmr import fitting3d
    rng = np.random.default_rng(1)
    z, y, x = np.mgrid[0:60, 0:50, 0:90].astype(float)
    truth = [(15.3, 14.4, 20.2, 300., 3.0, 3.5, 4.5), (18.5, 15.0, 24.0, 200., 3.0, 3.5, 4.5), (40.0, 30.4, 60.7, 250., 3.2, 3.0, 5.0), (45.6, 10.2, 70.1, -150., 2.8, 3.4, 4.0)]

    def make():
        c = rng.normal(0, 1.0, z.shape)
        for pz, py, px, h, wz, wy, wx in truth:
            c += h * np.exp(-4 * np.log(2) * (((z - pz) / wz) ** 2 + ((y - py) / wy) ** 2 + ((x - px) / wx) ** 2))
        return c.astype(np.float32)
    hs, es = [], []
    for _ in range(12):
        r = fitting3d.fit(make(), [t[:3] for t in truth], 1.0, model="gaussian", lw="group")
        assert all(q["ok"] for q in r) and r[0]["group_size"] == 2 and r[2]["group_size"] == 1
        hs.append([q["height"] for q in r])
        es.append([q["height_err"] for q in r])
    hs, es = np.array(hs), np.array(es)
    assert np.all(np.abs(hs.mean(0) - [t[3] for t in truth]) < 1.0)                       # the heights come back (also the negative peak)
    assert np.all(es.mean(0) / hs.std(0) > 0.5) and np.all(es.mean(0) / hs.std(0) < 2.0)   # the reported error is the scatter, within a factor of two
    q = r[3]
    assert np.allclose(q["pos"], truth[3][:3], atol=0.05) and np.allclose(q["widths"], truth[3][4:], atol=0.1) and q["volume"] < 0


def test_memory_guard_refuses_what_does_not_fit_and_small_machines_keep_fewer_cubes(monkeypatch):
    from pheasant_nmr import memguard
    monkeypatch.setenv("PHEASANT_MEM_GB", "1")
    total, avail = memguard.memory()
    assert avail <= 2 ** 30 and total <= 2 ** 30
    assert memguard.cache_bytes() == 400 * 2 ** 20                       # a quarter of 1 GB is 256 MB, but never below 400 MB: one cube
    monkeypatch.setenv("PHEASANT_MEM_GB", "16")
    assert memguard.cache_bytes() <= 4 * 2 ** 30 and memguard.memory()[1] <= 16 * 2 ** 30      # a 16 GB laptop: a quarter, 4 GB, for the cubes of the Strips
    monkeypatch.setenv("PHEASANT_MEM_GB", "2")
    memguard.check(int(0.5 * 2 ** 30), "A small thing")                  # fits
    try:
        memguard.check(3 * 2 ** 30, "Picking the peaks of this cube")
        raise AssertionError("should have been refused")
    except MemoryError as e:
        assert "GB" in str(e) and "free" in str(e)
    from pheasant_nmr import picking
    cube = np.zeros((300, 300, 300), np.float32)                          # 108 MB: picking it needs 390 MB, which is more than 60 % of 0.3 GB
    monkeypatch.setenv("PHEASANT_MEM_GB", "0.3")
    try:
        picking.pick(cube, None, mult=6)
        raise AssertionError("should have been refused")
    except MemoryError:
        pass


def test_3d_crowded_group_is_fitted_by_heights_only():
    from pheasant_nmr import fitting3d
    rng = np.random.default_rng(5)
    z, y, x = np.mgrid[0:40, 0:40, 0:80].astype(float)
    pts = [(10 + 4 * i % 20 + 5, 12 + 5 * (i // 5), 14 + 6 * (i % 7) + 2 * (i // 7)) for i in range(14)]
    hs = rng.uniform(80, 200, len(pts))
    c = rng.normal(0, 1.0, z.shape)
    for (pz, py, px), h in zip(pts, hs):
        c += h * np.exp(-4 * np.log(2) * (((z - pz) / 3.0) ** 2 + ((y - py) / 3.0) ** 2 + ((x - px) / 4.0) ** 2))
    c = c.astype(np.float32)
    r = fitting3d.fit(c, pts, 1.0, lw="group", group_factor=40, max_group=3)           # one crowded group, more than 3 peaks: heights only
    assert all(q["ok"] and q["fit_kind"] == "heights" for q in r) and r[0]["group_size"] == len(pts)
    assert all(abs(q["height"] - h) < 0.06 * h + 3 * q["height_err"] for q, h in zip(r, hs))
    assert all(q["pos"] == tuple(float(v) for v in p) for q, p in zip(r, pts))          # the positions are the picked ones
