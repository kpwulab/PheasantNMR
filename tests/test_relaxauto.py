"""autoRelax (relaxauto.py, named auto-R1-R2-hetNOE before)"""
import os

import pytest

from pheasant_nmr import relaxauto as RX
from pheasant_nmr import hdx as HX

ICV84 = "/path/to/lab-data"


def _res():
    rows = [dict(pid=1, label="A81N-A81H", resn=81, h=7.95, x=131.5, r1=0.861, r1_err=0.001, r2=2.219, r2_err=0.002, noe=0.0167, noe_err=0.0016, notes=[]),
            dict(pid=2, label="E38N-E38H", resn=38, h=8.26, x=120.5, r1=1.529, r1_err=0.01, r2=6.472, r2_err=0.084, noe=0.766, noe_err=0.0025, notes=[]),
            dict(pid=3, label="", resn=None, h=7.5, x=112.3, r1=None, r1_err=None, r2=5.0, r2_err=0.5, noe=None, noe_err=None, notes=["R1: no fit"])]
    jobs = dict(r1=dict(job="51", model="exp", heights="sfit", delays=[10, 50, 100]), r2=dict(job="52", model="exp", heights="sfit", delays=[0, 15.68]),
                noe=dict(job="53", heights="sfit", ref_file="53 · REF", noe_file="53 · NOE", roles="file names"))
    return dict(ref="11", jobs=jobs, rows=rows, log=[])


def test_derive_ratio_and_counts():
    r = RX.derive(_res())
    a = r["rows"][1]
    assert a["r2r1"] == pytest.approx(6.472 / 1.529)
    assert a["r2r1_err"] == pytest.approx(a["r2r1"] * ((0.01 / 1.529) ** 2 + (0.084 / 6.472) ** 2) ** 0.5)
    assert r["rows"][2]["r2r1"] is None                                   # no R1: no ratio
    s = r["summary"]
    assert (s["n"], s["r1"], s["r2"], s["noe"], s["r2r1"], s["noe_low"]) == (3, 2, 3, 2, 2, 1)


def test_methods_report_csv():
    r = RX.derive(_res())
    r.update(run="rx-test", pheasant="t", created="now", project="/x")
    M = RX.methods(r)
    titles = [m["title"] for m in M]
    assert titles[0] == "Spectra and peaks" and titles[-1] == "References"
    txt = RX.methods_text(r)
    assert "I = a * exp(b * t)" in txt and "line shape fit of the series" in txt
    # autoRelax shows only its own model and points to Data analysis > Relaxation for the others; that page still lists all four
    assert "autoRelax uses this model" in txt and "exp(-R * t) + c" not in txt and "(used here)" not in txt
    man = "\n".join(RX.methods_analysis("relax")[0]["lines"])
    assert "(used here)" in man and "exp(-R * t) + c" in man and "k * exp(-R * t)" in man and "autoRelax uses this model" not in man
    assert "hetNOE = I(saturated) / I(reference)" in txt and "Kay LE" in txt and "Farrow NA" in txt
    rep = RX.report_text(r)
    assert "EQUATIONS AND REFERENCES" in rep and "E38 " in rep and "E38N-E38H" not in rep
    csv = RX.rows_csv(r).splitlines()
    assert csv[0].startswith("residue,peak,1H,15N,R1") and csv[2].startswith("E38,2,") and len(csv) == 4
    # the tracking variant names its own height rule
    r["jobs"]["r1"]["heights"] = "track"
    assert "highest point near each peak" in RX.methods_text(r)


def test_list_entries_from_a_table():
    """hdx.list_peaks takes the entries of a peak table (dict name / entries) as well as a list file"""
    src = dict(name="peak table of job 11", entries=[dict(w1=120.0, w2=8.0, assign="A1N-A1H"), dict(w1=None, w2=8.1)])
    assert len(HX._list_entries(src)) == 1 and HX._list_name(src) == "peak table of job 11"


@pytest.mark.skipif(not os.path.isdir(ICV84), reason="lab data not here")
def test_icv84_jobs_found():
    """read only: T1 = 51 (vdlist), T2 = 52 (vclist x d31), hetNOE = 53 (interleaved), 54 / 55 = TopSpin split halves, peaks from 11"""
    J = RX.jobs(ICV84)
    d = J["default"]
    assert (d["r1"], d["r2"], d["noe"]) == ("51", "52", "53")
    assert d["ref"] == max(J["refs"], key=lambda r: (r["assigned"], r["peaks"]))["name"]       # the 1H / 15N table with the most assignments (not the 13C HSQC 12)
    assert "12" not in [r["name"] for r in J["refs"]]
    k = {o["name"]: o for o in J["jobs"]}
    assert k["51"]["nplanes"] == 12 and k["51"]["source"] == "vdlist"
    assert k["52"]["source"] == "vclist" and max(k["52"]["delays"]) == pytest.approx(14 * 15.68)
    assert k["54"]["kind"] == k["55"]["kind"] == "noe_split"


def test_methods_of_the_analyses():
    """Data analysis > Relaxation / Peak ratios show the same equations as autoRelax"""
    m = RX.methods_analysis("relax", "exp_off", "sfit")
    assert m[0]["lines"] == RX.methods_relax("exp_off", "sfit") and m[-1]["title"] == "References"
    assert RX.methods_analysis("noe", heights="track")[0]["lines"] == RX.methods_noe("track")


def test_overlap_type_counted_and_reported():
    r = _res()
    r["rows"][0]["overlap"] = True
    r["rows"][0]["notes"] = ["R1 overlap: shares its maximum with peak 9"]
    r["rows"][1]["overlap"] = r["rows"][2]["overlap"] = False
    r = RX.derive(r)
    assert (r["summary"]["overlap"], r["summary"]["overlap_bb"]) == (1, 1)
    r.update(run="rx-test", pheasant="t", created="now", project="/x")
    assert "overlap type       1 peaks. In the first plane" in RX.report_text(r)
    csv = RX.rows_csv(r).splitlines()
    assert csv[0].endswith("type,note") and ",overlap," in csv[1]
    assert "overlap" not in RX.derive(_res())["summary"]                  # runs made before the overlap type


def test_only_backbone_amides_reported():
    assert RX.is_backbone_amide(dict(atoms={"1H": "H", "15N": "N"}, label="N4N-N4H")) and RX.is_backbone_amide(dict(label="A81N-A81H"))
    for a in (dict(atoms={"1H": "HE22", "15N": "NE2"}, label="Q15NE2-Q15HE22"), dict(label="N4ND2-N4HD21"),
              dict(atoms={"1H": "HE1", "15N": "NE1"}, label="W5NE1-W5HE1"), dict(atoms={"1H": "HE", "15N": "NE"}, label="R7NE-R7HE"), {}):
        assert not RX.is_backbone_amide(a)


def test_ss_sources_project_file(tmp_path):
    pdb = "\n".join("ATOM  %5d  %-3s ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s" % (i * 4 + k + 1, a, i + 1, 1.5 * i, 0.3 * k, 0.0, a[0])
                    for i in range(6) for k, a in enumerate(("N", "CA", "C", "O"))) + "\nEND\n"
    (tmp_path / "x.pdb").write_text(pdb)
    S = RX.ss_sources(str(tmp_path))
    assert [o["id"] for o in S] == ["file:x.pdb"]
    d = RX.ss_get(str(tmp_path), "file:x.pdb")
    assert d["nums"] == [1, 2, 3, 4, 5, 6] and len(d["ss3"]) == 6
    with pytest.raises(ValueError):
        RX.ss_get(str(tmp_path), "file:../etc/passwd")


def test_relax_error_scaled_by_misfit():
    """sd x sqrt(chi2/dof) when the points scatter more than their errors, unchanged otherwise"""
    import numpy as np
    from pheasant_nmr import analysis as an
    rng = np.random.default_rng(3)
    t = np.linspace(0, 200, 12)
    y = 1e6 * np.exp(-t / 80) + rng.normal(0, 3e4, t.size)
    true = an.fit_relax(t, y, sigma=3e4)                 # errors as large as the scatter: not scaled (chi2/dof about 1 or below)
    small = an.fit_relax(t, y, sigma=1e4)                # errors 3x too small: chi2/dof about 9, sd scaled up by about 3
    assert small["chi2_dof"] > 1 and abs(small["err_scale"] - np.sqrt(small["chi2_dof"])) < 1e-9
    assert abs(small["rate"] - true["rate"]) / true["rate"] < 0.05
    assert 0.5 < small["rate_err"] / true["rate_err"] < 2.0      # the scaled error comes back to the size of the right one
    big = an.fit_relax(t, y, sigma=1e5)                  # errors larger than the scatter: never scaled down
    assert big["err_scale"] == 1.0 and big["chi2_dof"] < 1
    assert an.fit_relax(t, y)["err_scale"] == 1.0 and an.fit_relax(t, y)["chi2_dof"] is None     # no point errors: the residual scaling as before


def test_relax_monte_carlo_on_request():
    """covariance only by default; Monte Carlo errors (500 sets, fixed seed) only when asked for"""
    import numpy as np
    import pytest
    from scipy.optimize import least_squares
    from pheasant_nmr import analysis as an
    t = np.linspace(0, 200, 12)
    rng = np.random.default_rng(0)
    yg = 1e6 * np.exp(-t / 80) + rng.normal(0, 1e4, 12)
    good = an.fit_relax(t, yg, sigma=1e4)
    assert good["err_method"] == "covariance" and "mc_n" not in good and "rate_err_cov" not in good
    mg = an.fit_relax(t, yg, sigma=1e4, errors="monte_carlo")
    assert mg["err_method"] == "monte_carlo" and mg["rate"] == good["rate"] and mg["rate_err_cov"] == good["rate_err"] and mg["mc_n"] >= 490
    assert abs(mg["rate_err"] / good["rate_err"] - 1) < 0.2                       # good data: the two errors agree
    y = 1e6 * np.exp(-t / 80) + np.random.default_rng(3).normal(0, 3e5, 12)       # weak: the last points are below the noise
    bad = an.fit_relax(t, y, sigma=3e5)
    assert bad["err_method"] == "covariance" and bad["rate_err"] >= an.MC_FLAG * bad["rate"]
    mb = an.fit_relax(t, y, sigma=3e5, errors="monte_carlo")
    assert mb["err_method"] == "monte_carlo" and mb["rate_err_cov"] == bad["rate_err"] and mb["rate_mc_lo"] < mb["rate"] < mb["rate_mc_hi"]
    assert abs(mb["T_err"] - mb["rate_err"] / mb["rate"] ** 2) < 1e-12 * max(1, mb["T_err"])
    assert an.fit_relax(t, y, sigma=3e5, errors="monte_carlo")["rate_err"] == mb["rate_err"]      # fixed seed: the same data give the same error
    with pytest.raises(ValueError):
        an.fit_relax(t, y, sigma=3e5, errors="bootstrap")
    # the batch request passes the choice on
    b = an.fit_batch("relax", dict(t=list(t), series=[list(yg), list(y)], sigma=1e4, errors="monte_carlo"))
    assert [x["err_method"] for x in b] == ["monte_carlo", "monte_carlo"]
    assert [x["err_method"] for x in an.fit_batch("relax", dict(t=list(t), series=[list(yg)], sigma=1e4))] == ["covariance"]
    # the batched fits against scipy, one data set at a time (second implementation)
    p = np.array([good["a"], good["b"]])
    P, nf = an._mc_relax("exp", t, p, np.full(12, 1e4), n=100)
    g = np.random.default_rng(an.MC_SEED)
    Y = p[0] * np.exp(p[1] * t) + g.normal(0, 1, (100, 12)) * 1e4
    B = np.array([least_squares(lambda q: (q[0] * np.exp(q[1] * t) - yy) / 1e4, p, x_scale=np.abs(p)).x for yy in Y])
    assert nf == 0 and np.allclose(P, B, rtol=1e-5)
    for m, f in (("exp_off", lambda t: 1e6 * np.exp(-t / 60) + 1e5), ("sat", lambda t: 1e6 * (1 - np.exp(-t / 60))), ("inv", lambda t: 1e6 * (1 - 2 * np.exp(-t / 60)))):
        r = an.fit_relax(t, f(t) + np.random.default_rng(2).normal(0, 5e3, 12), 5e3, m, errors="monte_carlo")
        assert r["err_method"] == "monte_carlo" and r["mc_n"] >= 450, (m, r.get("mc_n"))


def test_mc_suggestion_rule():
    """sd >= 20 % of R flagged; Monte Carlo suggested when more than half the peaks of a rate are flagged"""
    from pheasant_nmr import analysis as an
    assert an.mc_suggestion([10, 10, 10, 10], [2, 2, 1, 1]) == dict(n=4, flagged=2, suggest=False)      # exactly half: not more than half
    assert an.mc_suggestion([10, 10, 10, 10], [2, 2, 2.5, 1]) == dict(n=4, flagged=3, suggest=True)
    assert an.mc_suggestion([10, -10, None, 0, 10], [1.99, 2, 5, 1, None]) == dict(n=2, flagged=1, suggest=False)   # |R|; no rate / no error / R 0 left out
    assert an.mc_suggestion([], []) == dict(n=0, flagged=0, suggest=False)


def test_summary_suggestion_per_rate():
    r = _res()
    for x in r["rows"]:
        if x.get("r2") is not None:
            x["r2_err"] = 0.3 * x["r2"]                 # every R2 flagged, R1 not
    r = RX.derive(r)
    s2, s1 = r["summary"]["sug_r2"], r["summary"]["sug_r1"]
    assert s2["suggest"] and s2["flagged"] == s2["n"] > 0 and not s1["suggest"]
    r.update(run="rx-test", pheasant="t", created="now", project="/x")
    txt = RX.report_text(r)
    assert "R2 errors" in txt and "consider Monte Carlo errors" in txt and "R1 errors" in txt
    assert txt.count("consider Monte Carlo") == 1
    r["rows"][0].setdefault("fit", {})["r2"] = dict(err_method="monte_carlo")
    r = RX.derive(r)
    r.update(run="rx-test", pheasant="t", created="now", project="/x")
    txt = RX.report_text(r)
    assert r["summary"]["mc_r2"] == 1 and "Monte Carlo (500 data sets per peak)" in txt and "consider Monte Carlo" not in txt
