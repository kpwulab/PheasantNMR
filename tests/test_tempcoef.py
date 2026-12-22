"""temperature coefficients (tempcoef.py): the straight-line fit, the curvature beyond the common one, one maximum per peak, temperatures in file names"""
import numpy as np

from pheasant_nmr import tempcoef as T


def test_linfit_slope_and_curvature():
    t = np.arange(280.0, 321.0, 5.0)
    y = 8.5 - 0.004 * (t - 300)                                            # -4 ppb/K
    f = T._linfit(t, y)
    assert abs(f["slope"] * 1000 + 4.0) < 1e-9 and not f["curved"]
    q = 8.5 - 0.004 * (t - 300) - 2.5e-5 * (t - t.mean()) ** 2 + np.random.default_rng(0).normal(0, 2e-4, len(t))
    assert T._linfit(t, q)["curved"]                                     # curved on its own
    assert not T._linfit(t, q, common_quad=-2.5e-5)["curved"]            # ... but not beyond a curvature every peak shares


def test_step_one_maximum_per_peak():
    mx = [(120.0, 8.50, 1, 50.0), (120.05, 8.53, 1, 40.0), (110.0, 7.00, 1, 30.0)]
    r = T._step([(120.0, 8.50), (120.0, 8.51), (100.0, 6.0)], mx, 5.0, [1, 1, 1])
    assert r[0][:2] == (120.0, 8.50) and r[1][:2] == (120.05, 8.53) and r[2] is None


def test_temperature_in_file_names():
    m = [T._TK.search(n) for n in ("R4-hsqc-281K-2024.ucsf", "x_298.5K.ucsf", "hsqc.ucsf", "k1000Kd.ucsf")]
    assert float(m[0].group(1)) == 281 and float(m[1].group(1)) == 298.5 and m[2] is None


def test_methods_sections_and_pdf():
    """one "Equations and references" section for the page, the PDF and report.txt"""
    from pheasant_nmr import tempcoef as TC, pdfreport
    res = dict(water=dict(model="lock", rmsd_lock=0.0036, rmsd_carrier=0.0079), common_curvature=dict(h=-2.5e-5, x=-2.8e-5), axes=dict(x="15N"), ref_job="26")
    M = TC.methods(res)
    titles = [s["title"] for s in M]
    assert titles[-1] == "References" and "Temperature coefficient" in titles and "Hydrogen bonds" in titles
    txt = TC.methods_text(res)
    assert "7.83 - T / 96.9" in txt and "Baxter" in txt and "Cierpicki" in txt and "-4.6" in txt
    assert "Published work uses the amide 1H coefficient" in txt and "Tomlinson" in txt     # 15N in the table for reference, plots in 1H
    assert all(isinstance(x, str) for s in M for x in s["lines"])
    pdf = pdfreport.build("t", [dict(kind="methods", title="Equations and references", sections=M)])
    assert pdf.startswith(b"%PDF") and len(pdf) > 1000


def test_jobs_count_the_peak_table(tmp_path):
    """the peak table of a 2D job is offered as the assignment list: jobs gives its peaks and how many are assigned"""
    from pheasant_nmr import peakio, peaktable as PT, tempcoef as TC
    for n, te in (("11", 300.0), ("21", 281.0)):
        d = tmp_path / n
        d.mkdir()
        (d / "acqus").write_text("##$PULPROG= <hsqcetfpf3gpsi>\n##$TE= %.1f\n##$SFO1= 600.13\n##$NUC1= <1H>\n##$TD= 2048\n##$SW= 16\n" % te)
        (d / "acqu2s").write_text("##$NUC1= <15N>\n##$TD= 256\n##$SW= 32\n")
    t, _, _ = peakio.read("      Assignment         w1         w2\n\n G3N-H 111.992 8.739\n K4N-H 120.500 8.100\n ?-? 118.000 7.900\n", "poky", name="x")
    PT.save(str(tmp_path / "11"), t)
    J = {j["name"]: j for j in TC.jobs(str(tmp_path))["jobs"]}
    assert (J["11"]["peaks"], J["11"]["assigned"]) == (3, 2)
    assert (J["21"]["peaks"], J["21"]["assigned"]) == (0, 0)
