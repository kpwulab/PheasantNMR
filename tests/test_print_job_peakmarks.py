"""print jobs keep the peak-mark options of the figure (labels, label font, X size, X line, colours) and nothing unknown"""
from pheasant_nmr import projects


def test_peakmark_options_are_kept(tmp_path):
    job = dict(name="fig1", fmt="pdf", size="single", wmm=85, hmode="prop", hmm=60,
               fopt=dict(plab="show", pfs="7.5", pxs=2, pxw=0.8, pxc="#00aa55", plc="#112233", junk=1))
    out = projects.set_print_jobs(str(tmp_path), [job])
    f = out[0]["fopt"]
    assert (f["plab"], f["pfs"], f["pxs"], f["pxw"], f["pxc"], f["plc"]) == ("show", 7.5, 2.0, 0.8, "#00aa55", "#112233")
    assert "junk" not in f
    assert projects.get_print_jobs(str(tmp_path))[0]["fopt"]["pxc"] == "#00aa55"


def test_bad_values_are_dropped(tmp_path):
    job = dict(name="fig2", fopt=dict(plab="x", pfs=-3, pxs="a", pxc="red", plc="#12345"))
    f = projects.set_print_jobs(str(tmp_path), [job])[0]["fopt"]
    assert f["plab"] is None and f["pfs"] is None and f["pxs"] is None and f["pxc"] is None and f["plc"] is None
