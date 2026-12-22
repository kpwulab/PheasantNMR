"""Compare Pheasant NMR to NMRPipe output on data/dataset-A1/11.
Needs nmrglue (test-only dependency) to read the reference files."""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import pheasant_nmr as w
from pheasant_nmr import funcs as f

EXP = os.path.join(ROOT, "data", "dataset-A1", "11")
REF = os.path.join(ROOT, "data", "reference", "exp11")


def _need(*mods):
    """These checks need the experimental data (not in the repository), NMRPipe reference files and nmrglue: skip otherwise."""
    try:
        import pytest
    except ImportError:
        pytest = None
    missing = [m for m in mods if m == "data" and not (os.path.isdir(EXP) and os.path.isdir(REF))]
    for m in mods:
        if m != "data":
            try:
                __import__(m)
            except ImportError:
                missing.append(m)
    if missing:
        if pytest:
            pytest.skip("needs " + ", ".join(missing))
        print("   (skipped: needs " + ", ".join(missing) + ")")
        return True
    return False


def process():
    s = w.read_bruker(EXP)
    s = f.sp(s, 0.5, 1, 1, 1); s = f.zf(s); s = f.ft(s)
    s = f.ps(s, -44.5, 0, di=True); s = f.ext(s, 12, 5.5)
    s = f.tp(s); s = f.sp(s, 0.5, 1, 1, 1); s = f.zf(s); s = f.ft(s)
    return f.ps(s, 0, 0, di=True)


def test_ft2_matches_nmrpipe():
    if _need("data", "nmrglue"):
        return
    import nmrglue as ng
    _, ref = ng.pipe.read(os.path.join(REF, "ref.ft2"))
    d = process().data
    assert d.shape == ref.shape
    assert abs(d - ref).max() / abs(ref).max() < 1e-5


def test_ucsf_matches_pipe2ucsf(tmp_path):
    if _need("data", "nmrglue"):
        return
    import nmrglue as ng
    out = str(tmp_path / "ours.ucsf")
    w.write_ucsf(out, process())
    dr, ref = ng.sparky.read(os.path.join(REF, "ref.ucsf"))
    do, d = ng.sparky.read(out)
    assert d.shape == ref.shape
    assert abs(d - ref).max() / abs(ref).max() < 1e-5
    for i in (1, 2):
        a, b = dr[f"w{i}"], do[f"w{i}"]
        assert a["nucleus"] == b["nucleus"] and a["npoints"] == b["npoints"]
        assert abs(a["xmtr_freq"] - b["xmtr_freq"]) < 1e-3   # centre ppm
        assert abs(a["spectral_width"] - b["spectral_width"]) < 1e-2


def test_poly_close_to_nmrpipe_poly():
    if _need("data", "nmrglue"):
        return
    """POLY is an independent implementation of the same idea, not a bit-exact port."""
    import nmrglue as ng
    _, ref = ng.pipe.read(os.path.join(REF, "ref.ft2"))
    _, refp = ng.pipe.read(os.path.join(REF, "ref_poly.ft2"))
    s = w.read_bruker(EXP)
    s = f.sp(s, 0.5, 1, 1, 1); s = f.zf(s); s = f.ft(s)
    s = f.ps(s, -44.5, 0, di=True); s = f.ext(s, 12, 5.5); s = f.poly(s, 4)
    s = f.tp(s); s = f.sp(s, 0.5, 1, 1, 1); s = f.zf(s); s = f.ft(s)
    s = f.poly(f.ps(s, 0, 0, di=True), 4)
    ours = s.data
    corr = np.corrcoef((ours - ref).ravel(), (refp - ref).ravel())[0, 1]
    rms = np.sqrt(np.mean((ours - refp) ** 2)) / ref.max()
    assert corr > 0.75 and rms < 0.005, (corr, rms)


def test_ucsf_roundtrip(tmp_path):
    if _need("data", "nmrglue"):
        return
    from pheasant_nmr.ucsf import read_ucsf
    s = process()
    out = str(tmp_path / "rt.ucsf")
    w.write_ucsf(out, s)
    r = read_ucsf(out)
    assert np.allclose(r.data, s.data.T.astype("f4"))          # file order = reversed dims
    assert [a.label for a in r.axes] == ["15N", "1H"]
    assert abs(r.axes[1].hi_ppm - s.axes[0].hi_ppm) < 1e-3


if __name__ == "__main__":
    import tempfile, pathlib
    test_ft2_matches_nmrpipe(); print("ft2 OK")
    test_ucsf_matches_pipe2ucsf(pathlib.Path(tempfile.mkdtemp())); print("ucsf OK")
    test_ucsf_roundtrip(pathlib.Path(tempfile.mkdtemp())); print("roundtrip OK")
    test_poly_close_to_nmrpipe_poly(); print("poly OK")
