import json, os
import numpy as np
from pheasant_nmr.autoassign import listaxis


def _write(root, job, dims, pos):
    os.makedirs(os.path.join(root, job, "PheasantNMR"))
    json.dump(dict(dims=[dict(axis=a) for a in dims], peaks=[dict(pos=[dict(ppm=float(x)) for x in p]) for p in pos]), open(os.path.join(root, job, "PheasantNMR", "peaks.json"), "w"))


def test_mirrored_15n_axis_is_flagged(tmp_path):
    rng = np.random.default_rng(1)
    H = np.c_[rng.uniform(7, 9.5, 60), rng.uniform(105, 130, 60)]
    root = str(tmp_path)
    _write(root, "h", ["1H", "15N"], H)
    ok = [[h, n, 2.0] for h, n in H]
    mir = [[h, 232.0 - n, 2.0] for h, n in H]
    _write(root, "ok", ["1H", "15N", "1H"], ok)
    _write(root, "mir", ["1H", "15N", "1H"], mir)
    assert listaxis.check(root, "ok", "h")["level"] == "ok"
    r = listaxis.check(root, "mir", "h")
    assert r["level"] == "mirrored" and abs(r["centre"] - 232.0) < 0.6 and "MIRRORED" in r["text"]
    assert listaxis.check(root, "nojob", "h") is None
