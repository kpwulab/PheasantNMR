"""Strip picking at the HSQC peaks (strippick.py): run on a synthetic HCCH-TOCSY with a saved 13C-HSQC table (calibration found, nothing saved), save backs up the list first
and does not add a peak twice; the 2D strip for the page."""
import json
import os

import numpy as np

from pheasant_nmr import peaktable, strippick as SP
from test_tocsy_pick import _cube


def _project(tmp_path, hsqc):
    proj = tmp_path / "proj"
    for job in ("41", "42"):
        (proj / job).mkdir(parents=True)
    t = peaktable.new_table("41", [dict(axis="1H"), dict(axis="13C")], "2D 13C HSQC")
    t["peaks"] = [peaktable.new_peak(i + 1, [h, c]) for i, (c, h) in enumerate(hsqc)]
    peaktable.save(str(proj / "41"), t)
    t2 = peaktable.new_table("42", [dict(axis="1H"), dict(axis="13C"), dict(axis="1H")], "3D HCCH-TOCSY")
    t2["peaks"] = [peaktable.new_peak(1, [4.30, 56.0, 4.30])]
    peaktable.save(str(proj / "42"), t2)
    return str(proj)


def test_run_save_backup_and_strip(tmp_path):
    S, hsqc = _cube(0.5, 0.02)
    proj = _project(tmp_path, hsqc)
    r = SP.run(proj, "42", S, "HCCHTOCSY", "41")
    assert r["kind"] == "HCCH" and abs(r["calibration"]["d_heavy"] - 0.5) < 0.15 and abs(r["calibration"]["d_h"] - 0.02) < 0.01
    assert len(peaktable.load(os.path.join(proj, "42"))["peaks"]) == 1                     # nothing saved by run
    s1 = SP.save(proj, "42", S, 0.5, "add")
    assert s1["backup"] and os.path.isfile(s1["backup"]) and s1["added"] > 5
    s2 = SP.save(proj, "42", S, 0.5, "add")
    assert s2["added"] == 0                                                               # not twice
    st = SP.strip("42", S, 0)
    assert len(st["snr"]) == len(st["ax0"]) and len(st["snr"][0]) == len(st["hx"]) and st["peaks"]
