"""The peaks follow the axes when the spectrum is shifted (referencing, calibration offsets)."""
import pytest

from pheasant_nmr import peaktable as pt


@pytest.fixture()
def frame(monkeypatch):
    cur = {"v": [0.0, 0.0]}
    monkeypatch.setattr(pt, "FRAME", lambda ed: cur["v"])
    return cur


def _table():
    t = pt.new_table("1", [dict(axis="1H"), dict(axis="15N")])
    t["peaks"].append(pt.new_peak(1, [8.0, 120.0]))
    t["peaks"].append(pt.new_peak(2, [7.5, 110.0]))
    return t


def _pos(t):
    return [[round(x["ppm"], 4) for x in q["pos"]] for q in t["peaks"]]


def test_save_stamps_the_frame_and_a_change_moves_the_peaks_back_and_forth(tmp_path, frame):
    pt.save(str(tmp_path), _table())
    frame["v"] = [0.036, 2.7]
    t = pt.load(str(tmp_path))
    assert _pos(t) == [[8.036, 122.7], [7.536, 112.7]] and t["spectrum"]["axis_shift"] == [0.036, 2.7]
    assert t["spectrum"]["frame_log"][0]["moved"] == [0.036, 2.7]
    assert _pos(pt.load(str(tmp_path))) == [[8.036, 122.7], [7.536, 112.7]]          # written back: a second read does not move them again
    frame["v"] = [0.0, 0.0]
    assert _pos(pt.load(str(tmp_path))) == [[8.0, 120.0], [7.5, 110.0]]


def test_an_older_table_is_stamped_not_moved_and_an_unknown_frame_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "FRAME", None)
    t = _table()
    pt.save(str(tmp_path), t)
    assert "axis_shift" not in pt.load(str(tmp_path))["spectrum"]
    monkeypatch.setattr(pt, "FRAME", lambda ed: [0.05, 0.1])
    assert _pos(pt.load(str(tmp_path))) == [[8.0, 120.0], [7.5, 110.0]] and pt.load(str(tmp_path))["spectrum"]["axis_shift"] == [0.05, 0.1]
    monkeypatch.setattr(pt, "FRAME", lambda ed: None)                                   # another job: not known
    assert _pos(pt.load(str(tmp_path))) == [[8.0, 120.0], [7.5, 110.0]]


def test_axis_shift_of_a_saved_spectrum_uses_the_parameters_it_was_made_with():
    """a job opened again
    shows its saved spectrum (made with the water referencing on) while the parameters of the session are the defaults (referencing off); the frame of the
    peaks must be that of the saved file, else every peak is moved by the referencing (R4 HX job 11: 0.035 ppm 1H, 0.055 ppm 15N)."""
    from types import SimpleNamespace as NS
    from pheasant_nmr.phaser import _axis_shift
    from pheasant_nmr.pipeline import merged
    spec = NS(axes=[NS(label="15N", obs_mhz=60.81, car_ppm=118.0), NS(label="1H", obs_mhz=600.13, car_ppm=4.70)], meta=dict(te=300.0))
    on = merged(dict(ref=dict(on=True)))
    processed = NS(mode="phase", expdir="/x", is3d=False, spec=spec, params=on, auto_ucsf=False)
    reopened = NS(mode="phase", expdir="/x", is3d=False, spec=spec, params=merged(None), auto_ucsf=True, view_frame=on)
    unknown = NS(mode="phase", expdir="/x", is3d=False, spec=spec, params=merged(None), auto_ucsf=True, view_frame=None)
    a = _axis_shift(processed)
    assert a is not None and abs(a[0]) > 0.01                            # the referencing moves the 1H axis
    assert _axis_shift(reopened) == a                                    # the saved file says how it was made: the same frame
    assert _axis_shift(unknown) is None                                  # a file that does not say: the table is left alone


def test_a_move_that_takes_the_peaks_off_the_spectrum_is_not_made(tmp_path, frame, monkeypatch):
    """before the peaks follow a new frame, ALIGN says which positions sit on the spectrum; positions clearly better where they are stay (a table
    stamped with a wrong frame), otherwise they move as before"""
    pt.save(str(tmp_path), _table())
    on = {"pos": [[8.0, 120.0], [7.5, 110.0]]}
    score = lambda ed, axes, pts: sum(1 for p in pts if [round(x, 4) for x in p] in on["pos"]) / len(pts)
    monkeypatch.setattr(pt, "ALIGN", score)
    frame["v"] = [0.036, 2.7]
    t = pt.load(str(tmp_path))
    assert _pos(t) == [[8.0, 120.0], [7.5, 110.0]] and t["spectrum"]["axis_shift"] == [0.036, 2.7] and t["spectrum"]["frame_log"][-1]["kept"]
    on["pos"] = []                                                       # neither the old nor the moved positions on the spectrum: the move is made, as before
    frame["v"] = [0.0, 0.0]
    assert _pos(pt.load(str(tmp_path))) == [[7.964, 117.3], [7.464, 107.3]]
