"""Files that come from somebody else's project folder must not be able to run code or delete things they have no right to."""
import os
import pickle

import numpy as np
import pytest

from pheasant_nmr import safeload


class _Evil:
    def __reduce__(self):
        return (print, ("EVIL-CODE-RAN",))              # harmless stand-in for a call that a bad file could make


def test_checkpoint_with_code_is_refused(capsys):
    blob = pickle.dumps(dict(x=_Evil()))
    with pytest.raises(pickle.UnpicklingError):
        safeload.load_pickle(blob)
    assert "EVIL-CODE-RAN" not in capsys.readouterr().out


def test_checkpoint_with_data_is_read():
    d = dict(rd="R3", X5=np.arange(12.0).reshape(4, 3), peaks_state=[(1, 2.5, "a")], hb={"k": (1, 2)}, tors={}, minp=0.5, s={1, 2})
    r = safeload.load_pickle(pickle.dumps(d))
    assert r["rd"] == "R3" and np.array_equal(r["X5"], d["X5"]) and r["s"] == {1, 2} and r["hb"] == {"k": (1, 2)}


def test_only_a_project_of_the_list_can_have_its_files_deleted(tmp_path, monkeypatch):
    from pheasant_nmr import projects
    monkeypatch.setattr(projects, "_load", lambda: [])
    victim = tmp_path / "somewhere" / "data"
    victim.mkdir(parents=True)
    (victim / "keep.txt").write_text("x")
    with pytest.raises(ValueError):
        projects.delete(str(victim), "files", "data")
    assert (victim / "keep.txt").exists()


def test_the_home_folder_is_never_deleted(tmp_path, monkeypatch):
    """HOME is a fake folder inside tmp_path, so nothing real can be touched even if the check were missing"""
    from pheasant_nmr import projects
    fake = tmp_path / "fakehome"
    fake.mkdir()
    (fake / "keep.txt").write_text("x")
    monkeypatch.setenv("HOME", str(fake))
    monkeypatch.setattr(projects, "_load", lambda: [dict(path=str(fake), name="fakehome")])
    with pytest.raises(ValueError):
        projects.delete(str(fake), "files", "fakehome")
    assert (fake / "keep.txt").exists()
