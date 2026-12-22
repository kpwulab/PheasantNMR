"""the choosers begin in the project folder when a project is open"""
from types import SimpleNamespace

from pheasant_nmr import phaser


def test_project_folder_first(tmp_path):
    proj, exp = tmp_path / "proj", tmp_path / "data" / "11"
    proj.mkdir(), exp.mkdir(parents=True)
    st = SimpleNamespace(project=str(proj), expdir=str(exp), allow_browse=True)
    assert phaser.default_dir(st) == str(proj)
    assert phaser.list_dir(str(proj), st)["places"][0] == dict(name="This project", path=str(proj))


def test_without_a_project_as_before(tmp_path):
    exp = tmp_path / "data" / "11"
    exp.mkdir(parents=True)
    assert phaser.default_dir(SimpleNamespace(project="", expdir=str(exp), allow_browse=True)) == str(tmp_path / "data")
    assert phaser.default_dir(SimpleNamespace(project="", expdir="", allow_browse=True)) == __import__("os").path.expanduser("~")
