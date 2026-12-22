"""Project settings: the template is chosen with Pheasant's own chooser, which opens in the project folder."""
import os
import types

import pytest

from pheasant_nmr import phaser


def test_list_dir_structures(tmp_path):
    for n in ("model.pdb", "x.cif", "notes.txt", "run.tar"):
        (tmp_path / n).write_text("x")
    (tmp_path / "10").mkdir()
    (tmp_path / "10" / "acqus").write_text("")
    st = types.SimpleNamespace(allow_browse=True)
    kinds = {e["name"]: e["kind"] for e in phaser.list_dir(str(tmp_path), st, structures=True)["entries"]}
    assert kinds == {"10": "bruker", "model.pdb": "structure", "x.cif": "structure"}
    kinds = {e["name"]: e["kind"] for e in phaser.list_dir(str(tmp_path), st)["entries"]}
    assert "model.pdb" not in kinds                                   # other choosers do not list structure files
    with pytest.raises(PermissionError):
        phaser.list_dir(str(tmp_path), types.SimpleNamespace(allow_browse=False), structures=True)


def test_page_starts_in_the_project_folder():
    page = open(os.path.join(os.path.dirname(phaser.__file__), "phaser.html"), encoding="utf-8").read()
    assert "psTplWire(()=>(SH.cur&&SH.cur.path)||'')" in page and "structures:true" in page
    assert "const home=isNew?location:((SH.cur&&SH.cur.path)||'');" in page
