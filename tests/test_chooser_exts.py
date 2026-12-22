"""the file chooser of the file boxes: list_dir shows files of the asked kinds; ``exts`` of a query keeps only plain extensions"""
from types import SimpleNamespace

from pheasant_nmr import phaser


def test_list_dir_exts(tmp_path):
    for n in ("a.fasta", "b.txt", "c.pdb", "d.exe", "e.LIST"):
        (tmp_path / n).write_text("x")
    (tmp_path / "sub").mkdir()
    st = SimpleNamespace(project="", expdir="", allow_browse=True)
    r = phaser.list_dir(str(tmp_path), st, exts=(".fasta", ".list"))
    got = {e["name"]: e["kind"] for e in r["entries"]}
    assert got == {"a.fasta": "file", "e.LIST": "file", "sub": "dir"}


def test_exts_query_is_cleaned():
    assert phaser._exts({"exts": [".FASTA,.txt, ../x,.a b,,.verylongextension"]}) == (".fasta", ".txt")
    assert phaser._exts({}) == ()
