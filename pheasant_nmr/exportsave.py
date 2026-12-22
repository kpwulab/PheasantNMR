"""Exported files into the project: every
file the page exports (tables, lists, plots, deposition files) is written to <project>/export/ instead of the browser's download folder. A name that is already there gets
" (2)", " (3)" ... so that an earlier export is never overwritten."""
from __future__ import annotations

import os
import re

FOLDER = "export"
MAX_BYTES = 200 * 1024 * 1024


def safe_name(name: str) -> str:
    n = os.path.basename(str(name or "").replace("\\", "/")).strip()
    n = re.sub(r"[\x00-\x1f/:*?\"<>|]", "_", n).lstrip(".")
    return n[:180] or "pheasant-export"


def save(project: str, name: str, data: bytes, folder: str = "", overwrite: bool = False) -> str:
    """writes ``data`` to <project>/export/<name> (a free name) and returns the path; ``folder``: one subfolder of export/ (the files of one report);
    ``overwrite``: replace a file of that name (the files of a report folder written again)"""
    if not project or not os.path.isdir(project):
        raise ValueError("no project folder is open: the file cannot be saved in the project")
    if len(data) > MAX_BYTES:
        raise ValueError("the file is larger than %d MB" % (MAX_BYTES // 1024 // 1024))
    d = os.path.join(project, FOLDER, safe_name(folder)) if folder else os.path.join(project, FOLDER)
    os.makedirs(d, exist_ok=True)
    n = safe_name(name)
    stem, ext = os.path.splitext(n)
    p, k = os.path.join(d, n), 2
    while os.path.exists(p) and not overwrite:
        p = os.path.join(d, "%s (%d)%s" % (stem, k, ext))
        k += 1
    tmp = p + ".part"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, p)
    return p
