"""The record of autoProcess, apart from the record of the manual processing (author
): ``<job>/PheasantNMR/PheasantNMR.autoprocess.json`` (2D) or ``PheasantNMR-3D.autoprocess.json`` (3D). The manual parameter files are not touched; the one
UCSF of the job is written by whichever ran last (its header comment says "autoProcess")."""
from __future__ import annotations

import datetime
import json
import os


def path(expdir: str, is3d: bool) -> str:
    from .. import paths
    return os.path.join(paths.out_dir(expdir), "PheasantNMR-3D.autoprocess.json" if is3d else "PheasantNMR.autoprocess.json")


def save(expdir: str, is3d: bool, result: dict, params: dict, output=None) -> str:
    from .. import __version__
    p = path(expdir, is3d)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    doc = dict(format=1, pheasant=__version__, saved=datetime.datetime.now().isoformat(timespec="seconds"), kind="3D" if is3d else "2D", output=output,
               result=result, params=params)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, p)
    return p


def load(expdir: str, is3d: bool):
    try:
        return json.load(open(path(expdir, is3d)))
    except (OSError, ValueError):
        return None
