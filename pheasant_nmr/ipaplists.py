"""The peak lists of the up and of the down spectrum of an IPAP analysis, saved with the experiment: ``<job>/PheasantNMR/peaks-up.json`` and ``peaks-down.json`` (peak tables of the
same format as ``peaks.json``) and ``ipap.json`` (which spectra, which reference). The user makes them by transferring the peaks of the reference and moves them; the positions
differ afterwards, so every list can also be used and edited on its own. Nothing is searched here."""
from __future__ import annotations

import json
import os

from . import paths
from . import peaktable

NAMES = {"up": "peaks-up.json", "down": "peaks-down.json", "meta": "ipap.json"}


def path(job_dir: str, which: str) -> str:
    return os.path.join(paths.out_dir(job_dir), NAMES[which])


def _read(p):
    return json.load(open(p)) if os.path.isfile(p) else None


def load(job_dir: str) -> dict:
    return dict(meta=_read(path(job_dir, "meta")), up=_read(path(job_dir, "up")), down=_read(path(job_dir, "down")))


def _write(p, data):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, p)


def save(job_dir: str, meta: dict, up: dict, down: dict) -> list:
    for t in (up, down):
        if not isinstance(t, dict) or t.get("format") not in peaktable.FORMATS or not isinstance(t.get("peaks"), list):
            raise ValueError("not a Pheasant NMR peak table")
    if len(up["peaks"]) != len(down["peaks"]):
        raise ValueError("the up and the down list must hold the same peaks")
    done = []
    for which, t in (("up", up), ("down", down)):
        t["updated"] = peaktable.now()
        _write(path(job_dir, which), t)
        done.append(path(job_dir, which))
    _write(path(job_dir, "meta"), dict(meta or {}, updated=peaktable.now()))
    return done
