"""What the user tells about the sample and the experiment (it is not in the data), kept apart from the peaks.

Two places, the same small JSON file: ``<project>/PheasantNMR/sample.json`` (true for every experiment of the project) and ``<job>/PheasantNMR/sample.json`` (this experiment
only). A field of the experiment wins over the same field of the project; a field that is empty in both is unknown. Nothing is copied from one place to the
other: ``effective`` only reads both and says where each value came from.
"""
from __future__ import annotations

import json
import os

FORMAT = "pheasant-sample"
FORMATS = (FORMAT,)
VERSION = 1

# key -> (label, kind). kind: text, number (a float), long (a note)
FIELDS = dict(
    sample=("Sample / protein", "text"), labelling=("Isotope labelling", "text"), protein_uM=("Protein (uM)", "number"),
    ligand=("Ligand", "text"), ligand_uM=("Ligand (uM)", "number"), buffer=("Buffer / solvent", "text"), ph=("pH", "number"),
    salt=("Salt / ionic strength", "text"), temperature_K=("Temperature (K)", "number"), reference=("Referencing", "text"),
    construct=("Construct / mutant", "text"), notes=("Notes", "long"))


def clean(values) -> dict:
    """The values as the user typed them, checked: only the known keys, numbers as numbers (None when empty = clear the field), text trimmed (200 characters, a
    note 2000). Raises ValueError for an unknown key or a value that is not a number."""
    out = {}
    for k, v in (values or {}).items():
        if k not in FIELDS:
            raise ValueError(f"unknown field {k!r}")
        kind = FIELDS[k][1]
        if v is None or str(v).strip() == "":
            out[k] = None
        elif kind == "number":
            try:
                f = float(str(v).replace(",", "."))
            except ValueError:
                raise ValueError(f"{FIELDS[k][0]}: {v!r} is not a number")
            if not (f == f and abs(f) < 1e9):
                raise ValueError(f"{FIELDS[k][0]}: {v!r} is not a usable number")
            out[k] = f
        else:
            out[k] = str(v).strip()[: 2000 if kind == "long" else 200]
    return out


def path(folder: str) -> str:
    """``<folder>/PheasantNMR/sample.json`` for a job folder or the project folder."""
    from . import paths
    return os.path.join(paths.out_dir(folder), "sample.json")


def load(folder: str) -> dict:
    """The values stored in one place ({} when there is no file or it cannot be read)."""
    try:
        d = json.load(open(path(folder)))
    except (OSError, ValueError):
        return {}
    v = d.get("values") if isinstance(d, dict) and d.get("format") in FORMATS else None
    return {k: x for k, x in (v or {}).items() if k in FIELDS and x not in (None, "")}


def save(folder: str, values: dict, scope: str) -> dict:
    """Merge cleaned ``values`` into the file of ``folder`` (None removes a field); returns what is stored now."""
    from . import __version__
    cur = load(folder)
    for k, v in clean(values).items():
        if v is None:
            cur.pop(k, None)
        else:
            cur[k] = v
    p = path(folder)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(dict(format=FORMAT, version=VERSION, pheasant=__version__, scope=scope, values=cur), fh, indent=1)
    os.replace(tmp, p)
    return cur


def effective(project: str, job: str) -> dict:
    """Value of every field that is known, from the experiment or else the project: ``{key: dict(value, source='experiment'|'project')}``."""
    out = {k: dict(value=v, source="project") for k, v in load(project).items()} if project else {}
    out.update({k: dict(value=v, source="experiment") for k, v in load(job).items()} if job else {})
    return out


def values(project: str, job: str) -> dict:
    return {k: x["value"] for k, x in effective(project, job).items()}
