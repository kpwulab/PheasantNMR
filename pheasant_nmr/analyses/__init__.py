"""Analyses as modules: a registry of declarations (see docs/ANALYSIS-MODULES.md).

A module is one file of this package that calls ``register(dict(...))``. It *declares* what its analysis produces for every peak (``outputs``) and, for the
analysis table, how to name the result (``suggest``). Nothing in a module writes anywhere by itself: the engine adds the outputs to the analysis table
(``results.py``) when the user asks for it.

  id, title, group   the key, the name of the page, 1d / 2d / 3d
  needs              what the analysis needs (spectra, roles, peaks)
  outputs            ``[dict(key, err, label, unit)]``: one value (and its error) for every peak
  suggest            ``suggest(request) -> (name, note)``, run on the server: the name proposed for the column of the analysis table (the user may change it) and a short
                     note; for the heteronuclear NOE the pair of spectra is recognised and the name is *hetNOE*, else *ratio*
"""
from __future__ import annotations

REGISTRY: dict = {}


def register(mod: dict) -> dict:
    for k in ("id", "title", "group"):
        if k not in mod:
            raise ValueError(f"an analysis needs {k!r}")
    REGISTRY[mod["id"]] = mod
    return mod


def get(analysis_id: str) -> dict:
    if analysis_id not in REGISTRY:
        raise ValueError(f"unknown analysis {analysis_id!r}")
    return REGISTRY[analysis_id]


def suggest(analysis_id: str, request: dict):
    """The proposed name and note for the analysis table: ``(name, note)``."""
    m = get(analysis_id)
    fn = m.get("suggest")
    if fn:
        return fn(request or {})
    return ((m.get("outputs") or [dict(label=m["id"])])[0].get("label") or m["id"], "")


def declarations() -> list:
    """What the page needs to know (JSON-safe: the functions stay on the server)."""
    return [dict(id=m["id"], title=m["title"], group=m["group"], outputs=m.get("outputs") or []) for m in REGISTRY.values()]


from . import ipap, noe, relax, titration  # noqa: E402,F401  (register IPAP J, Peak ratios, Relaxation, CSP / Kd)
