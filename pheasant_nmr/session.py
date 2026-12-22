"""The last session of the browser app: which project folder and which job were open, so that the next start (or a restart of the server) comes back to them.

Kept in one small JSON file, ``$PHEASANT_SESSION`` or ``$XDG_CONFIG_HOME/pheasant/session.json`` (default ``~/.config/pheasant/session.json``)::

    {"last": "/path/to/project", "projects": {"/path/to/project": "21", ...}}

Only the server writes it (``State.remember``); reading or writing never raises: a damaged or unwritable file just means "no memory".
"""
from __future__ import annotations

import json
import os

from . import userdirs


def path() -> str:
    p = userdirs.env("PHEASANT_SESSION")
    if p:
        return p
    return os.path.join(userdirs.config_base(), "pheasant", "session.json")


def load() -> dict:
    try:
        d = json.load(open(path()))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def last_project():
    p = load().get("last")
    return p if isinstance(p, str) and os.path.isdir(p) else None


def last_job(project: str):
    """The job last open in ``project`` (a folder name) if it is still there, else None."""
    j = (load().get("projects") or {}).get(os.path.abspath(project))
    return j if isinstance(j, str) and os.path.exists(os.path.join(project, j)) else None


def save(project: str, job: str) -> None:
    try:
        d = load()
        projects = d.get("projects") if isinstance(d.get("projects"), dict) else {}
        project = os.path.abspath(project)
        projects.pop(project, None)
        projects[project] = job                                   # most recent last
        while len(projects) > 50:
            projects.pop(next(iter(projects)))
        os.makedirs(os.path.dirname(path()), exist_ok=True)
        tmp = path() + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(dict(last=project, projects=projects), fh, indent=1)
        os.replace(tmp, path())
    except OSError:
        pass
