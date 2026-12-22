"""Where Pheasant NMR looks for the person's settings and models, and its environment variables.

* environment variables ``PHEASANT_<NAME>`` (``env``): PHEASANT_WORKERS, PHEASANT_MEM_GB, PHEASANT_IST_BATCH, PHEASANT_SESSION, PHEASANT_MODELS, PHEASANT_CS_BUNDLE,
  PHEASANT_S2CS_MODEL, PHEASANT_OPENMM_PYTHON, PHEASANT_MOLSTAR;
* the folder of the person's files: ``$XDG_CONFIG_HOME/pheasant`` (default ``~/.config/pheasant``): session.json, settings.json, projects.json;
* the model folder: ``~/.pheasant/models``.
"""
from __future__ import annotations

import os


def env(name: str, default=None):
    """``$PHEASANT_<NAME>`` (``name`` with or without the prefix), else ``default`` (an empty value counts as not set)."""
    key = name if name.startswith("PHEASANT_") else "PHEASANT_" + name
    return os.environ.get(key) or default


def config_base() -> str:
    return os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")


def config_dir() -> str:
    return os.path.join(config_base(), "pheasant")


def model_dirs() -> list:
    """The folders of model files kept by the person."""
    return [os.path.join(os.path.expanduser("~"), ".pheasant", "models")]
