"""Structural quality of a model or an NMR ensemble: Ramachandran, rotamers, bond and angle geometry, clashes (heavy atoms and with hydrogens added), hydrogen bonds, salt bridges and other contacts.

The code in this package is ifacekit (https://github.com/kpwulab/ifacekit, MIT, the same author), copied on with its NMR ensemble analysis (``ensemble``, ``ensemblereport``) that was not released yet (ifacekit 0.7.6 plus
the unreleased changes of that day). It needs ``gemmi``, numpy and scipy; ifacekit's own command line, ligand report and web portal are not part of it. Changes to the copy are listed in ``docs/QUALITY.md``."""
__version__ = "0.7.6+nmr"
IFACEKIT_VERSION = "0.7.6 (unreleased NMR ensemble code of 2026-11-13)"

from .core import analyze, list_chains  # noqa: E402,F401
