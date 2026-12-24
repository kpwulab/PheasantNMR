"""Pheasant NMR: NMRPipe-style processing of Bruker data, written in pure Python."""
from .core import Axis, Spectrum
from .bruker import read_bruker
from .ucsf import write_ucsf, read_ucsf
from . import funcs

__version__ = "0.9.6"
__codename__ = "Mikado"
import os as _os


def read(path: str):
    """Read a 2D data set: a ``.ucsf`` file (processed, real) or a Bruker
    experiment folder (time domain, hypercomplex)."""
    if _os.path.isdir(path):
        if _os.path.exists(_os.path.join(path, "acqus")):
            return read_bruker(path)
        raise ValueError(f"{path}: not a Bruker experiment folder (no acqus)")
    if path.lower().endswith(".ucsf"):
        return read_ucsf(path)
    raise ValueError(f"{path}: unsupported file type (expected .ucsf or a Bruker experiment folder)")


__all__ = ["Axis", "Spectrum", "read", "read_bruker", "read_ucsf", "write_ucsf", "funcs"]
