"""The calls the Pheasant NMR server makes: ``status``, ``run``.  Plain dicts in, plain dicts out (JSON-serialisable)."""
from __future__ import annotations

from . import bundle as bundle_mod
from . import checks, pdbio, readers


def status(bundle_path=None):
    """Is the model bundle available?  -> dict(ok, info or error, formats, searched)"""
    try:
        b = bundle_mod.load_bundle(bundle_path)
    except bundle_mod.BundleNotFound as e:
        return dict(ok=False, error=str(e), searched=bundle_mod.search_dirs(), formats=readers.FORMATS)
    return dict(ok=True, info=b.info(), formats=readers.FORMATS, version=checks.VERSION)


def run(shifts, fmt=None, sequence=None, structure=None, chain=None, use_plddt=False, correct_offsets="", offset="auto", entry=None, bundle_path=None,
        force=False, progress=None, first_residue=1, shifts_name=""):
    """shifts: a path or the text of a Sparky / Poky list, XEASY .prot (+ sequence), NMR-STAR, NEF or CSV (or a readers.ShiftTable);
    structure: a path or the text of a PDB / mmCIF file (optional).  Returns the result dict of ``checks.analyse``."""
    b = bundle_mod.load_bundle(bundle_path)
    if isinstance(shifts, readers.ShiftTable):
        table = shifts
    elif isinstance(shifts, (list, tuple)):                                  # several lists (HSQC, HNCA, HNCACB, ...): merged
        table = readers.merge([readers.read(x, fmt=fmt, sequence=sequence, name=x if isinstance(x, str) and "\n" not in x else "", entry=entry) for x in shifts])
    else:
        table = readers.read(shifts, fmt=fmt, sequence=sequence, name=shifts_name, entry=entry)
    S = pdbio.read_backbone(structure, chain) if structure else None
    return checks.analyse(b, table, structure=S, sequence=sequence, offset=offset, use_plddt=use_plddt, correct_offsets=correct_offsets, force=force,
                          progress=progress, first_residue=first_residue)
