"""Chemical shift tool of the Pheasant NMR *Structure* tab: backbone shifts against the sequence and, optionally, a structure (numpy / scipy only).

    from pheasant_nmr.structure import cnnshift
    res = cnnshift.api.run("shifts.str", structure="model.pdb", use_plddt=True)       # dict, see docs/STRUCTURE.md
    print(cnnshift.report.to_text(res))
"""
from . import api, bundle, checks, net, pdbio, readers, report                      # noqa: F401
from .bundle import BundleNotFound                                                  # noqa: F401
from .checks import VERSION                                                         # noqa: F401
