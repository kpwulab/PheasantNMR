"""exptype: the exact name of the TOCSY / CONH experiments from the nuclei that really evolve (exptype.evolving_name), and what SpinWeave makes of the names."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr import exptype                                  # noqa: E402
from pheasant_nmr.autoassign.service import guess_kind           # noqa: E402


def write_params(path, **kw):
    with open(path, "w") as f:
        f.write("##TITLE= Parameter file\n##JCAMPDX= 5.0\n")
        for k, v in kw.items():
            f.write("##$%s= %s\n" % (k, v))
        f.write("##END=\n")


def make3d(root, pulprog, nuc2, nuc3, cols=None, header_name=None, n=40):
    """a NUS 3D folder: two indirect dimensions of the nuclei ``nuc2`` (acqu2s) and ``nuc3`` (acqu3s); ``cols``: the nuslist (n, 2) or None for a random one that uses both"""
    os.makedirs(root, exist_ok=True)
    rng = np.random.default_rng(0)
    nl = cols if cols is not None else np.column_stack([rng.integers(0, 20, n), rng.integers(0, 30, n)])
    np.savetxt(os.path.join(root, "nuslist"), nl, fmt="%d")
    open(os.path.join(root, "ser"), "wb").write(b"\0" * (4 * 4 * len(nl) * 1024))
    write_params(os.path.join(root, "acqus"), TD=1024, SW_h=8000.0, SFO1=800.0, O1=3760, NUC1="<1H>", PULPROG="<%s>" % pulprog, NusAMOUNT=10)
    write_params(os.path.join(root, "acqu2s"), TD=1, NusTD=40, SW_h=2400.0, SFO1=80.0 if nuc2 == "15N" else 200.0, O1=700, NUC1="<%s>" % nuc2, FnMODE=5)
    write_params(os.path.join(root, "acqu3s"), TD=1, NusTD=60, SW_h=2400.0, SFO1=200.0 if nuc3 == "13C" else 800.0, O1=700, NUC1="<%s>" % nuc3, FnMODE=5)
    if header_name:
        open(os.path.join(root, "pulseprogram.precomp"), "w").write(";%s\n;avance-version (21/09/15)\n;%s\n;3D sequence with\n" % (pulprog, header_name))
    return root


def label(root):
    return exptype.classify(root)["label"]


@pytest.mark.parametrize("pulprog,header,nuc2,nuc3,want,kind", [
    ("hccconhgpwg3d3", "HCCCONH", "15N", "13C", "3D (H)CCCONH NUS", "CcoNH"),
    ("hccconhgp3d2", "HCCCONH", "15N", "1H", "3D H(CC)CONH NUS", "HcoNH"),
    ("hcchdigp3d", "HCCH-TOCSY", "13C", "1H", "3D HCCH-TOCSY NUS", "HCCHTOCSY"),
    ("hcchdigp3d2", "HCCH-TOCSY", "13C", "13C", "3D (H)CCH-TOCSY NUS", "CCHTOCSY"),
    ("hccconhgpwg3d3", None, "15N", "13C", "3D (H)CCCONH NUS", "CcoNH"),               # without a header in the experiment: the table of program names says the family
])
def test_the_name_follows_the_nuclei_that_evolve(tmp_path, pulprog, header, nuc2, nuc3, want, kind):
    d = make3d(str(tmp_path / "x"), pulprog, nuc2, nuc3, header_name=header)
    assert label(d) == want
    assert guess_kind(want, 3) == kind


def test_a_dimension_that_the_schedule_does_not_use_does_not_evolve(tmp_path):
    cols = np.column_stack([np.arange(30) % 20, np.zeros(30, int)])                 # the second indirect dimension is never sampled beyond its first point
    d = make3d(str(tmp_path / "y"), "hccconhgpwg3d3", "15N", "13C", cols=cols, header_name="HCCCONH")
    assert label(d) == "3D HCCCONH NUS"                                              # only 15N evolves: the name of the program is kept (nothing is claimed)


def test_the_rule_on_its_own():
    f = exptype.evolving_name
    assert f("HCCCONH", ["15N", "13C"]) == "(H)CCCONH" and f("HCCCONH", ["15N", "1H"]) == "H(CC)CONH" and f("HCCCONH", ["15N"]) == "HCCCONH"
    assert f("HCCH-TOCSY", ["13C", "1H"]) == "HCCH-TOCSY" and f("HCCH-TOCSY", ["13C", "13C"]) == "(H)CCH-TOCSY" and f("HCCH-TOCSY", ["13C"]) == "(H)CCH-TOCSY"
    assert f("HNCA", ["15N", "13C"]) == "HNCA" and f("", ["15N", "13C"]) == "" and f(None, []) == ""
    assert f("(H)CCH-TOCSY", ["13C", "1H"]) == "HCCH-TOCSY"                          # idempotent / re-derived
