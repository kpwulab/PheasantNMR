"""The model bundle (one ``.npz`` file, about 51 MB): network weights, normalisation statistics, calibrations and residue-type tables.

It is NOT part of the package or of git.  ``find_bundle`` looks, in this order, at: an explicit path, ``$PHEASANT_CS_BUNDLE``, ``$PHEASANT_MODELS``,
``~/.pheasant/models``, ``<repo>/data/models`` (the newest ``cs_bundle*.npz`` of a folder).  ``selftest`` re-computes a stored reference ensemble output.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

import numpy as np

from . import net
from ... import userdirs


class BundleNotFound(Exception):
    pass


def search_dirs():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", "..", ".."))
    out = []
    if userdirs.env("PHEASANT_MODELS"):
        out.append(os.path.expanduser(userdirs.env("PHEASANT_MODELS")))
    out += userdirs.model_dirs() + [os.path.join(sys.prefix, "share", "pheasant", "models"), os.path.join(repo, "data", "models")]      # sys.prefix: the install script copies the models into the environment
    return out


def find_bundle(path=None):
    """path of the bundle to use; raises BundleNotFound with the list of the places that were searched"""
    cands = []
    if path:
        cands.append(os.path.expanduser(path))
    if userdirs.env("PHEASANT_CS_BUNDLE"):
        cands.append(os.path.expanduser(userdirs.env("PHEASANT_CS_BUNDLE")))
    for d in search_dirs():
        cands += sorted(glob.glob(os.path.join(d, "cs_bundle*.npz")), reverse=True)
    for c in cands:
        if os.path.isfile(c):
            return c
    raise BundleNotFound("no chemical-shift model bundle (cs_bundle*.npz) found; searched: " + ", ".join(cands or search_dirs()))


def sha256(path, blocks=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(blocks), b""):
            h.update(b)
    return h.hexdigest()


class Bundle:
    """A loaded bundle.  Attributes: meta, ks, med, scale, models, calibration (without / with pLDDT), assign tables, path."""

    def __init__(self, path):
        self.path = path
        z = np.load(path, allow_pickle=False)
        self.z = z
        self.meta = json.loads(str(z["meta"]))
        self.ks = list(self.meta["ks"])
        self.med = z["stats_med"].astype(np.float64)
        self.scale = z["stats_scale"].astype(np.float64)
        self.models = [{k.split("/", 1)[1]: z[k].astype(np.float64) for k in z.files if k.startswith("m%d/" % j)} for j in range(self.meta["n_models"])]
        self.radius = float(self.meta["radius"])
        self.eps = float(self.meta["eps"])
        self.has_assign = "assign_mu" in z.files
        self.has_plddt = "calibP_w" in z.files
        self._sha = None

    @property
    def sha256(self):
        if self._sha is None:
            self._sha = sha256(self.path)
        return self._sha

    def calib(self, plddt):
        """(mu, sd, w, thresholds) of the structure check without or with pLDDT"""
        z = self.z
        if plddt:
            if not self.has_plddt:
                raise ValueError("this bundle has no pLDDT calibration")
            return z["calibP_mu"], z["calibP_sd"], z["calibP_w"], z["calibP_th"]
        return z["calib_mu"], z["calib_sd"], z["calib_w"], z["calib_th"]

    def assign_tables(self):
        z = self.z
        return z["assign_mu"].astype(np.float64), z["assign_sd"].astype(np.float64), z["assign_thr"]

    def info(self):
        return dict(file=os.path.basename(self.path), sha256=self.sha256, created=self.meta.get("created"), n_models=self.meta["n_models"],
                    has_assignment_tables=self.has_assign, has_plddt_calibration=self.has_plddt, calibration_report=self.meta.get("calib_report"),
                    assignment_report=self.meta.get("assign_report"))


_cache = {}


def load_bundle(path=None):
    p = find_bundle(path)
    key = os.path.realpath(p)
    if key not in _cache:
        _cache[key] = Bundle(p)
    return _cache[key]


def selftest(bundle):
    """largest difference between the ensemble output stored in the bundle and the output of this code (should be about 1e-7)"""
    z = bundle.z
    aa = z["selftest_aa"].astype(np.int64)
    X = z["selftest_shifts"].astype(np.float64)
    Ps, Pr = net.ensemble(bundle, aa, X)
    return float(np.abs(Ps - z["selftest_ss"]).max()), float(np.abs(Pr - z["selftest_probs"]).max())
