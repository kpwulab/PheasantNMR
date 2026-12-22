"""RDCs of a structure for the Structural quality tab: the alignment tensor and the RDCs predicted from the shape (``predict``), and the comparison with measured RDCs (a fit of the best tensor and the quality of the prediction)."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Dict, List, Optional

import numpy as np

from .. import paths
from . import formats, models as MD, predict as P, tensor as T

_JOBS: Dict[str, dict] = {}
MEDIA = {"planes": "bicelle (parallel walls, normal perpendicular to B0)", "planes_flipped": "bicelle, flipped (normal parallel to B0)", "rods": "rods (a filamentous phage such as Pf1, parallel to B0), steric only", "tube": "stretched gel, neutral (cylindrical pores along B0), steric only; not validated"}
PAIRS = [("N", "H", 0, 0, "N-H"), ("CA", "HA", 0, 0, "CA-HA"), ("C", "N", -1, 0, "C'(i-1)-N"), ("C", "CA", 0, 0, "C'-CA")]


def _root(project: str) -> str:
    return os.path.join(paths.out_dir(project), "quality")


def standard_rows(M: MD.Models) -> List[dict]:
    """The bonds that RDCs are usually measured for: N-H, CA-HA, C'(i-1)-N(i) and C'-CA of every residue of the structure."""
    rows = []
    for r in sorted({int(x) for x in M.resnum}):
        for a1, a2, d1, d2, lab in PAIRS:
            r1, r2 = r + d1, r + d2
            if M.find(r1, a1) is not None and M.find(r2, a2) is not None:
                rows.append(dict(r1=r1, a1=a1, r2=r2, a2=a2, D=0.0, err=None, length=None, label=lab, res=r))
    return rows


def _axes(S: np.ndarray):
    w, V = T.principal(S)
    return w, V


def structure_text(project: str, body: dict) -> (str, str):
    """(text, label) of the structure of a request: an analysis of Structural quality (``id``), an ensemble of a run of auto NOE & Structure (``run`` and ``name``) or an uploaded PDB (``structure``)."""
    if re.fullmatch(r"q-\d{8}-\d{6}", body.get("id") or ""):
        f = os.path.join(_root(project), body["id"], "input.pdb")
        if os.path.isfile(f):
            return open(f).read(), body["id"]
    if body.get("run"):
        run_dir = os.path.realpath(os.path.join(paths.out_dir(project), "structure3d", body["run"]))
        f = os.path.realpath(os.path.join(run_dir, body.get("name") or ""))
        if not f.startswith(run_dir + os.sep) or not os.path.isfile(f) or not f.endswith(".pdb"):
            raise ValueError("no such ensemble in the run")
        return open(f, errors="replace").read(), "%s / %s" % (body["run"], os.path.basename(f))
    st = body.get("structure") or {}
    if st.get("text"):
        if "_atom_site." in st["text"]:
            raise ValueError("an mmCIF file: convert it to PDB first (the RDC part reads PDB files)")
        if len(st["text"]) > 80 * 2 ** 20:
            raise ValueError("the file is larger than 80 MB")
        return st["text"], st.get("name") or "uploaded file"
    raise ValueError("choose a structure: an ensemble of a run of this project, or a PDB file")


def run(project: str, body: dict) -> dict:
    text, label = structure_text(project, body)
    mode = body.get("mode") or ("fit" if body.get("rdc_text") else "predict")
    if mode == "fit" and not body.get("rdc_text"):
        raise ValueError("load the table of measured RDCs")
    M = MD.Models(text, (body.get("chain") or "").strip() or None)
    before = MD.hydrogen_state(M)
    added = dict(H=0, HA=0)
    if body.get("add_h", True):
        M, added = MD.add_hydrogens(M)                                       # the amide and alpha hydrogens that the structure lacks are built from the heavy atoms
    heavy = M.heavy()
    X, rad = M.X[:, heavy], M.radii()[heavy]
    medium = body.get("medium") or "planes"
    if medium not in MEDIA:
        raise ValueError("medium: " + " | ".join(MEDIA))
    nmod = int(body.get("n_models_rods") or 5)
    if medium == "rods":
        sel = np.linspace(0, len(X) - 1, min(len(X), nmod)).astype(int)
        S = P.predict_S(X[sel], rad, "rods", rod_radius=float(body.get("rod_radius") or 30.0), spacing=float(body.get("spacing") or 130.0), n_dir=int(body.get("n_dir") or 400))
    elif medium == "tube":
        sel = np.linspace(0, len(X) - 1, min(len(X), 30)).astype(int)
        S = P.predict_S(X[sel], rad, "tube", radius=float(body.get("pore_radius") or 35.0))
    else:
        S = P.predict_S(X, rad, "planes", gap=float(body.get("gap") or 60.0), normal_perp_b0=(medium == "planes"))
        if medium == "planes_flipped":
            S = S                                                           # normal parallel to B0: S = S_n (normal_perp_b0=False above)
    dmax_nh = T.pair_dmax("N", "H")
    da_target = body.get("da_nh")
    if da_target in (None, ""):
        da_target = 10.0                                                 # a typical strength (Hz) when none is given
    w, V = _axes(S)
    da0, r0 = T.da_r(S, dmax_nh)
    scale = 1.0
    if da_target not in (None, ""):
        scale = abs(float(da_target)) / abs(da0) if da0 else 1.0
    Ss = S * scale
    da, rh = T.da_r(Ss, dmax_nh)
    rows = standard_rows(M)
    A, dm, D, E, used = MD.vectors(M, rows)
    pred = P.rdcs(Ss, A, dm)
    table = [dict(res=u["res"], pair=u["label"], a1=u["a1"], r1=u["r1"], a2=u["a2"], r2=u["r2"], D=round(float(d), 3)) for u, d in zip(used, pred)]
    resn = {}
    for r_, n_ in zip(M.resnum, M.resname):
        resn[int(r_)] = n_
    out = dict(hydrogens=dict(before=before, added=added), mode=mode, label=label, n_models=int(len(M.X)), resnames=resn, medium=medium, medium_text=MEDIA[medium], tensor=dict(S=Ss.tolist(), eigenvalues=[float(x) for x in w * scale], axes=V.tolist(), Da_NH=da, R=rh, Dmax_NH=dmax_nh, scale=scale), predicted=table, residues=sorted({t["res"] for t in table}),
               note="Steric model only (no electrostatics); the strength of the alignment is not predicted: Da(NH) of the table is %.1f Hz (%s); for each measured data set the prediction is scaled to the strength of that set." % (abs(da), "the value you gave" if body.get("da_nh") not in (None, "") else "a typical value, change it above"))
    # measured RDCs: the quality of the prediction and of the best tensor
    if body.get("rdc_text"):
        sets = formats.read(body["rdc_text"])
        cmp = []
        shapes = {"bicelle": (P.predict_S(X, rad, "planes", gap=60.0), 1), "stretched gel": (P.predict_S(X[np.linspace(0, len(X) - 1, min(len(X), 20)).astype(int)], rad, "tube", radius=35.0), 1)}
        if medium not in ("planes", "tube"):
            shapes["selected: " + medium] = (S, 1)
        for s in sets:
            A2, dm2, D2, E2, used2 = MD.vectors(M, s["rows"])
            if len(D2) < 6:
                continue
            fit = T.fit(A2, D2, dm2)
            c = P.rdcs(S, A2, dm2)
            sc = P.best_scale(c, D2)
            cc = sc * c
            q = float(np.sqrt(np.mean((D2 - cc) ** 2)) / np.sqrt(np.mean(D2 ** 2)))
            dfit, rfit = T.da_r(fit["S"], dmax_nh)
            dpr, rpr = T.da_r(sc * S, dmax_nh)
            wf, Vf = T.principal(fit["S"])
            ang = float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(Vf[:, 2], V[:, 2])))))))
            bs = T.bootstrap(A2, D2, dm2, dmax_nh, n=200)
            wv, Vv = T.principal(fit["S"])
            In = np.linalg.eigh(np.cov((M.X[0][heavy] - M.X[0][heavy].mean(0)).T))[1][:, ::-1]                 # the axes of the molecule: the long axis first
            axes_to_molecule = [float(np.degrees(np.arccos(min(1.0, abs(float(Vv[:, 2] @ In[:, k])))))) for k in range(3)]
            detail = dict(Da=dfit, R=rfit, Da_sd=bs["Da_sd"], R_sd=bs["R_sd"], axis_sd=bs["axis_sd"], eigenvalues=[float(x) for x in wv], GDO=T.gdo(fit["S"]), euler=T.euler_zyz(Vv), Q_free=T.leave_one_out_q(A2, D2, dm2),
                          axes=Vv.tolist(), z_to_molecule_axes=axes_to_molecule, types=sorted({"%s-%s" % tuple(sorted((u["a1"].replace("HN", "H"), u["a2"].replace("HN", "H")))) for u in used2}))
            rank = []
            for lab, (Sm, _) in shapes.items():
                cm = P.rdcs(Sm, A2, dm2)
                scm = P.best_scale(cm, D2)
                rank.append(dict(model=lab, corr=float(np.corrcoef(cm, D2)[0, 1]), Q=float(np.sqrt(np.mean((D2 - scm * cm) ** 2)) / np.sqrt(np.mean(D2 ** 2))), inverted=bool(scm < 0)))
            detail["rank"] = rank
            cmp.append(dict(name=s["name"], n=len(D2), detail=detail, corr=float(np.corrcoef(c, D2)[0, 1]), Q=q, scale=float(sc), inverted=bool(sc < 0), Da_pred=dpr, R_pred=rpr, Q_fit=fit["Q"], R_fit_corr=fit["R"], Da_fit=dfit, R_fit=rfit, axis_angle=ang,
                            points=[dict(res=u["r1"], pair="%s-%s" % (u["a1"], u["a2"]), exp=float(d), pred=float(x), fit=float(y)) for u, d, x, y in zip(used2, D2, cc, fit["calc"])]))
        out["comparison"] = cmp
    return out


def fetch(code: str) -> dict:
    """A PDB entry from the RCSB (files.rcsb.org) as PDB text: ``{name, text, models, atoms, hydrogens}``. Entries that exist only as mmCIF (very large structures) are converted with gemmi when it is installed.
    The code is checked (4 letters or digits) and the host is fixed."""
    import urllib.error
    import urllib.request
    code = (code or "").strip().upper()
    if not re.fullmatch(r"[0-9][A-Z0-9]{3}", code):
        raise ValueError("a PDB code has 4 characters, such as 1D3Z")
    def get(ext):
        req = urllib.request.Request("https://files.rcsb.org/download/%s.%s" % (code, ext), headers={"User-Agent": "PheasantNMR"})
        with urllib.request.urlopen(req, timeout=40) as r:
            data = r.read(90 * 2 ** 20 + 1)
        if len(data) > 90 * 2 ** 20:
            raise ValueError("the entry is larger than 90 MB")
        return data.decode("utf-8", "replace")
    try:
        text = get("pdb")
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise ValueError("the RCSB answered %s for %s" % (e.code, code))
        try:
            cif = get("cif")
            import gemmi
            st = gemmi.read_structure_string(cif) if hasattr(gemmi, "read_structure_string") else None
            if st is None:
                raise ValueError("gemmi cannot read the mmCIF text")
            st.setup_entities()
            text = st.make_pdb_string()
        except urllib.error.HTTPError:
            raise ValueError("%s is not at the RCSB (no PDB or mmCIF file)" % code)
        except ImportError:
            raise ValueError("%s has only an mmCIF file and gemmi is not installed to convert it" % code)
    except urllib.error.URLError as e:
        raise ValueError("could not reach files.rcsb.org (%s): is there an internet connection?" % getattr(e, "reason", e))
    M = MD.Models(text)
    return dict(name="%s.pdb" % code, text=text, models=int(len(M.X)), atoms=int(M.X.shape[1]), hydrogens=MD.hydrogen_state(M))
