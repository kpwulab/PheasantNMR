"""Model-free analysis of 15N relaxation: rotational diffusion tensor and per-residue S2, te, Rex.

Input: per-residue 15N R1, R2 and {1H}-15N NOE with errors (autoRelax runs or a table) at one or more fields, and optionally a structure (PDB or mmCIF) for the NH directions.
Numpy / scipy only; the methods are taken from the papers cited here.

  R1 = d2/4 [J(wH-wN) + 3J(wN) + 6J(wH+wN)] + c2 J(wN)
  R2 = d2/8 [4J(0) + J(wH-wN) + 3J(wN) + 6J(wH) + 6J(wH+wN)] + c2/6 [4J(0) + 3J(wN)] + Rex
  NOE = 1 + d2/(4 R1) (gH/gN) [6J(wH+wN) - J(wH-wN)]
  d = (mu0/4pi) hbar gH gN / r^3, c2 = (wN CSA)^2 / 3 (Abragam; Kay, Torchia & Bax 1989); Rex scales with B0^2. Larmor frequencies carry their signs (gN < 0), so the
  zero-quantum term J(wH-wN) lies at |wH|+|wN| and the double-quantum term J(wH+wN) at |wH|-|wN|.
Diffusion (Woessner 1962): isotropic, axially symmetric or fully anisotropic; J = 2/5 sum_k A_k [S2 t_k/(1+w^2 t_k^2) + (1-S2) t'_k/(1+w^2 t'_k^2)], t'_k = t_k te / (t_k + te)
(Lipari & Szabo 1982); extended model (Clore et al. 1990): S2 = S2f S2s with slow time ts < tm.
Tensor: from the R2/R1 ratios of rigid residues (NOE > 0.65, Rex candidates removed by the T1/T2 criterion of Tjandra et al. 1995), isotropic / axial / anisotropic compared by F-tests
(Dosset et al. 2000). Residues: models 1-5 fitted by weighted least squares and chosen by AIC = chi2 + 2k (d'Auvergne & Gooley 2003, 2008), k <= number of data (k = n: an exact fit,
flagged); model 5 needs ts < tm (rejected when ts reaches 0.99 tm); errors by Monte Carlo.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import least_squares

# ---------------------------------------------------------------- constants (SI)
MU0 = 4e-7 * math.pi
HBAR = 1.054571817e-34
GAMMA_H = 2.6752218744e8          # rad s-1 T-1
GAMMA_N = -2.7126e7               # 15N (negative)
R_NH = 1.02e-10                   # m (configurable)
CSA_N = -172e-6                   # 15N CSA (configurable)
NOE_RIGID = 0.65                  # rigid residues for the tensor: NOE above this at every field
REX_SD = 1.5                      # Tjandra et al. 1995: Rex candidates out of the tensor fit (T1/T2 criterion, in SDs)
MC_N = 200
MC_SEED = 20261210
TE_MAX = 1e-9                     # s, bound of te (models 2, 4)
REX_MAX = 100.0                   # s-1 at the reference field
TS_MAX = 20e-9                    # s, absolute bound of ts (model 5); the fit also keeps ts < tm
TS_AT_BOUND = 0.99                # model 5 is rejected when its ts reaches this fraction of the bound (tm): the data want a slower motion
MODELS = {1: ("S2",), 2: ("S2", "te"), 3: ("S2", "Rex"), 4: ("S2", "te", "Rex"), 5: ("S2f", "S2s", "ts")}


class Physics:
    """dipolar and CSA constants of one field (1H frequency in MHz)"""

    def __init__(self, field_mhz: float, r_nh: float = R_NH, csa: float = CSA_N):
        self.field = float(field_mhz)
        self.B0 = 2 * math.pi * self.field * 1e6 / GAMMA_H
        self.wH = abs(GAMMA_H * self.B0)
        self.wN = abs(GAMMA_N * self.B0)
        d = (MU0 / (4 * math.pi)) * HBAR * GAMMA_H * GAMMA_N / r_nh ** 3
        self.d2 = d * d
        self.c2 = (self.wN * csa) ** 2 / 3.0
        # J at 0, wH-wN, wN, wH, wH+wN with signed Larmor frequencies (gN < 0): wH-wN = |wH|+|wN| (zero quantum), wH+wN = |wH|-|wN| (double quantum)
        self.w = np.array([0.0, abs((GAMMA_H - GAMMA_N) * self.B0), self.wN, self.wH, abs((GAMMA_H + GAMMA_N) * self.B0)])

    def rates(self, J, rex_ref=0.0, ref_field=None):
        """J (..., 5) at the five frequencies -> R1, R2, NOE (s-1)"""
        J0, Jd, JN, JH, Js = (J[..., i] for i in range(5))
        R1 = self.d2 / 4 * (Jd + 3 * JN + 6 * Js) + self.c2 * JN
        rex = rex_ref * ((self.field / ref_field) ** 2 if ref_field else 1.0)
        R2 = self.d2 / 8 * (4 * J0 + Jd + 3 * JN + 6 * JH + 6 * Js) + self.c2 / 6 * (4 * J0 + 3 * JN) + rex
        NOE = 1 + self.d2 / (4 * R1) * (GAMMA_H / GAMMA_N) * (6 * Js - Jd)
        return R1, R2, NOE


# ---------------------------------------------------------------- diffusion tensors (Woessner)
def euler_zyz(a, b, g):
    """rotation matrix Rz(a) Ry(b) Rz(g); its columns are the diffusion axes x, y, z in the molecular frame"""
    ca, sa, cb, sb, cg, sg = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(g), math.sin(g)
    Rz1 = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz2 = np.array([[cg, -sg, 0], [sg, cg, 0], [0, 0, 1]])
    return Rz1 @ Ry @ Rz2


def euler_from_matrix(R):
    """ZYZ angles (a, b, g) of a rotation matrix (inverse of euler_zyz)"""
    b = math.acos(max(-1.0, min(1.0, R[2, 2])))
    if abs(math.sin(b)) > 1e-9:
        a = math.atan2(R[1, 2], R[0, 2])
        g = math.atan2(R[2, 1], -R[2, 0])
    else:
        a, g = math.atan2(R[1, 0], R[0, 0]), 0.0
    return a, b, g


def axis_from_angles(theta, phi):
    return np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])


def woessner_iso(tm, n):
    return np.ones((n, 1)), np.full((n, 1), float(tm))


def woessner_axial(Dpar, Dper, theta, phi, vecs):
    """A (n, 3), tau (n, 3) for unit NH vectors (n, 3); the unique axis at polar angles theta, phi"""
    c = vecs @ axis_from_angles(theta, phi)
    c2 = c * c
    s2 = 1 - c2
    A = np.stack([(3 * c2 - 1) ** 2 / 4, 3 * s2 * c2, 3 * s2 * s2 / 4], axis=1)
    tau = np.array([1 / (6 * Dper), 1 / (5 * Dper + Dpar), 1 / (2 * Dper + 4 * Dpar)])
    return A, np.tile(tau, (len(vecs), 1))


def woessner_aniso(Dx, Dy, Dz, R, vecs):
    """the five Woessner terms of a fully anisotropic tensor (axes = columns of R); A (n, 5), tau (n, 5)"""
    u = vecs @ R                                      # direction cosines in the diffusion frame
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    D = (Dx + Dy + Dz) / 3.0
    L2 = (Dx * Dy + Dx * Dz + Dy * Dz) / 3.0
    q = math.sqrt(max(D * D - L2, 0.0))
    dd = 0.25 * (3 * (x ** 4 + y ** 4 + z ** 4) - 1)
    if q > 1e-12 * D:
        dx, dy, dz = (Dx - D) / q, (Dy - D) / q, (Dz - D) / q
        e = (dx * (3 * x ** 4 + 6 * y * y * z * z - 1) + dy * (3 * y ** 4 + 6 * x * x * z * z - 1) + dz * (3 * z ** 4 + 6 * x * x * y * y - 1)) / 12.0
    else:                                             # isotropic limit: tau4 = tau5, only their sum matters
        e = np.zeros_like(x)
    A = np.stack([3 * y * y * z * z, 3 * x * x * z * z, 3 * x * x * y * y, dd - e, dd + e], axis=1)
    tau = np.array([1 / (4 * Dx + Dy + Dz), 1 / (Dx + 4 * Dy + Dz), 1 / (Dx + Dy + 4 * Dz), 1 / (6 * D + 6 * q), 1 / (6 * D - 6 * q)])
    return A, np.tile(tau, (len(vecs), 1))


def spectral_density(w, A, tau, S2=1.0, te=0.0, S2f=None, ts=None):
    """J at frequencies w (m) for one residue: A, tau (K); model-free (te) or extended (S2f, ts; S2 = S2f S2s); returns (m) in s rad-1"""
    w = np.asarray(w, float)[:, None]
    A = np.asarray(A, float)[None, :]
    t = np.asarray(tau, float)[None, :]
    if S2f is not None:
        tp = t * ts / (t + ts) if ts > 0 else np.zeros_like(t)
        val = S2 * t / (1 + (w * t) ** 2) + (S2f - S2) * tp / (1 + (w * tp) ** 2)
    else:
        tp = t * te / (t + te) if te > 0 else np.zeros_like(t)
        val = S2 * t / (1 + (w * t) ** 2) + (1 - S2) * tp / (1 + (w * tp) ** 2)
    return 0.4 * np.sum(A * val, axis=1)


# ---------------------------------------------------------------- structure: NH unit vectors
def _parse_pdb(text):
    atoms = []
    for ln in text.splitlines():
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith(("ATOM", "HETATM")):
            alt = ln[16:17]
            if alt not in (" ", "A", ""):
                continue
            try:
                atoms.append(dict(name=ln[12:16].strip(), resn=ln[17:20].strip(), chain=ln[21:22].strip(), num=int(ln[22:26]), icode=ln[26:27].strip(),
                                  xyz=(float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))))
            except ValueError:
                continue
    return atoms


def _cif_tokens(line):
    return [a or b or c for a, b, c in re.findall(r"'([^']*)'|\"([^\"]*)\"|(\S+)", line)]


def _parse_cif(text):
    """the _atom_site loop of an mmCIF file (model 1; author numbering and chains when given)"""
    lines = text.splitlines()
    atoms = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_" and i + 1 < len(lines) and lines[i + 1].strip().startswith("_atom_site."):
            cols = []
            i += 1
            while i < len(lines) and lines[i].strip().startswith("_atom_site."):
                cols.append(lines[i].strip().split()[0][len("_atom_site."):])
                i += 1
            ix = {c: k for k, c in enumerate(cols)}
            g = lambda row, *names: next((row[ix[n]] for n in names if n in ix and row[ix[n]] not in ("?", ".")), None)
            model0 = None
            buf = []
            while i < len(lines) and not lines[i].startswith(("loop_", "_", "#")):
                buf += _cif_tokens(lines[i])
                while len(buf) >= len(cols):
                    row, buf = buf[:len(cols)], buf[len(cols):]
                    mdl = g(row, "pdbx_PDB_model_num")
                    model0 = model0 or mdl
                    if mdl is not None and mdl != model0:
                        continue
                    alt = g(row, "label_alt_id")
                    if alt not in (None, "A"):
                        continue
                    try:
                        atoms.append(dict(name=g(row, "auth_atom_id", "label_atom_id").strip('"'), resn=g(row, "auth_comp_id", "label_comp_id"),
                                          chain=g(row, "auth_asym_id", "label_asym_id") or "", num=int(g(row, "auth_seq_id", "label_seq_id")),
                                          icode=g(row, "pdbx_PDB_ins_code") or "",
                                          xyz=(float(g(row, "Cartn_x")), float(g(row, "Cartn_y")), float(g(row, "Cartn_z")))))
                    except (TypeError, ValueError):
                        pass
                i += 1
            return atoms
        i += 1
    return atoms


def read_structure(path):
    import gzip
    with (gzip.open(path, "rt", errors="replace") if path.endswith(".gz") else open(path, errors="replace")) as fh:
        text = fh.read()
    return _parse_cif(text) if "_atom_site." in text else _parse_pdb(text)


def nh_vectors(path, chain=None):
    """{residue number: unit N->H vector} of one chain (the first protein chain when not given); H built when missing: 1.02 A from N along the
    bisector of the external C(i-1)-N-CA angle. Returns (vectors, info)"""
    atoms = read_structure(path)
    if not atoms:
        raise ValueError("no atoms read from %s" % path)
    chains = []
    for a in atoms:
        if a["name"] == "CA" and a["chain"] not in chains:
            chains.append(a["chain"])
    ch = chain if chain is not None else (chains[0] if chains else "")
    res = {}
    for a in atoms:
        if a["chain"] == ch and not a["icode"]:
            res.setdefault(a["num"], {})[a["name"]] = np.array(a["xyz"])
            res[a["num"]]["_resn"] = a["resn"]
    out, built, skipped = {}, [], []
    for n in sorted(res):
        r = res[n]
        if r.get("_resn") == "PRO" or "N" not in r:
            continue
        hname = next((h for h in ("H", "HN", "H1") if h in r), None)
        if hname and hname != "H1":
            v = r[hname] - r["N"]
        else:
            p = res.get(n - 1, {})
            if "C" not in p or "CA" not in r:
                skipped.append(n)
                continue
            b = (r["N"] - p["C"]) / np.linalg.norm(r["N"] - p["C"]) + (r["N"] - r["CA"]) / np.linalg.norm(r["N"] - r["CA"])
            v = b
            built.append(n)
        nv = np.linalg.norm(v)
        if nv > 0:
            out[n] = v / nv
    return out, dict(chain=ch, chains=chains, built_H=built, no_vector=skipped, path=path,
                     residues=[(n, res[n].get("_resn")) for n in sorted(res) if "CA" in res[n]])


# ---------------------------------------------------------------- data
class Dataset:
    """one field: residue -> (R1, dR1, R2, dR2, NOE, dNOE); field = 1H frequency in MHz"""

    def __init__(self, field, rows: Dict[int, tuple], label="", temp_K=None, names=None):
        self.field = float(field)
        self.rows = {int(k): tuple(None if v is None else float(v) for v in vals) for k, vals in rows.items()}
        self.label = label
        self.temp_K = temp_K
        self.names = {int(k): v for k, v in (names or {}).items() if v}       # residue -> one-letter code, when the data give it (for the numbering check)
        self.notes = []


def _resn_of(r):
    if r.get("resn") is not None:
        return int(r["resn"])
    m = re.match(r"^\s*[A-Za-z]?(-?\d+)", r.get("label") or "")
    return int(m.group(1)) if m else None


def dataset_from_autorelax(path, field=None):
    """an autoRelax result.json (its R in s-1); the field from the run (jobs.*.sfo1) or the acqus of its R1 job (BF1), unless given"""
    res = json.load(open(path))
    J = res.get("jobs") or {}
    f = field
    if f is None:
        for k in ("r1", "r2", "noe"):
            if (J.get(k) or {}).get("sfo1"):
                f = float(J[k]["sfo1"])
                break
    if f is None and res.get("project"):
        for k in ("r1", "r2", "noe"):
            j = (J.get(k) or {}).get("job")
            acq = os.path.join(res["project"], str(j), "acqus") if j else None
            if acq and os.path.isfile(acq):
                m = re.search(r"##\$BF1=\s*([\d.]+)", open(acq, errors="replace").read())
                if m:
                    f = float(m.group(1))
                    break
    if f is None:
        raise ValueError("%s: the field is not known (give it)" % path)
    rows, names, twice = {}, {}, set()
    for r in res.get("rows", []):
        n = _resn_of(r)
        if n is None:
            continue
        if n in rows:
            twice.add(n)
        rows[n] = (r.get("r1"), r.get("r1_err"), r.get("r2"), r.get("r2_err"), r.get("noe"), r.get("noe_err"))
        m = re.match(r"^\s*([A-Za-z])\s*-?\d+", r.get("label") or "")
        if m:
            names[n] = m.group(1).upper()
    for n in twice:                                       # two peaks of one residue (twins): neither is used (before, the last one was kept silently)
        rows.pop(n, None)
    temps = [(J.get(k) or {}).get("temp_K") for k in ("r1", "r2", "noe") if (J.get(k) or {}).get("temp_K")]
    ds = Dataset(f, rows, label=os.path.basename(os.path.dirname(os.path.abspath(path))) or path, temp_K=float(np.mean(temps)) if temps else None, names=names)
    ds.notes = ["%s: residue%s %s %s two peaks, not used (check them in autoRelax)" % (ds.label, "s" if len(twice) > 1 else "", ", ".join(map(str, sorted(twice))),
                                                                                    "have" if len(twice) > 1 else "has")] if twice else []
    return ds


def dataset_from_csv(path, field):
    """residue,R1,dR1,R2,dR2,NOE,dNOE (header line; R in s-1)"""
    rows = {}
    for ln in open(path):
        p = [x.strip() for x in ln.replace("\t", ",").split(",")]
        if not p or not p[0] or not re.match(r"^-?\d+$", re.sub(r"^[A-Za-z]+", "", p[0])):
            continue
        num = lambda s: float(s) if s not in ("", "nan", "NA", "-") else None
        rows[int(re.sub(r"^[A-Za-z]+", "", p[0]))] = tuple(num(x) for x in (p[1:7] + [""] * 6)[:6])
    return Dataset(field, rows, label=os.path.basename(path))


def _obs(datasets, n):
    """observed values, errors and (dataset index, kind) for residue n over all fields (kinds 0 R1, 1 R2, 2 NOE)"""
    y, s, idx = [], [], []
    for d, ds in enumerate(datasets):
        r = ds.rows.get(n)
        if not r:
            continue
        for k in range(3):
            v, e = r[2 * k], r[2 * k + 1]
            if v is not None and e is not None and e > 0 and np.isfinite(v):
                y.append(v)
                s.append(e)
                idx.append((d, k))
    return np.array(y), np.array(s), idx


# ---------------------------------------------------------------- the tensor from R2/R1
def rigid_residues(datasets, residues, noe_min=NOE_RIGID, rex_sd=REX_SD):
    """rigid residues for the tensor fit: NOE > noe_min at every field with a NOE, and not a Rex candidate at any field by the criterion of
    Tjandra et al. (1995): (<T2> - T2)/<T2> - (<T1> - T1)/<T1> > rex_sd x its SD. Returns (residues kept, {residue: reason})"""
    out = {}
    keep = []
    for n in residues:
        bad = None
        for ds in datasets:
            r = ds.rows.get(n)
            if not r or r[0] is None or r[2] is None:
                bad = bad or "no R1 / R2 at %.0f MHz" % ds.field
                continue
            if r[4] is not None and r[4] <= noe_min:
                bad = bad or "NOE %.2f <= %.2f at %.0f MHz" % (r[4], noe_min, ds.field)
        if bad:
            out[n] = bad
        else:
            keep.append(n)
    for ds in datasets:
        ns = [n for n in keep if ds.rows.get(n)]
        if len(ns) < 5:
            continue
        T1 = np.array([1 / ds.rows[n][0] for n in ns])
        T2 = np.array([1 / ds.rows[n][2] for n in ns])
        crit = (T2.mean() - T2) / T2.mean() - (T1.mean() - T1) / T1.mean()
        sd = crit.std(ddof=1)
        for n, c in zip(ns, crit):
            if c > rex_sd * sd and n not in out:
                out[n] = "Rex candidate at %.0f MHz (T1/T2 criterion %.2f > %.1f SD)" % (ds.field, c, rex_sd)
    return [n for n in keep if n not in out], out


def _ratio_data(datasets, residues):
    """R2/R1 with its error for each (residue, field)"""
    rows = []
    for n in residues:
        for d, ds in enumerate(datasets):
            r = ds.rows.get(n)
            if r and r[0] and r[2] and r[1] and r[3]:
                q = r[2] / r[0]
                rows.append((n, d, q, q * math.hypot(r[1] / r[0], r[3] / r[2])))
    return rows


class Tensor:
    """a diffusion tensor: kind iso | axial | aniso and its parameters (s-1 / rad)"""

    def __init__(self, kind, **p):
        self.kind = kind
        self.p = p

    @property
    def tm(self):
        return self.p["tm"] if self.kind == "iso" else 1 / (6 * self.Diso)

    @property
    def Diso(self):
        if self.kind == "iso":
            return 1 / (6 * self.p["tm"])
        if self.kind == "axial":
            return (self.p["Dpar"] + 2 * self.p["Dper"]) / 3
        return (self.p["Dx"] + self.p["Dy"] + self.p["Dz"]) / 3

    def terms(self, vecs):
        n = len(vecs)
        if self.kind == "iso":
            return woessner_iso(self.p["tm"], n)
        if self.kind == "axial":
            return woessner_axial(self.p["Dpar"], self.p["Dper"], self.p["theta"], self.p["phi"], vecs)
        return woessner_aniso(self.p["Dx"], self.p["Dy"], self.p["Dz"], euler_zyz(self.p["alpha"], self.p["beta"], self.p["gamma"]), vecs)

    def summary(self):
        s = dict(kind=self.kind, tm_ns=self.tm * 1e9, Diso_per_s=self.Diso)
        if self.kind == "axial":
            ax = axis_from_angles(self.p["theta"], self.p["phi"])
            s.update(Dpar=self.p["Dpar"], Dper=self.p["Dper"], Dratio=self.p["Dpar"] / self.p["Dper"], theta_deg=math.degrees(self.p["theta"]),
                     phi_deg=math.degrees(self.p["phi"]), axis=[float(v) for v in ax])
        elif self.kind == "aniso":
            Dx, Dy, Dz = self.p["Dx"], self.p["Dy"], self.p["Dz"]
            s.update(Dx=Dx, Dy=Dy, Dz=Dz, anisotropy=2 * Dz / (Dx + Dy), rhombicity=1.5 * (Dy - Dx) / (Dz - 0.5 * (Dx + Dy)) if Dz != 0.5 * (Dx + Dy) else None,
                     alpha_deg=math.degrees(self.p["alpha"]), beta_deg=math.degrees(self.p["beta"]), gamma_deg=math.degrees(self.p["gamma"]))
        return s


def _ratio_calc(tensor, phys, vecs):
    A, tau = tensor.terms(vecs)
    out = np.empty(len(vecs))
    for i in range(len(vecs)):
        J = spectral_density(phys.w, A[i], tau[i])
        R1, R2, _ = phys.rates(J)
        out[i] = R2 / R1
    return out


def _tensor_from_x(kind, x):
    if kind == "iso":
        return Tensor("iso", tm=math.exp(x[0]))
    if kind == "axial":
        Diso, Dr = math.exp(x[0]), math.exp(x[1])
        Dper = 3 * Diso / (Dr + 2)
        return Tensor("axial", Dpar=Dr * Dper, Dper=Dper, theta=x[2], phi=x[3])
    return Tensor("aniso", Dx=math.exp(x[0]), Dy=math.exp(x[1]), Dz=math.exp(x[2]), alpha=x[3], beta=x[4], gamma=x[5])


def _canonical(t: Tensor) -> Tensor:
    """an axial axis in the upper hemisphere; anisotropic axes ordered Dx <= Dy <= Dz (right-handed), angles from that frame"""
    if t.kind == "axial":
        ax = axis_from_angles(t.p["theta"], t.p["phi"])
        if ax[2] < 0:
            ax = -ax
        th = math.acos(max(-1, min(1, ax[2])))
        ph = math.atan2(ax[1], ax[0]) % (2 * math.pi)
        return Tensor("axial", Dpar=t.p["Dpar"], Dper=t.p["Dper"], theta=th, phi=ph)
    if t.kind == "aniso":
        R = euler_zyz(t.p["alpha"], t.p["beta"], t.p["gamma"])
        D = np.array([t.p["Dx"], t.p["Dy"], t.p["Dz"]])
        o = np.argsort(D)
        R = R[:, o]
        if np.linalg.det(R) < 0:
            R[:, 0] = -R[:, 0]
        a, b, g = euler_from_matrix(R)
        return Tensor("aniso", Dx=D[o[0]], Dy=D[o[1]], Dz=D[o[2]], alpha=a, beta=b, gamma=g)
    return t


def fit_tensor_kind(kind, datasets, physs, vecs_by_res, ratio_rows, starts=None):
    """least squares of R2/R1 for one tensor kind; returns (Tensor, chi2, n)"""
    res_list = [r[0] for r in ratio_rows]
    V = np.array([vecs_by_res[n] for n in res_list]) if kind != "iso" else np.zeros((len(res_list), 3))
    dsi = np.array([r[1] for r in ratio_rows])
    q = np.array([r[2] for r in ratio_rows])
    sq = np.array([r[3] for r in ratio_rows])

    def resid(x):
        t = _tensor_from_x(kind, x)
        calc = np.empty_like(q)
        for d in set(dsi.tolist()):
            m = dsi == d
            calc[m] = _ratio_calc(t, physs[d], V[m])
        return (calc - q) / sq
    # isotropic start: tm from the mean ratio (a scan over tm)
    tms = np.exp(np.linspace(math.log(1e-9), math.log(60e-9), 80))
    chis = [np.sum(resid([math.log(tm)]) ** 2) if kind == "iso" else 0 for tm in (tms if kind == "iso" else [])]
    best = None
    if kind == "iso":
        x0s = [[math.log(tms[int(np.argmin(chis))])]]
    else:
        tm0 = starts["tm"]
        lD = math.log(1 / (6 * tm0))
        if kind == "axial":
            x0s = [[lD, math.log(dr), th, ph] for dr in (0.75, 1.3) for th, ph in _hemisphere(10)]
        else:
            x0s = []
            Diso = 1 / (6 * tm0)
            for dy, dz in ((1.0, 1.3), (1.15, 1.3), (1.0, 0.75), (1.1, 1.6)):
                Dx = 3 * Diso / (1 + dy + dz)                         # Dx : Dy : Dz = 1 : dy : dz, the same Diso
                for al, be in _hemisphere(6):
                    for ga in (0.3, 1.9):
                        x0s.append([math.log(Dx), math.log(dy * Dx), math.log(dz * Dx), al, be, ga])
    for x0 in x0s:
        try:
            r = least_squares(resid, x0, method="lm" if len(q) > len(x0) else "trf", x_scale="jac", max_nfev=2000)
        except Exception:
            continue
        c = float(np.sum(r.fun ** 2))
        if best is None or c < best[1]:
            best = (r.x, c)
    if best is None:
        raise RuntimeError("tensor fit failed (%s)" % kind)
    return _canonical(_tensor_from_x(kind, best[0])), best[1], len(q), best[0]


def _hemisphere(n):
    """n roughly even directions on the upper hemisphere (theta, phi)"""
    out = []
    for i in range(n):
        z = 1 - (i + 0.5) / n
        out.append((math.acos(z), (i * 2.399963) % (2 * math.pi)))
    return out


def fit_tensor(datasets, vecs_by_res=None, kinds=("iso", "axial", "aniso"), rigid=None, r_nh=R_NH, csa=CSA_N, mc=MC_N, seed=MC_SEED, alpha=0.05, force=None):
    """the diffusion tensor from the R2/R1 ratios of the rigid residues. Without a structure: isotropic only. F-tests (iso -> axial -> aniso) choose
    the tensor (a more complex tensor only when p < alpha). Monte Carlo errors for the chosen one."""
    from scipy.stats import f as fdist
    physs = [Physics(ds.field, r_nh, csa) for ds in datasets]
    all_res = sorted(set().union(*[set(ds.rows) for ds in datasets]))
    if vecs_by_res is not None:
        all_res = [n for n in all_res if n in vecs_by_res]
    if rigid is None:
        rigid, excluded = rigid_residues(datasets, all_res)
    else:
        excluded = {}
    rows = _ratio_data(datasets, rigid)
    if len(rows) < 3:
        raise ValueError("too few rigid residues for the tensor (%d ratios)" % len(rows))
    if vecs_by_res is None:
        kinds = ("iso",)
    fits = {}
    t_iso, c, n, x = fit_tensor_kind("iso", datasets, physs, vecs_by_res or {}, rows)
    fits["iso"] = dict(tensor=t_iso, chi2=c, n=n, k=1, x=x)
    if "axial" in kinds and n > 4:
        t, c, n, x = fit_tensor_kind("axial", datasets, physs, vecs_by_res, rows, starts=dict(tm=t_iso.tm))
        fits["axial"] = dict(tensor=t, chi2=c, n=n, k=4, x=x)
    if "aniso" in kinds and n > 6:
        t, c, n, x = fit_tensor_kind("aniso", datasets, physs, vecs_by_res, rows, starts=dict(tm=t_iso.tm))
        fits["aniso"] = dict(tensor=t, chi2=c, n=n, k=6, x=x)
    ftests = {}
    chosen = "iso"
    for a, b in (("iso", "axial"), ("axial", "aniso")):
        if a in fits and b in fits:
            fa, fb = fits[a], fits[b]
            num = (fa["chi2"] - fb["chi2"]) / (fb["k"] - fa["k"])
            den = fb["chi2"] / (fb["n"] - fb["k"])
            F = num / den if den > 0 else float("inf")
            p = float(fdist.sf(F, fb["k"] - fa["k"], fb["n"] - fb["k"])) if np.isfinite(F) else 0.0
            ftests["%s_vs_%s" % (a, b)] = dict(F=float(F), p=p)
            if a == chosen and p < alpha:
                chosen = b
    if force in fits:                                                 # a tensor kind asked for by the user: that one, the F-tests still reported
        chosen = force
    best = fits[chosen]
    # Monte Carlo: ratios drawn around the back-calculated values, refitted from the best fit
    err = {}
    if mc:
        rng = np.random.default_rng(seed)
        V = np.array([vecs_by_res[r[0]] for r in rows]) if chosen != "iso" else np.zeros((len(rows), 3))
        dsi = np.array([r[1] for r in rows])
        sq = np.array([r[3] for r in rows])
        calc = np.empty(len(rows))
        for d in set(dsi.tolist()):
            m = dsi == d
            calc[m] = _ratio_calc(best["tensor"], physs[d], V[m])
        x_best = _x_of(best["tensor"])
        samples = []
        for _ in range(mc):
            q = calc + rng.normal(0, 1, len(rows)) * sq
            rr = [(rows[i][0], rows[i][1], q[i], sq[i]) for i in range(len(rows))]

            def resid(x, rr=rr):
                t = _tensor_from_x(chosen, x)
                c_ = np.empty(len(rr))
                for d in set(dsi.tolist()):
                    m = dsi == d
                    c_[m] = _ratio_calc(t, physs[d], V[m])
                return (c_ - np.array([r[2] for r in rr])) / sq
            try:
                r = least_squares(resid, x_best, method="lm" if len(rr) > len(x_best) else "trf", x_scale="jac", max_nfev=500)
                samples.append(_canonical(_tensor_from_x(chosen, r.x)).summary())
            except Exception:
                pass
        err = _spread(samples)
    out = dict(chosen=chosen, tensor=best["tensor"], summary=best["tensor"].summary(), errors=err, fits={k: dict(chi2=v["chi2"], n=v["n"], k=v["k"],
               summary=v["tensor"].summary()) for k, v in fits.items()}, ftests=ftests, rigid=list(rigid), excluded=excluded, n_ratios=len(rows))
    return out


def _x_of(t: Tensor):
    if t.kind == "iso":
        return np.array([math.log(t.p["tm"])])
    if t.kind == "axial":
        return np.array([math.log(t.Diso), math.log(t.p["Dpar"] / t.p["Dper"]), t.p["theta"], t.p["phi"]])
    return np.array([math.log(t.p["Dx"]), math.log(t.p["Dy"]), math.log(t.p["Dz"]), t.p["alpha"], t.p["beta"], t.p["gamma"]])


def _spread(samples):
    """the spread of Monte Carlo results: half the 16-84 % range of each number (1 sd for a normal distribution)"""
    if len(samples) < 10:
        return dict(note="Monte Carlo: only %d fits" % len(samples))
    out = dict(n=len(samples))
    for k, v in samples[0].items():
        if isinstance(v, (int, float)) and v is not None:
            vals = np.array([s[k] for s in samples if isinstance(s.get(k), (int, float))], float)
            if k in ("phi_deg", "alpha_deg", "gamma_deg"):       # angles: around the circular mean
                m = math.degrees(math.atan2(np.mean(np.sin(np.radians(vals))), np.mean(np.cos(np.radians(vals)))))
                vals = (vals - m + 180) % 360 - 180 + m
            q16, q84 = np.percentile(vals, [16, 84])
            out[k] = float((q84 - q16) / 2)
    return out


# ---------------------------------------------------------------- per-residue model-free
def _calc_residue(model, x, A, tau, physs, idx, ref_field):
    """back-calculated values for the observations idx [(dataset, kind)]"""
    rex = 0.0
    if model == 5:
        S2f, S2s, ts = x
        S2, te, kw = S2f * S2s, 0.0, dict(S2f=S2f, ts=ts)
    else:
        S2 = x[0]
        te = x[1] if model in (2, 4) else 0.0
        rex = x[-1] if model in (3, 4) else 0.0
        kw = {}
    cache = {}
    out = np.empty(len(idx))
    for i, (d, k) in enumerate(idx):
        if d not in cache:
            J = spectral_density(physs[d].w, A, tau, S2=S2, te=te, **kw)
            cache[d] = physs[d].rates(J, rex, ref_field)
        out[i] = cache[d][k]
    return out


def _bounds(model, ts_max=TS_MAX):
    lo = {1: [0], 2: [0, 0], 3: [0, 0], 4: [0, 0, 0], 5: [0, 0, 0]}[model]
    hi = {1: [1], 2: [1, TE_MAX], 3: [1, REX_MAX], 4: [1, TE_MAX, REX_MAX], 5: [1, 1, ts_max]}[model]
    return np.array(lo, float), np.array(hi, float)


def _scale(model):
    return {1: [1], 2: [1, 1e-10], 3: [1, 1], 4: [1, 1e-10, 1], 5: [1, 1, 1e-9]}[model]


def _starts(model):
    S2s = (0.5, 0.8, 0.95)
    if model == 1:
        return [[s] for s in S2s]
    if model == 2:
        return [[s, te] for s in S2s for te in (20e-12, 100e-12, 500e-12)]
    if model == 3:
        return [[s, rx] for s in S2s for rx in (0.5, 3.0, 10.0)]
    if model == 4:
        return [[s, te, rx] for s in S2s for te in (20e-12, 200e-12) for rx in (0.5, 5.0)]
    return [[f, s, ts] for f in (0.8, 0.95) for s in (0.5, 0.85) for ts in (0.5e-9, 2e-9)]


def fit_residue_model(model, y, s, idx, A, tau, physs, ref_field, x0s=None, ts_max=TS_MAX):
    lo, hi = _bounds(model, ts_max)
    sc = np.array(_scale(model), float)
    best = None
    for x0 in (x0s or _starts(model)):
        x0 = np.clip(np.array(x0, float), lo + 1e-12 * sc, hi - 1e-12 * sc)
        try:
            r = least_squares(lambda x: (_calc_residue(model, x * sc, A, tau, physs, idx, ref_field) - y) / s, x0 / sc, bounds=(lo / sc, hi / sc), method="trf",
                              max_nfev=400)
        except Exception:
            continue
        c = float(np.sum(r.fun ** 2))
        if best is None or c < best[1]:
            best = (r.x * sc, c)
    return best


def fit_residues(datasets, tensor: Tensor, vecs_by_res=None, residues=None, models=(1, 2, 3, 4, 5), r_nh=R_NH, csa=CSA_N, ref_field=None, mc=MC_N,
                 seed=MC_SEED):
    """models 1-5 for each residue with the tensor fixed; AIC; Monte Carlo errors of the chosen model. Returns a list of dicts"""
    physs = [Physics(ds.field, r_nh, csa) for ds in datasets]
    ref = ref_field or datasets[0].field
    rs = residues or sorted(set().union(*[set(ds.rows) for ds in datasets]))
    rng = np.random.default_rng(seed)
    ts_max = min(TS_MAX, tensor.tm)          # model 5: ts < tm (internal motion faster than the overall tumbling; else S2s is undetermined)
    out = []
    for n in rs:
        if tensor.kind != "iso" and (vecs_by_res is None or n not in vecs_by_res):
            out.append(dict(residue=n, model=None, note="no NH vector in the structure"))
            continue
        y, s, idx = _obs(datasets, n)
        row = dict(residue=n, n_data=len(y))
        if len(y) < 2:
            row.update(model=None, note="fewer than 2 data")
            out.append(row)
            continue
        A, tau = tensor.terms(np.array([vecs_by_res[n]]) if tensor.kind != "iso" else np.zeros((1, 3)))
        A, tau = A[0], tau[0]
        fits = {}
        for m in models:
            k = len(MODELS[m])
            if k > len(y):
                continue
            if m in (3, 4) and not any(kd == 1 for _, kd in idx):
                continue                                              # Rex needs an R2
            b = fit_residue_model(m, y, s, idx, A, tau, physs, ref, ts_max=ts_max)
            if b is not None and m == 5 and b[0][2] >= TS_AT_BOUND * ts_max:
                row["note"] = "model 5 rejected: ts %.2f ns at the tm bound" % (b[0][2] * 1e9)
                continue
            if b is not None:
                fits[m] = dict(x=b[0], chi2=b[1], k=k, aic=b[1] + 2 * k)
        if not fits:
            row.update(model=None, note="no model could be fitted")
            out.append(row)
            continue
        m = min(fits, key=lambda q: (fits[q]["aic"], fits[q]["k"]))
        f = fits[m]
        row.update(model=m, chi2=f["chi2"], AIC=f["aic"], k=f["k"], exact_fit=f["k"] == len(y), aic_all={str(q): fits[q]["aic"] for q in fits})
        row.update(_params(m, f["x"]))
        # Monte Carlo: data drawn around the back-calculated values of the chosen model, refitted from its best fit
        if mc:
            calc = _calc_residue(m, f["x"], A, tau, physs, idx, ref)
            S = []
            for _ in range(mc):
                yy = calc + rng.normal(0, 1, len(y)) * s
                b = fit_residue_model(m, yy, s, idx, A, tau, physs, ref, x0s=[f["x"]], ts_max=ts_max)
                if b is not None:
                    S.append(_params(m, b[0]))
            sp = _spread(S)
            for key in ("S2", "te_ps", "Rex", "S2f", "S2s", "ts_ns"):
                if key in row and row[key] is not None and key in sp:
                    row["d" + key] = sp[key]
        row["back_calc"] = [float(v) for v in _calc_residue(m, f["x"], A, tau, physs, idx, ref)]
        out.append(row)
    return out


def _params(m, x):
    if m == 5:
        S2f, S2s, ts = (float(v) for v in x)
        return dict(S2=S2f * S2s, S2f=S2f, S2s=S2s, ts_ns=ts * 1e9, te_ps=None, Rex=None)
    p = dict(S2=float(x[0]), te_ps=None, Rex=None, S2f=None, S2s=None, ts_ns=None)
    if m in (2, 4):
        p["te_ps"] = float(x[1]) * 1e12
    if m in (3, 4):
        p["Rex"] = float(x[-1])
    return p


# ---------------------------------------------------------------- numbering of the structure onto the data (as autoPilot: the sequence is the reference)
AA1 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S",
           THR="T", TRP="W", TYR="Y", VAL="V", MSE="M", HSD="H", HSE="H", HIE="H", HID="H", HIP="H")
NUM_MATCH = 0.9                   # share of the structure residues (with a reference letter) whose names must agree after the offset


def calibrate_numbering(sres, sequence=None, first=1, names=None) -> dict:
    """the offset that puts the structure's residue numbers on the data's (author
    ). sres: [(number, 3-letter)] of the chain; sequence / first: the project sequence and the number of its first residue (the reference, as
    autoPilot / predictors.place); names: {data residue: one-letter} (autoRelax labels, a table, BMRB). Order: (1) the project sequence by predictors.place
    (a tag or a shorter construct at the ends is fine, nothing may differ inside); (2) structures with gaps: the residue numbers + an offset that makes
    >= 90 % of the names agree with the sequence, else with the data names; (3) nothing to compare: the numbers as they are (said so).
    Then the data names are checked against the result. Returns dict(offset, how, note, matched, compared); raises ValueError when nothing fits."""
    sres = [(int(n), AA1.get((r or "").upper(), "X")) for n, r in sres]
    names = names or {}
    seq = re.sub(r"[^A-Za-z]", "", sequence or "").upper()
    if not sres:
        raise ValueError("no amino acid residues in the structure chain")
    ref = {first + i: a for i, a in enumerate(seq)} if seq else dict(names)
    src = "the project sequence" if seq else "the residue names of the data" if names else None
    out = None
    if seq:
        from .autoassign.predictors import place
        nums = [n for n, _ in sres]
        if nums == list(range(nums[0], nums[0] + len(nums))):              # no gap: the autoPilot placement
            try:
                d, ov = place(seq, "".join(a for _, a in sres), min_overlap=min(10, len(sres)))
                off = first + d - nums[0]
                out = dict(offset=off, how="sequence", matched=ov, compared=ov)
            except ValueError:
                out = None
    if out is None and ref:
        best = None
        lo, hi = min(ref) - max(n for n, _ in sres), max(ref) - min(n for n, _ in sres)
        for off in range(lo, hi + 1):
            c = [(a, ref[n + off]) for n, a in sres if n + off in ref]
            if len(c) < min(10, len(sres), len(ref)):
                continue
            m = sum(1 for a, b in c if a == b)
            key = (m / len(c), m, -abs(off))
            if best is None or key > best[0]:
                best = (key, off, m, len(c))
        if best is None or best[0][0] < NUM_MATCH:
            raise ValueError("the structure does not fit %s: at the best offset %s only %s of the residue names agree (%.0f %% needed); check the chain and "
                             "the sequence" % (src, best[1] if best else "?", "%d of %d" % (best[2], best[3]) if best else "none", 100 * NUM_MATCH))
        out = dict(offset=best[1], how="names" if not seq else "sequence (numbers)", matched=best[2], compared=best[3])
    if out is None:
        return dict(offset=0, how="none", matched=0, compared=0, note="no sequence and no residue names: the structure numbers are used as they are (not checked)")
    # the data names against the placed structure
    sm = {n + out["offset"]: a for n, a in sres}
    c = [(n, a, sm[n]) for n, a in names.items() if n in sm]
    bad = [(n, a, b) for n, a, b in c if a != b]
    if c and len(bad) > (1 - NUM_MATCH) * len(c):
        raise ValueError("after the numbering (offset %+d) %d of %d data residues have another name in the structure (e.g. %s): check the assignment numbering" % (
            out["offset"], len(bad), len(c), ", ".join("%d %s / %s" % x for x in bad[:4])))
    out["note"] = ("structure numbers %s (%s, %d of %d residues agree)" % ("as they are" if out["offset"] == 0 else "moved by %+d" % out["offset"], src, out["matched"], out["compared"])
                   + ("; %d data residue name(s) differ: %s" % (len(bad), ", ".join("%d %s / %s" % x for x in bad[:6])) if bad else ""))
    out["data_mismatch"] = [list(x) for x in bad]
    return out


# ---------------------------------------------------------------- the whole analysis and its files
def run(datasets: List[Dataset], structure: Optional[str] = None, chain: Optional[str] = None, out_dir: Optional[str] = None, r_nh=R_NH, csa=CSA_N,
        tensor_kind="auto", mc=MC_N, ref_field=None, plots=True, log=print, sequence: Optional[str] = None, first: int = 1):
    data_notes = [n for d in datasets for n in getattr(d, "notes", [])]
    if log:
        for n in data_notes:
            log(n)
    vecs, sinfo = (nh_vectors(structure, chain) if structure else (None, None))
    numbering = None
    if structure:
        names = {}
        for d in datasets:
            for n, a in d.names.items():
                if names.get(n, a) != a:
                    raise ValueError("residue %d is %s in one data set and %s in another" % (n, names[n], a))
                names[n] = a
        numbering = calibrate_numbering(sinfo["residues"], sequence, first, names)
        if numbering["offset"]:
            vecs = {n + numbering["offset"]: v for n, v in vecs.items()}
        sinfo = dict(sinfo, numbering=numbering)
        if log:
            log("numbering: " + numbering["note"])
    if log:
        log("fields: %s MHz; structure: %s" % (", ".join("%.1f" % d.field for d in datasets), structure or "none (isotropic tensor only)"))
    kinds = ("iso", "axial", "aniso") if tensor_kind == "auto" else (tensor_kind,) if tensor_kind == "iso" else ("iso", tensor_kind)
    T = fit_tensor(datasets, vecs, kinds=kinds, r_nh=r_nh, csa=csa, mc=mc, force=None if tensor_kind == "auto" else tensor_kind)
    tensor = T["tensor"]
    if log:
        log("tensor: %s, tm %.3f ns (%d rigid residues, %d excluded)" % (T["chosen"], tensor.tm * 1e9, len(T["rigid"]), len(T["excluded"])))
    rows = fit_residues(datasets, tensor, vecs, r_nh=r_nh, csa=csa, ref_field=ref_field, mc=mc)
    result = dict(fields_mhz=[d.field for d in datasets], datasets=[dict(field=d.field, label=d.label, temp_K=d.temp_K, residues=len(d.rows)) for d in datasets],
                  constants=dict(r_nh_A=r_nh * 1e10, csa_ppm=csa * 1e6, gamma_H=GAMMA_H, gamma_N=GAMMA_N), rex_ref_field_mhz=ref_field or datasets[0].field,
                  structure=sinfo, numbering=numbering, data_notes=data_notes, tensor=dict((k, v) for k, v in T.items() if k != "tensor"), residues=rows, mc=mc)
    if out_dir:
        write_outputs(result, datasets, out_dir, plots=plots)
    return result


def _tensor_of_summary(s):
    if s["kind"] == "iso":
        return Tensor("iso", tm=s["tm_ns"] * 1e-9)
    if s["kind"] == "axial":
        return Tensor("axial", Dpar=s["Dpar"], Dper=s["Dper"], theta=math.radians(s["theta_deg"]), phi=math.radians(s["phi_deg"]))
    return Tensor("aniso", Dx=s["Dx"], Dy=s["Dy"], Dz=s["Dz"], alpha=math.radians(s["alpha_deg"]), beta=math.radians(s["beta_deg"]), gamma=math.radians(s["gamma_deg"]))


CSV_COLS = ["residue", "model", "S2", "dS2", "te_ps", "dte_ps", "Rex", "dRex", "S2f", "dS2f", "S2s", "dS2s", "ts_ns", "dts_ns", "chi2", "AIC", "k", "n_data",
            "exact_fit", "note"]


def write_outputs(result, datasets, out_dir, plots=True):
    os.makedirs(out_dir, exist_ok=True)
    f = lambda v: "" if v is None else ("%.6g" % v if isinstance(v, float) else str(v))
    with open(os.path.join(out_dir, "modelfree.csv"), "w") as fh:
        fh.write(",".join(CSV_COLS) + "\n")
        for r in result["residues"]:
            fh.write(",".join(f(r.get(c)) for c in CSV_COLS) + "\n")
    with open(os.path.join(out_dir, "modelfree.json"), "w") as fh:
        json.dump(result, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    write_tensor2_table(datasets, os.path.join(out_dir, "tensor2_data.txt"))
    if plots:
        plot_results(result, out_dir)


def write_tensor2_table(datasets, path):
    """a plain table of the data for an external check with TENSOR2: one block per field, residue R1 dR1 R2 dR2 NOE dNOE (s-1).
    NOTE: the column order and header of TENSOR2's own input format are still to be checked against its manual (not available offline)."""
    with open(path, "w") as fh:
        fh.write("# PheasantNMR relaxation data for TENSOR2 (check the column order against the TENSOR2 manual before use)\n")
        for ds in datasets:
            fh.write("# field %.3f MHz%s\n" % (ds.field, (", %.1f K" % ds.temp_K) if ds.temp_K else ""))
            fh.write("# residue  R1  dR1  R2  dR2  NOE  dNOE\n")
            for n in sorted(ds.rows):
                r = ds.rows[n]
                if all(v is not None for v in r):
                    fh.write("%5d %9.4f %8.4f %9.4f %8.4f %8.4f %8.4f\n" % ((n,) + tuple(r)))


def plot_results(result, out_dir):
    """S2, te, Rex along the sequence: transparent PNG, SVG, PDF (matplotlib, optional)"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    R = [r for r in result["residues"] if r.get("model")]
    if not R:
        return None
    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for a, key, lab in ((ax[0], "S2", "S$^2$"), (ax[1], "te_ps", "$\\tau_e$ (ps)"), (ax[2], "Rex", "R$_{ex}$ (s$^{-1}$)")):
        pts = [(r["residue"], r[key], r.get("d" + key)) for r in R if r.get(key) is not None]
        if pts:
            x, y, e = zip(*pts)
            a.errorbar(x, y, yerr=[v or 0 for v in e], fmt="o", ms=3, lw=0.8, color="#1f5fbf")
        a.set_ylabel(lab)
    ax[0].set_ylim(0, 1.05)
    ax[2].set_xlabel("residue")
    ax[0].set_title("Model-free: tensor %s, tm %.2f ns" % (result["tensor"]["chosen"], result["tensor"]["summary"]["tm_ns"]), fontsize=10)
    fig.tight_layout()
    paths = []
    for ext in ("png", "svg", "pdf"):
        p = os.path.join(out_dir, "modelfree." + ext)
        fig.savefig(p, transparent=True, dpi=200)
        paths.append(p)
    plt.close(fig)
    return paths
