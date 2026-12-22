"""The template structure of the NOESY assignment: protons of a PDB / mmCIF file (heavy atoms only is enough: the hydrogens are built), grouped in sites, and the distances between the sites.

* Sites are groups of protons on one heavy atom: the amide proton ``H`` (on N), ``HA``, the two protons of a CH2 (``HB``), a methyl (``HG2``: the three protons), an aromatic ``HD1`` ...
  The names are those of ``writeback.h_name`` without the 2 / 3 of a CH2 (the two protons are not told apart). Exchangeable protons other than the amide proton of the chain (OH, NH3+,
  side-chain NH2) are not sites.
* Hydrogens are taken from the file when present (an NMR model), else built: the amide H on the bisector opposite the two neighbours (1.01 A), an sp3 CH opposite the sum of its three
  neighbours (1.09 A), a CH2 on the two tetrahedral positions, a methyl by three staggered tetrahedral positions, an aromatic CH in the ring plane (1.08 A).
* Distances are effective: r_eff = (sum over the proton pairs of < r^-6 >_models)^(-1/6) between two sites (summing over the pairs of a methyl, a CH2 ...), averaged over all models of the file.
* Numbering: the residues of the structure are put on the sequence of the assignment by ``predictors.place`` (the assignment sequence is the reference).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

AA3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")

# the heavy neighbours of every carbon that carries protons, in a fixed order; the carbons of an aromatic ring carry one proton in the ring plane
TOPO = {
    "A": dict(CB=("CA",)),
    "R": dict(CB=("CA", "CG"), CG=("CB", "CD"), CD=("CG", "NE")),
    "N": dict(CB=("CA", "CG")), "D": dict(CB=("CA", "CG")), "C": dict(CB=("CA", "SG")),
    "Q": dict(CB=("CA", "CG"), CG=("CB", "CD")), "E": dict(CB=("CA", "CG"), CG=("CB", "CD")),
    "G": {},
    "H": dict(CB=("CA", "CG"), CD2=("CG", "NE2"), CE1=("ND1", "NE2")),
    "I": dict(CB=("CA", "CG1", "CG2"), CG1=("CB", "CD1"), CG2=("CB",), CD1=("CG1",)),
    "L": dict(CB=("CA", "CG"), CG=("CB", "CD1", "CD2"), CD1=("CG",), CD2=("CG",)),
    "K": dict(CB=("CA", "CG"), CG=("CB", "CD"), CD=("CG", "CE"), CE=("CD", "NZ")),
    "M": dict(CB=("CA", "CG"), CG=("CB", "SD"), CE=("SD",)),
    "F": dict(CB=("CA", "CG"), CD1=("CG", "CE1"), CD2=("CG", "CE2"), CE1=("CD1", "CZ"), CE2=("CD2", "CZ"), CZ=("CE1", "CE2")),
    "P": dict(CB=("CA", "CG"), CG=("CB", "CD"), CD=("CG", "N")),
    "S": dict(CB=("CA", "OG")),
    "T": dict(CB=("CA", "OG1", "CG2"), CG2=("CB",)),
    "W": dict(CB=("CA", "CG"), CD1=("CG", "NE1"), CE3=("CD2", "CZ3"), CZ2=("CE2", "CH2"), CZ3=("CE3", "CH2"), CH2=("CZ2", "CZ3")),
    "Y": dict(CB=("CA", "CG"), CD1=("CG", "CE1"), CD2=("CG", "CE2"), CE1=("CD1", "CZ"), CE2=("CD2", "CZ")),
    "V": dict(CB=("CA", "CG1", "CG2"), CG1=("CB",), CG2=("CB",)),
}
AROMATIC = {"F": ("CD1", "CD2", "CE1", "CE2", "CZ"), "Y": ("CD1", "CD2", "CE1", "CE2"), "W": ("CD1", "CE3", "CZ2", "CZ3", "CH2"), "H": ("CD2", "CE1")}
L_CH, L_NH, L_ARO = 1.09, 1.01, 1.08


def _u(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _sp3_one(c, nb):
    return c + L_CH * _u(-sum(_u(n - c) for n in nb))


def _sp3_two(c, nb):
    u1, u2 = _u(nb[0] - c), _u(nb[1] - c)
    b, n = _u(-(u1 + u2)), _u(np.cross(u1, u2))
    a = np.deg2rad(54.75)
    return np.stack([c + L_CH * (np.cos(a) * b + s * np.sin(a) * n) for s in (1, -1)], 1)          # [models, 2, 3]


def _methyl(c, nb, nb2=None):
    ax = _u(c - nb[0])
    ref = (nb2 - nb[0]) if nb2 is not None else np.cross(ax, np.array([0.31, 0.53, 0.79]))
    e1 = _u(ref - (ref * ax).sum(-1, keepdims=True) * ax)
    e2 = np.cross(ax, e1)
    t = np.deg2rad(70.5)
    return np.stack([c + L_CH * (np.cos(t) * ax + np.sin(t) * (np.cos(p) * e1 + np.sin(p) * e2)) for p in np.deg2rad([60.0, 180.0, 300.0])], 1)


def _aromatic(c, nb):
    return c + L_ARO * _u(-(_u(nb[0] - c) + _u(nb[1] - c)))


@dataclass
class Site:
    res: int                    # residue number of the sequence of the assignment
    aa: str
    name: str                   # H, HA, HB, HG2, HD1 ... (the proton group)
    carbon: str                 # the heavy atom it is on (N for the amide proton)
    xyz: np.ndarray             # [models, members, 3]


def parse(text: str, chain: Optional[str] = None):
    """The atoms of a PDB or mmCIF text: ``(models, resinfo)``: ``models`` a list over the models of dict (res index, atom name) -> xyz; ``resinfo`` the list of (number, aa one letter) of the chain in order."""
    atoms = []                                    # (model, chain, number, aa3, name, xyz)
    if "_atom_site." in text:
        cols, rows, on = [], [], False
        for ln in text.splitlines():
            if ln.startswith("_atom_site."):
                cols.append(ln.strip()); on = True
            elif on and ln.startswith(("ATOM", "HETATM")):
                rows.append(ln.split())
            elif on and cols and rows and (ln.startswith(("#", "loop_", "_")) or not ln.strip()):
                break
        ix = {c: i for i, c in enumerate(cols)}
        for p in rows:
            if p[ix["_atom_site.group_PDB"]] != "ATOM":
                continue
            ch = p[ix.get("_atom_site.auth_asym_id", ix["_atom_site.label_asym_id"])]
            num = int(p[ix.get("_atom_site.auth_seq_id", ix["_atom_site.label_seq_id"])])
            name = p[ix.get("_atom_site.auth_atom_id", ix["_atom_site.label_atom_id"])].strip('"')
            m = int(p[ix["_atom_site.pdbx_PDB_model_num"]]) if "_atom_site.pdbx_PDB_model_num" in ix else 1
            atoms.append((m, ch, num, p[ix["_atom_site.label_comp_id"]], name, (float(p[ix["_atom_site.Cartn_x"]]), float(p[ix["_atom_site.Cartn_y"]]), float(p[ix["_atom_site.Cartn_z"]]))))
    else:
        m = 1
        for ln in text.splitlines():
            if ln.startswith("MODEL"):
                m = int(ln.split()[1])
            elif ln.startswith("ATOM"):
                atoms.append((m, ln[21], int(ln[22:26]), ln[17:20].strip(), ln[12:16].strip(), (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))))
    chains = []
    for a in atoms:
        if a[1] not in chains:
            chains.append(a[1])
    if not chains:
        raise ValueError("no atoms in the structure")
    if chain is None:
        if len(chains) > 1:
            raise ValueError("the structure has %d chains (%s): choose one" % (len(chains), ", ".join(chains)))
        chain = chains[0]
    sel = [a for a in atoms if a[1] == chain and a[3] in AA3]
    if not sel:
        raise ValueError("chain %s has no amino acid atoms" % chain)
    order, seen = [], {}
    for a in sel:
        if (a[2], a[3]) not in seen:
            seen[(a[2], a[3])] = len(order)
            order.append((a[2], AA3[a[3]]))
    models: Dict[int, dict] = {}
    for m, _, num, rn, name, xyz in sel:
        models.setdefault(m, {})[(seen[(num, rn)], name)] = xyz
    return [models[k] for k in sorted(models)], order


def chain_sequences(text: str) -> List[Tuple[str, str]]:
    """[(chain id, one-letter sequence of its amino acids in order)] of a PDB / mmCIF text, in file order (the chain ids as ``parse`` reads them: auth_asym_id in mmCIF)"""
    out = []
    ids = []
    if "_atom_site." in text:
        cols, on = [], False
        rows = []
        for ln in text.splitlines():
            if ln.startswith("_atom_site."):
                cols.append(ln.strip()); on = True
            elif on and ln.startswith(("ATOM", "HETATM")):
                rows.append(ln.split())
            elif on and cols and rows and (ln.startswith(("#", "loop_", "_")) or not ln.strip()):
                break
        ix = {c: i for i, c in enumerate(cols)}
        for p in rows:
            if p[ix["_atom_site.group_PDB"]] != "ATOM":
                continue
            ids.append((p[ix.get("_atom_site.auth_asym_id", ix["_atom_site.label_asym_id"])], p[ix.get("_atom_site.auth_seq_id", ix["_atom_site.label_seq_id"])], p[ix["_atom_site.label_comp_id"]]))
    else:
        for ln in text.splitlines():
            if ln.startswith("ENDMDL"):
                break                                                      # the first model is enough
            if ln.startswith("ATOM") and len(ln) >= 27:
                ids.append((ln[21], ln[22:27], ln[17:20].strip()))
    seen, order = set(), []
    for ch, num, rn in ids:
        if rn not in AA3 or (ch, num) in seen:
            continue
        seen.add((ch, num))
        if ch not in order:
            order.append(ch)
            out.append([ch, ""])
        out[order.index(ch)][1] += AA3[rn]
    return [(c, q) for c, q in out]


def chain_text(text: str, chain: str) -> str:
    """the same PDB / mmCIF text with the atoms of ``chain`` only (other records kept)"""
    lines = text.splitlines(keepends=True)
    if "_atom_site." in text:
        cols, out, on = [], [], False
        for ln in lines:
            if ln.startswith("_atom_site."):
                cols.append(ln.strip()); on = True
                out.append(ln)
                continue
            if on and ln.startswith(("ATOM", "HETATM", "ANISOU")):
                ix = {c: i for i, c in enumerate(cols)}
                p = ln.split()
                k = ix.get("_atom_site.auth_asym_id", ix.get("_atom_site.label_asym_id"))
                if k is not None and k < len(p) and p[k] != chain:
                    continue
            elif on and cols and ln.startswith(("#", "loop_")):
                on = False
            out.append(ln)
        return "".join(out)
    return "".join(ln for ln in lines if not ln.startswith(("ATOM", "HETATM", "ANISOU", "TER")) or (len(ln) > 21 and ln[21] == chain))


def build_sites(text: str, chain: Optional[str], seq: str, first: int = 1) -> Tuple[List[Site], dict]:
    """The sites of a structure placed on the sequence of the assignment. Returns ``(sites, info)``; ``info`` says how many residues and models, whether the hydrogens were in the file, and the
    alignment note."""
    from . import predictors
    models, order = parse(text, chain)
    pseq = "".join(a for _, a in order)
    d, n = predictors.place(seq, pseq)
    M = len(models)
    has_h = any(k[1] in ("H", "HN") for k in models[0])
    sites: List[Site] = []

    def get(i, name):
        try:
            return np.array([m[(i, name)] for m in models], float)
        except KeyError:
            return None
    for i, (num, aa) in enumerate(order):
        r = first + i + d
        if not 0 <= r - first < len(seq):
            continue
        N, CA = get(i, "N"), get(i, "CA")
        if aa != "P" and N is not None and i > 0:
            C0 = get(i - 1, "C")
            if C0 is not None and CA is not None and np.linalg.norm(C0[0] - N[0]) < 1.6:
                h = np.array([m[(i, "H")] if (i, "H") in m else m.get((i, "HN"), (np.nan,) * 3) for m in models], float) if has_h else None
                pos = h if (h is not None and not np.isnan(h).any()) else N + L_NH * _u(-(_u(C0 - N) + _u(CA - N)))
                sites.append(Site(r, aa, "H", "N", pos[:, None, :]))
        C = get(i, "C")
        if CA is not None and N is not None and C is not None:
            CB = get(i, "CB")
            if aa == "G":
                sites.append(Site(r, aa, "HA", "CA", _sp3_two(CA, (N, C))))
            elif CB is not None:
                sites.append(Site(r, aa, "HA", "CA", _sp3_one(CA, (N, C, CB))[:, None, :]))
        for carbon, nbn in TOPO[aa].items():
            c = get(i, carbon)
            nb = [get(i, x) for x in nbn]
            if c is None or any(x is None for x in nb):
                continue
            if carbon in AROMATIC.get(aa, ()):
                xyz = _aromatic(c, nb)[:, None, :]
            elif len(nb) == 1:
                xyz = _methyl(c, nb, get(i, "CA") if carbon == "CB" else get(i, "CB"))
            elif len(nb) == 2:
                xyz = _sp3_two(c, nb)
            else:
                xyz = _sp3_one(c, nb)[:, None, :]
            sites.append(Site(r, aa, "H" + carbon[1:], carbon, xyz))
    info = dict(models=M, residues=len(order), hydrogens_in_file=bool(has_h), offset=int(d), overlap=int(n), sites=len(sites))
    return sites, info


def r6_matrix(sites: List[Site], cutoff: float = 12.0) -> np.ndarray:
    """``S[i, j] = sum over the proton pairs of the two sites of < r^-6 >`` over the models (A^-6); the diagonal is 0. Pairs farther apart than ``cutoff`` (between the centres) are 0."""
    S = len(sites)
    M = sites[0].xyz.shape[0]
    cen = np.stack([s.xyz.mean(1) for s in sites], 1)                  # [M, S, 3]
    out = np.zeros((S, S))
    for m in range(M):
        d = np.linalg.norm(cen[m][:, None] - cen[m][None], axis=-1)
        near = np.argwhere((d < cutoff) & (d > 0))
        for i, j in near:
            if j <= i:
                continue
            a, b = sites[i].xyz[m], sites[j].xyz[m]
            r = np.linalg.norm(a[:, None] - b[None], axis=-1)
            out[i, j] += (r ** -6.0).sum()
    out = (out + out.T) / M
    return out


PROCHIRAL_METHYLS = {"V": ("HG1", "HG2"), "L": ("HD1", "HD2")}


def prochiral_union(sites: List[Site], r6: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """The r^-6 matrix with every Val HG1 / HG2 and Leu HD1 / HD2 methyl pair as one: a member's row and column become the sum of both members' (two pairs: the sum of the four),
    so a candidate's distance no longer depends on which methyl the names (1 / 2, not stereospecific) call which (the stereospecific swap of 3D structure). The distance
    between the two members of a pair is kept. Returns ``(r6, [(i, j)])``."""
    idx = {(s.res, s.name): k for k, s in enumerate(sites)}
    pairs = []
    for k, s in enumerate(sites):
        pr = PROCHIRAL_METHYLS.get(s.aa)
        if pr and s.name == pr[0] and (s.res, pr[1]) in idx:
            pairs.append((k, idx[(s.res, pr[1])]))
    out = r6.copy()
    for i, j in pairs:
        keep = out[i, j]
        row = out[i] + out[j]
        out[i], out[j] = row, row
        out[:, i], out[:, j] = row, row
        out[i, i] = out[j, j] = 0.0
        out[i, j] = out[j, i] = keep
    return out, pairs


def r_eff(r6: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.where(r6 > 0, r6 ** (-1.0 / 6.0), np.inf)
