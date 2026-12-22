"""NOEmatch-4 features (an optional tool).

Observed side (no assignment is read): the 15N-HSQC and 13C-HSQC peaks are the roots (amide H/N, NH2 / indole by position, every CH peak), the 15N- and 13C-NOESY
peaks are grouped into strips of the roots (multi-membership; calibrated onto the HSQC positions by a grid of offsets). Template side: every proton of the template
structure (methyl = one node at the centroid) with residue type, class, kind, carbon type and DSSP state. numpy / scipy / gemmi; no torch (``net.py`` has the model)."""
from __future__ import annotations

import difflib
import json
import os
import tempfile

import numpy as np
from scipy.spatial import cKDTree

AA = "ACDEFGHIKLMNPQRSTVWY"
CTYPE = {"CA": 0, "CB": 1, "CG": 2, "CG1": 2, "CG2": 2, "CD": 3, "CD1": 3, "CD2": 3, "CE": 4, "CE1": 4, "CE2": 4, "CE3": 4, "CZ": 5, "CZ2": 5, "CZ3": 5, "CH2": 5}
METHYL_PAIRS = {("VAL", "MCG1"): "MCG2", ("VAL", "MCG2"): "MCG1", ("LEU", "MCD1"): "MCD2", ("LEU", "MCD2"): "MCD1"}
THREE = {"ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F", "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q",
         "ARG": "R", "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y"}
AA3 = {v: k for k, v in THREE.items()}
EXCH = ("O", "OG", "OG1", "OH", "NZ", "SG", "OE1", "OE2", "OD1", "OD2", "NE", "NH1", "NH2", "ND1")
NH_SC = {("ASN", "ND2"), ("GLN", "NE2"), ("TRP", "NE1"), ("HIS", "NE2")}
TOL13 = (0.4, 0.03)
TOL15 = (0.4, 0.035)
KINDS = ("amide", "NH2/indole", "CH")


def fold(x, lo, sw):
    return x if sw is None else lo + np.mod(x - lo, sw)


def match(peaksXH, rootsXH, tol):
    """fraction of peaks with a root within tol, and the (dX, dH) of the nearest matches"""
    t = cKDTree(rootsXH / tol)
    d, k = t.query(peaksXH / tol, distance_upper_bound=1.0)
    ok = np.isfinite(d)
    return ok.mean(), (peaksXH[ok] - rootsXH[k[ok]])


def strips_real(rootsXH, peaks, tol):
    """peaks (X, H direct, H indirect, I) -> flat strips (root, H indirect, rel, n_share); rel = |I| / largest |I| in the strip (0.125 when intensities are missing)"""
    if not len(peaks) or not len(rootsXH):
        return np.zeros((0, 4), np.float32)
    t = cKDTree(rootsXH / np.array(tol))
    mem = t.query_ball_point(peaks[:, :2] / np.array(tol), 1.0)
    ns = np.array([len(m) for m in mem])
    byr = {}
    for q, m in enumerate(mem):
        for r in m:
            byr.setdefault(r, []).append(q)
    out = []
    for r, qs in byr.items():
        I = np.abs(peaks[qs, 3])
        ref = np.nanmax(I) if np.isfinite(I).any() and np.nanmax(I) > 0 else None
        for q, i in zip(qs, I):
            out.append((r, peaks[q, 2], min(1.5, i / ref) if (ref and np.isfinite(i)) else 0.125, ns[q]))
    return np.array(out, np.float32) if out else np.zeros((0, 4), np.float32)


def parent_of(rname, hname, heavy):
    """proton name -> parent heavy atom name in this residue (longest name prefix that exists), or None"""
    if hname in ("H", "HN"):
        return "N"
    for k in range(len(hname), 1, -1):
        for el in ("C", "N"):
            c = el + hname[1:k]
            if c in heavy:
                return c
    return None


def template(path, seq):
    """the template protons (nodes) of the first model / first protein chain of ``path`` aligned to ``seq``: (nodes, pos, key, par, res, keep) or None"""
    import gemmi
    from ..structure import dssp as DS
    st = gemmi.read_structure(path)
    for k in range(len(st) - 1, 0, -1):
        del st[k]
    st.remove_ligands_and_waters()
    st.remove_alternative_conformations()
    chs = [c for c in st[0] if sum(1 for r in c if r.name in THREE) >= 30]
    if not chs:
        return None
    ch = chs[0]
    res_all = [r for r in ch if r.name in THREE]
    cseq = "".join(THREE[r.name] for r in res_all)
    sm = difflib.SequenceMatcher(None, seq, cseq, autojunk=False)
    smap = {}
    for b in sm.get_matching_blocks():
        for k in range(b.size):
            smap[b.a + k] = b.b + k
    if len(smap) < 0.8 * min(len(seq), len(cseq)):
        return None
    if sum(1 for r in res_all for a in r if a.element.name == "H") == 0:
        return None
    keep = sorted(smap)
    res = [res_all[smap[i]] for i in keep]
    fd, tmp = tempfile.mkstemp(suffix=".pdb")
    os.close(fd)
    try:
        st.write_pdb(tmp)
        dd = DS.assign(open(tmp).read(), ch.name)
    finally:
        os.remove(tmp)
    ss_of = dict(zip([int(x) for x in dd["nums"]], dd["ss3"]))
    nodes, pos, key = [], [], {}
    for i, (s0, r) in enumerate(zip(keep, res)):
        heavy = {a.name: np.array(a.pos.tolist()) for a in r if a.element.name != "H"}
        groups = {}
        for a in r:
            if a.element.name != "H":
                continue
            p = np.array(a.pos.tolist())
            best, bd = None, 1.35
            for nm, q in heavy.items():
                dd_ = np.linalg.norm(p - q)
                if dd_ < bd:
                    best, bd = nm, dd_
            if best is None or best in EXCH:
                continue
            if best == "N" and a.name not in ("H", "HN"):
                continue
            if best[0] == "N" and best != "N" and (r.name, best) not in NH_SC:
                continue
            groups.setdefault(best, []).append((a.name, p))
        for par, lst in groups.items():
            nh = len(lst)
            items = [("M" + par, np.mean([p for _, p in lst], 0))] if (nh == 3 and par[0] == "C") else [("H" if n == "HN" else n, p) for n, p in lst]
            for nm, p in items:
                if par[0] == "C" and par != "C":
                    kind = 2
                elif par == "N":
                    kind = 0
                else:
                    kind = 1
                cls = 0 if par[0] == "N" else 1 if par == "CA" else 2 if par == "CB" else 3
                ctype = CTYPE.get(nm[1:] if nm.startswith("M") else "C" + nm[1:].rstrip("23") if len(nm) > 1 else "CA", 6) if kind == 2 else 7
                key[(s0 + 1, nm)] = len(nodes)
                pos.append(p)
                nodes.append([AA.index(THREE[r.name]), cls, kind, ctype, int(nm.startswith("M")), "HEL".index(ss_of.get(int(r.seqid.num), "L")), i, -1, par])
    for (s, nm), n in key.items():
        rn = res[nodes[n][6]].name
        sib = None
        if (rn, nm) in METHYL_PAIRS:
            sib = key.get((s, METHYL_PAIRS[(rn, nm)]))
        elif nm[-1] in "23" and len(nm) >= 3 and not nm.startswith("M"):
            sib = key.get((s, nm[:-1] + ("3" if nm[-1] == "2" else "2")))
        elif nm[-1] in "12" and nm[:-1] in ("HD2", "HE2"):
            sib = key.get((s, nm[:-1] + ("2" if nm[-1] == "1" else "1")))
        if sib is not None:
            nodes[n][7] = sib
    par = [x.pop() for x in nodes]
    return np.array(nodes, np.int32), np.array(pos, np.float32), key, par, res, keep


# ---- peak lists (Pheasant peak tables; positions and heights only: the assignments stored in them are never read)
def read_peaks(expdir: str, noesy: bool = False):
    """(A (n, ndim) ppm, I (n)) of the peak table of an experiment folder, read-only. Columns as stored (direct 1H first, then the heavy atom, then the indirect 1H)."""
    from .. import peaktable as pt
    p = pt.peaks_path(expdir)
    if not os.path.isfile(p):
        raise ValueError("%s has no peak table" % expdir)
    d = json.load(open(p))
    if not d.get("peaks"):
        raise ValueError("the peak table of %s is empty" % expdir)
    A = np.array([[x["ppm"] for x in q["pos"]] for q in d["peaks"]], float)
    I = np.array([q.get("height") if q.get("height") is not None else np.nan for q in d["peaks"]], float)
    return A, I


def order_cols(A, heavy_lo: float):
    """column order (direct H, heavy, indirect H) of a 2D / 3D list from its values: the heavy column has values > ``heavy_lo``; for a 3D list the direct 1H column is
    the narrower one (amide / bound protons) of the two 1H columns"""
    hv = [k for k in range(A.shape[1]) if np.median(A[:, k]) > heavy_lo]
    if len(hv) != 1:
        raise ValueError("cannot tell the heavy-atom column of a peak list (medians %s)" % ", ".join("%.1f" % np.median(A[:, k]) for k in range(A.shape[1])))
    hs = [k for k in range(A.shape[1]) if k != hv[0]]
    if len(hs) == 2:
        sp = [np.percentile(A[:, k], 95) - np.percentile(A[:, k], 5) for k in hs]
        if hs[0] == 0 or abs(sp[0] - sp[1]) < 0.5:              # stored order (direct first) unless the values clearly say otherwise
            d_ = hs[0]
        else:
            d_ = hs[int(np.argmin(sp))]
        return [d_, hv[0], [k for k in hs if k != d_][0]]
    return [hs[0], hv[0]]


def coarse(R, X, Hd, rX, rH, tol, xr=1.0):
    """grid search of the offsets of a NOESY list against the roots (the NOESY and HSQC may differ by more than the matching tolerance; ICV68 13C-NOESY: -2.7 ppm),
    then median refinement; no folding (same windows)"""
    best = (-1, 0.0, 0.0)
    for dx in np.arange(-xr, xr + 1e-4, 0.05 if xr > 1 else 0.1):
        for dh in np.arange(-0.1, 0.1001, 0.004):
            f = match(np.c_[X - dx, Hd - dh], np.c_[rX, rH], np.array(tol))[0]
            if f > best[0]:
                best = (f, dx, dh)
    f, dx, dh = best
    for _ in range(2):
        f, dev = match(np.c_[X - dx, Hd - dh], np.c_[rX, rH], np.array(tol))
        if len(dev) >= 20:
            dx += float(np.median(dev[:, 0]))
            dh += float(np.median(dev[:, 1]))
    f = match(np.c_[X - dx, Hd - dh], np.c_[rX, rH], np.array(tol))[0]
    return f, dx, dh


def add_hydrogens(path: str, out: str) -> str:
    """hydrogens with OpenMM / pdbfixer when the template has fewer than 50 (ff14SB names = IUPAC); terminal OXT, no new residues"""
    txt = open(path).read()
    if sum(1 for l in txt.splitlines() if l.startswith("ATOM") and l[76:78].strip() == "H") >= 50:
        return path
    from openmm.app import PDBFile
    from pdbfixer import PDBFixer
    fx = PDBFixer(filename=path)
    fx.findMissingResidues()
    fx.missingResidues = {}
    fx.findMissingAtoms()
    os.environ.setdefault("OPENMM_DEFAULT_PLATFORM", "CPU")        # PDBFixer's own contexts on the CPU (a listed GPU platform may not work, e.g. OpenCL on a Mac)
    fx.addMissingAtoms()
    fx.addMissingHydrogens(7.0)
    PDBFile.writeFile(fx.topology, fx.positions, open(out, "w"))
    return out


def prep(C: dict) -> dict:
    """case.npz + node_names.json in C['out'] from C = dict(seq, hsqc15, hsqc13, noesy15 [list], noesy13 [list], template) (experiment folders; template = PDB path)"""
    out = C["out"]
    os.makedirs(out, exist_ok=True)
    if C.get("seed") is not None:                              # the hydrogens PDBFixer adds are placed with random numbers: with a seed the same input gives the same template (SpinWeave prior)
        import random
        random.seed(int(C["seed"]))
        np.random.seed(int(C["seed"]))
    tmpl = add_hydrogens(C["template"], os.path.join(out, "template_H.pdb"))
    seq = C["seq"]
    T = template(tmpl, seq)
    if T is None:
        raise ValueError("the template is not usable (no protein chain of >= 30 residues that matches the sequence, or no hydrogens)")
    nodes, pos, key, par, res, keep = T
    A15, I15 = read_peaks(C["hsqc15"])
    if C.get("hsqc13"):
        A13, I13 = read_peaks(C["hsqc13"])
    else:                                                      # a 15N-labelled sample only (15N-HSQC + 15N-NOESY): no CH roots
        A13, I13 = np.zeros((0, 2)), np.zeros(0)
    A15 = A15[:, order_cols(A15, 60.0)]
    if len(A13):
        A13 = A13[:, order_cols(A13, 9.0)]
    ro = C.get("root_offsets") or {}                           # the HSQC roots onto SpinWeave's frame first (its offsets of the HSQC lists); the model reads the
    o15, o13 = ro.get("hsqc15") or {}, ro.get("hsqc13") or {}   # shifts as features (ICV68: the 13C-HSQC was 2.6 ppm off and NOEmatch got it raw until now)
    A15 = A15 + np.array([float(o15.get("H", 0.0)), float(o15.get("N", 0.0))])
    A13 = A13 + np.array([float(o13.get("H", 0.0)), float(o13.get("CALI", o13.get("C", 0.0)))])
    Hn, Nn = A15[:, 0], A15[:, 1]
    kind15 = np.zeros(len(A15), int)
    for a in range(len(A15)):
        for b in range(len(A15)):
            if a != b and abs(Nn[a] - Nn[b]) < 0.15 and 0.35 < abs(Hn[a] - Hn[b]) < 1.3 and 106 < Nn[a] < 116 and 6.4 < Hn[a] < 7.9:
                kind15[a] = 1
        if Nn[a] > 125 and Hn[a] > 9.6:
            kind15[a] = 1
    r15 = np.c_[kind15, Nn, Hn]
    r13 = np.c_[np.full(len(A13), 2), A13[:, 1], A13[:, 0]]
    info = dict(roots15=len(r15), nh2_indole=int(kind15.sum()), roots13=len(r13), nodes=len(nodes), template=os.path.basename(tmpl), noesy=[], root_offsets=ro)
    L = []                                                     # the NOESY lists, calibrated against all roots
    for kind, dirs in (("15N", C.get("noesy15") or []), ("13C", C.get("noesy13") or [])):
        for dd in dirs:
            B, J = read_peaks(dd, True)
            B = B[:, order_cols(B, 60.0 if kind == "15N" else 9.0)]
            rr, tol, xr = (r15, TOL15, 1.0) if kind == "15N" else (r13, TOL13, 4.0)
            f, dX, dH = coarse(None, B[:, 1], B[:, 0], rr[:, 1], rr[:, 2], tol, xr=xr)
            L.append((kind, dd, np.c_[B[:, 1] - dX, B[:, 0] - dH, B[:, 2] - dH, J], f, dX, dH))
            info["noesy"].append(dict(dir=dd, kind=kind, peaks=len(B), match=round(float(f), 3), offset_heavy=round(float(dX), 3), offset_H=round(float(dH), 4)))
    rf = C.get("root_filter") or "none"                        # roots without NOESY support compete in the one-to-one decoding but carry no NOE information
    if rf != "none":
        def support(rr, kind):
            dg = np.zeros(len(rr), bool); nc = np.zeros(len(rr), int)
            for k_, dd, n_, f, dX, dH in L:
                if k_ != kind:
                    continue
                for i, (_, X, Hh) in enumerate(rr):
                    on = (np.abs(n_[:, 0] - X) <= 0.3) & (np.abs(n_[:, 1] - Hh) <= 0.03)
                    dg[i] |= bool(np.any(on & (np.abs(n_[:, 2] - Hh) <= 0.04)))
                    nc[i] += int(np.sum(on & (np.abs(n_[:, 2] - Hh) > 0.04)))
            return dg, nc
        parts = set(rf.split("+"))
        k15, k13 = np.ones(len(r15), bool), np.ones(len(r13), bool)
        if parts & {"noesy", "noesy_h"}:
            d15, c15 = support(r15, "15N")
            d13, c13 = support(r13, "13C")
            k15 &= d15 | (c15 >= 1) | (r15[:, 0] == 1)
            k13 &= d13 | (c13 >= 2)
        if "noesy_h" in parts:
            hp = np.array([np.mean(I13 <= x) for x in I13]) if np.isfinite(I13).all() else np.ones(len(r13))
            k13 &= hp >= 0.1
        if "ridge15" in parts and np.isfinite(I15).all():         # the same along 15N (the NH2 pairs are kept)
            aI = np.abs(I15)
            for i in range(len(r15)):
                if r15[i, 0] == 0 and np.any((np.abs(r15[:, 2] - r15[i, 2]) <= 0.01) & (np.abs(r15[:, 1] - r15[i, 1]) > 0.5) & (np.abs(r15[:, 1] - r15[i, 1]) <= 10.0) & (aI >= 5 * aI[i])):
                    k15[i] = False
        if "ridge" in parts and len(I13) and np.isfinite(I13).all():            # t1 noise / sidelobe of a strong peak along 13C: the same 1H (0.01 ppm) as a >= 5x stronger root, 13C 0.4-6 ppm away
            aI = np.abs(I13)
            for i in range(len(r13)):
                if np.any((np.abs(r13[:, 2] - r13[i, 2]) <= 0.01) & (np.abs(r13[:, 1] - r13[i, 1]) > 0.4) & (np.abs(r13[:, 1] - r13[i, 1]) <= 6.0) & (aI >= 5 * aI[i])):
                    k13[i] = False
        info["root_filter"] = dict(mode=rf, roots15_kept=int(k15.sum()), roots15_left_out=int((~k15).sum()), roots13_kept=int(k13.sum()), roots13_left_out=int((~k13).sum()))
        r15, r13 = r15[k15], r13[k13]
        kind15 = kind15[k15]
        info.update(roots15=len(r15), nh2_indole=int(kind15.sum()), roots13=len(r13))
    S15, S13 = [], []
    for k_, dd, n_, f, dX, dH in L:
        if k_ == "15N":
            S15.append(strips_real(r15[:, 1:], n_, TOL15))
        else:
            s_ = strips_real(r13[:, 1:], n_, TOL13)
            if len(s_):
                s_[:, 0] += len(r15)
            S13.append(s_)
    if not S15 and not S13:
        raise ValueError("no NOESY peak list")
    strips = np.concatenate([x for x in S15 + S13 if len(x)] or [np.zeros((0, 4), np.float32)]).astype(np.float32)
    info.update(strips15=int(sum(len(x) for x in S15)), strips13=int(sum(len(x) for x in S13)))
    roots = np.concatenate([r15, r13]).astype(np.float32)
    inv = {v: k for k, v in key.items()}
    np.savez_compressed(os.path.join(out, "case.npz"), roots=roots, labels=np.full(len(roots), -1, np.int32), strips=strips, nodes=nodes, pos=pos, seq=seq,
                        node_key=np.array(["%d:%s" % inv[k] for k in range(len(nodes))]), node_par=np.array(par), info=json.dumps(info))
    names = {}
    for (s, nm), n in key.items():
        r = res[nodes[n][6]]
        if nm.startswith("M"):
            hv = {b.name for b in r if b.element.name != "H"}
            names["%d:%s" % (s, nm)] = sorted(a.name for a in r if a.element.name == "H" and a.name[1:].startswith(nm[2:]) and len(a.name) == len(nm) and parent_of(r.name, a.name, hv) == nm[1:])
        else:
            names["%d:%s" % (s, nm)] = [nm]
    json.dump(dict(names=names, resname={str(s0 + 1): r.name for s0, r in zip(keep, res)}), open(os.path.join(out, "node_names.json"), "w"))
    json.dump(info, open(os.path.join(out, "prep.json"), "w"), indent=1)
    return info
