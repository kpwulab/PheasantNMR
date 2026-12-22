"""What the Pheasant NMR server does for *Structure > Structure to chemical shift* (S2CS): read a structure (PDB or mmCIF, heavy atoms only), say which chains it has, predict the chemical shifts of the
backbone and (if asked) the side-chain atoms of one chain with the S2CS ensemble (numpy only, a few seconds on a laptop CPU) with a sigma for every value, add the secondary structure (DSSP rules)
and the phi / psi of the model, keep the result in the project and write the tables (CSV and NEF). No HTTP here (``phaser.py`` only dispatches), so it can be tested without a server.

The user chooses everything: the structure, what kind it is (crystal, a predicted model such as AlphaFold / Boltz, an NMR model: the network was trained on all three and uses it), the chain (asked
when the file has more than one), all atoms or the backbone only. Only the NAMES of the inputs are stored with a result, never their contents; the result is ``<project>/PheasantNMR/structure/s2cs.json``.
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
import uuid

import numpy as np

from .. import userdirs
from . import dssp, ramaref
from .cnnshift import bundle as _bundle, pdbio
from .s2cs.atoms import PREDICTED_ATOMS
from .s2cs.numpy_infer import THREE, NumpyEnsemble

SOURCES = {"crystal": "crystal (X-ray / cryo-EM)", "boltz": "predicted model (AlphaFold, Boltz, ...)", "nmr": "NMR model"}
CYS_MODES = ("unknown", "structure", "reduced", "oxidised")        # the oxidation state of the Cys: not told / oxidised when bonded in the structure / all reduced / all oxidised
BACKBONE = ["H", "HA", "N", "C", "CA", "CB"]
RESULT_NAME = os.path.join("structure", "s2cs.json")
MAX_RESIDUES = 1500                                                                      # the memory of a laptop: the ring-current and graph tensors grow with the square of the length
_CACHE: dict = {}


# ------------------------------------------------------------------------------------------------------------------------------ the model
def search_dirs():
    out = []
    if userdirs.env("PHEASANT_S2CS_MODEL"):
        out.append(os.path.dirname(os.path.expanduser(userdirs.env("PHEASANT_S2CS_MODEL"))))
    out += _bundle.search_dirs()
    return out


def find_models():
    """[(name, path)] of the S2CS weight files (S2CS*.npz) found, the $PHEASANT_S2CS_MODEL file first"""
    found, seen = [], set()
    if userdirs.env("PHEASANT_S2CS_MODEL") and os.path.isfile(os.path.expanduser(userdirs.env("PHEASANT_S2CS_MODEL"))):
        p = os.path.expanduser(userdirs.env("PHEASANT_S2CS_MODEL"))
        found.append((os.path.basename(p)[:-4], p))
        seen.add(os.path.basename(p))
    for d in search_dirs():
        for p in sorted(glob.glob(os.path.join(d, "S2CS*.npz")), key=os.path.getmtime, reverse=True):
            if os.path.basename(p) not in seen:
                found.append((os.path.basename(p)[:-4], p))
                seen.add(os.path.basename(p))
    return found


def load(name=None):
    names = dict(find_models())
    if not names:
        raise FileNotFoundError("no S2CS model file (S2CS*.npz) found; searched: " + ", ".join(search_dirs()))
    name = name or next(iter(names))
    if name not in names:
        raise ValueError("unknown model %r (available: %s)" % (name, ", ".join(names)))
    p = names[name]
    key = (p, os.path.getmtime(p))
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = NumpyEnsemble(p)
    return _CACHE[key]


def status():
    """The models for the page. No model is not an error: ``ok`` is False and ``searched`` says where it was looked for."""
    ms = []
    for name, p in find_models():
        try:
            e = load(name)
            ms.append(dict(name=name, file=p, size_mb=round(os.path.getsize(p) / 1e6, 1), kind=e.kind, n_atoms=len(e.atoms), members=len(e.members), parameters_each=e.n_params,
                           takes_ph=bool(e.members[0].cond), takes_cys_state=bool(e.members[0].rf)))
        except Exception as ex:
            ms.append(dict(name=name, file=p, error="%s: %s" % (type(ex).__name__, ex)))
    return dict(ok=bool([m for m in ms if "error" not in m]), models=ms, sources=SOURCES, cys_modes=list(CYS_MODES), searched=search_dirs(), max_residues=MAX_RESIDUES,
                install="put S2CS*.npz in ~/.pheasant/models/ or in the folder named by $PHEASANT_MODELS, or give its file in $PHEASANT_S2CS_MODEL, then reload the page")


# ------------------------------------------------------------------------------------------------------------------------------ the structure
def read_atoms(src):
    """[(chain, residue number, residue name, atom name, xyz, bfactor)] of the first model of a PDB / mmCIF file (path or text)"""
    text = pdbio._text(src)
    return pdbio._atoms_cif(text) if "_atom_site." in text else pdbio._atoms_pdb(text)


def _n_models(text):
    if "_atom_site." in text:
        lines = text.splitlines()
        tags, start = [], None
        for i, ln in enumerate(lines):
            if ln.startswith("_atom_site."):
                tags.append(ln.split()[0][len("_atom_site."):])
                start = i + 1
            elif tags and not ln.startswith("_"):
                break
        if "pdbx_PDB_model_num" not in tags or start is None:
            return 1
        k, seen = tags.index("pdbx_PDB_model_num"), set()
        for ln in lines[start:start + 400000]:
            t = ln.split()
            if len(t) > k:
                seen.add(t[k])
            if len(seen) > 1 and len(seen) > 50:
                break
        return max(1, len(seen))
    return max(1, sum(1 for ln in text.splitlines() if ln.startswith("MODEL")))


def guess_source(text, atoms, chain_atoms):
    """(source, why): a guess of the kind of structure from the header and the B-factor column; the user decides"""
    head = text[:4000].lower()
    for kw in ("alphafold", "boltz", "colabfold", "esmfold", "chai-1", "openfold", "rosettafold", "omegafold"):
        if kw in head:
            return "boltz", "the header names " + kw
    if _n_models(text) > 1:
        return "nmr", "the file has several models"
    b = np.array([a[5] for a in chain_atoms if a[3] == "CA" and np.isfinite(a[5])])
    if len(b) >= 20 and b.min() >= 0 and b.max() <= 100 and np.mean(b >= 70) >= 0.5 and np.median(b) >= 60:
        return "boltz", "the B-factors look like pLDDT (0-100, mostly high)"
    return "crystal", "default"


def inspect(src, name=""):
    """The chains of a structure file for the page: -> dict(chains=[dict(id, n_residues, first, last, gaps)], other=[names], guess, why, n_models, hydrogens, warnings)"""
    text = pdbio._text(src)
    atoms = read_atoms(text)
    if not atoms:
        raise ValueError("no ATOM records found: is this a PDB or mmCIF file with a protein?")
    by, order = {}, []
    for a in atoms:
        if str(a[2]).upper() not in THREE:
            continue
        if a[0] not in by:
            by[a[0]] = {}
            order.append(a[0])
        by[a[0]].setdefault(a[1], a[2])
    if not order:
        raise ValueError("no standard amino acid residue found in the file")
    chains = []
    for c in order:
        nums = sorted(by[c])
        chains.append(dict(id=c, n_residues=len(nums), first=nums[0], last=nums[-1], gaps=int(sum(1 for i in range(1, len(nums)) if nums[i] != nums[i - 1] + 1)),
                           sequence="".join(THREE.get(by[c][n].upper(), "X") for n in nums)))
    other = sorted({a[2] for a in atoms if str(a[2]).upper() not in THREE and str(a[2]).upper() not in ("HOH", "WAT", "DOD")})
    first = [a for a in atoms if a[0] == order[0]]
    guess, why = guess_source(text, atoms, first)
    warns = []
    if len(chains) > 1:
        warns.append("the file has %d protein chains (a complex?): choose the chain to predict" % len(chains))
    if other:
        warns.append("other molecules in the file are not used: " + ", ".join(other[:8]) + (" ..." if len(other) > 8 else ""))
    nh = sum(1 for a in atoms if str(a[3]).upper().startswith("H"))
    if nh:
        warns.append("%d hydrogen atoms of the file are not used (only heavy atoms are read)" % nh)
    return dict(name=name, chains=chains, other=other, guess=guess, why=why, n_models=_n_models(text), hydrogens=nh, warnings=warns)


# ------------------------------------------------------------------------------------------------------------------------------ the prediction
def disulfides(atoms, nums, cutoff=2.5, min_sep=4):
    """[dict(a, b, d)] residue numbers of the Cys pairs whose SG atoms are closer than ``cutoff`` A (the rule of the model's disulfide feature: at least ``min_sep`` residues apart in the chain)"""
    pos = {n: i for i, n in enumerate(nums)}
    sg = {}
    for _, num, rn, an, xyz, _b in atoms:
        if an == "SG" and str(rn).upper() == "CYS" and num in pos:
            sg.setdefault(int(num), np.asarray(xyz, float))
    ks, out = sorted(sg), []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            d = float(np.linalg.norm(sg[a] - sg[b]))
            if d < cutoff and abs(pos[a] - pos[b]) >= min_sep:
                out.append(dict(a=a, b=b, d=round(d, 2)))
    return out


def _rama_class(names, i):
    n = names[i].upper()
    if n == "GLY":
        return "glycine"
    if n == "PRO":
        return "transpro"
    if i + 1 < len(names) and names[i + 1].upper() == "PRO":
        return "prepro"
    if n in ("ILE", "VAL"):
        return "ileval"
    return "general"


def predict(structure, source="crystal", chain=None, ph=None, temp=None, model=None, atoms_mode="all", name="", cys_state=None, cys=None):
    """Shifts of every residue of one chain of ``structure`` (path or text). -> the ``result`` dict that is stored and shown (see the module doc)"""
    if source not in SOURCES:
        raise ValueError("source must be one of: " + ", ".join(SOURCES))
    if atoms_mode not in ("all", "backbone"):
        raise ValueError("atoms must be 'all' or 'backbone'")
    t0 = time.time()
    ens = load(model)
    text = pdbio._text(structure)
    info = inspect(text, name)
    ids = [c["id"] for c in info["chains"]]
    if len(ids) > 1 and not chain:
        raise ValueError("the file has %d protein chains (%s): choose the chain to predict" % (len(ids), ", ".join(ids)))
    ch = chain or ids[0]
    if ch not in ids:
        raise ValueError("chain %r not found (chains with protein: %s)" % (ch, ", ".join(ids)))
    if next(c for c in info["chains"] if c["id"] == ch)["n_residues"] > MAX_RESIDUES:
        raise ValueError("chain %s has more than %d residues: too large for this page (the memory of a laptop); choose a smaller chain or a domain" % (ch, MAX_RESIDUES))
    atoms = [a for a in read_atoms(text) if a[0] == ch and str(a[2]).upper() in THREE]
    cys = cys or "unknown"
    if cys not in CYS_MODES:
        raise ValueError("cys must be one of: " + ", ".join(CYS_MODES))
    if cys_state is None and cys != "unknown" and ens.members[0].rf:
        cys_state = {"structure": "ss"}.get(cys, cys)
    res, mu, sigma = ens.predict_atoms(atoms, source=source, ph=ph, temp=temp, chain=ch, cys_state=cys_state)
    keep = [i for i, at in enumerate(ens.atoms) if atoms_mode == "all" or at in BACKBONE]
    names = [rn for _, rn in res]
    ssb = disulfides(atoms, [int(n) for n, _ in res])
    rb = pdbio.read_backbone(text, ch)
    phipsi = {int(n): (float(p) if np.isfinite(p) else None, float(q) if np.isfinite(q) else None) for n, p, q in zip(rb["nums"], rb["phi"], rb["psi"])}
    try:
        d = dssp.assign(text, ch)
        ss3 = dict(zip(d["nums"], d["ss3"]))
        ss8 = dict(zip(d["nums"], d["dssp"]))
        ss_seg = dict(helix=dssp.segments(d["ss3"], d["nums"], "H"), strand=dssp.segments(d["ss3"], d["nums"], "E"))
    except Exception:
        ss3, ss8, ss_seg = {}, {}, dict(helix=[], strand=[])
    out, counts = [], dict(favored=0, allowed=0, outlier=0)
    for i, (num, rn) in enumerate(res):
        sh = {}
        for j in keep:
            at = ens.atoms[j]
            if not np.isfinite(mu[i, j]) or at not in PREDICTED_ATOMS.get(THREE.get(rn.upper(), "X"), ()):      # the model gives 47 numbers for every residue: only the atoms that exist
                continue
            sh[at] = [round(float(mu[i, j]), 3), round(float(sigma[i, j]), 3)]
        phi, psi = phipsi.get(int(num), (None, None))
        rama = None
        if phi is not None and psi is not None:
            cls = _rama_class(names, i)
            dn, f, a_ = ramaref.density(cls, phi, psi)
            reg = "favored" if dn >= f else ("allowed" if dn >= a_ else "outlier")
            counts[reg] += 1
            rama = dict(cls=cls, region=reg)
        out.append(dict(num=int(num), name=rn, one=THREE.get(rn.upper(), "X"), ss3=ss3.get(int(num), "L"), dssp=ss8.get(int(num), "-"), phi=None if phi is None else round(phi, 1),
                        psi=None if psi is None else round(psi, 1), rama=rama, shifts=sh))
    warns = list(info["warnings"])
    if len(ids) > 1:
        warns.insert(0, "chain %s of %d chains was predicted; the other chains are not part of the calculation (their effect on the shifts is not modelled)" % (ch, len(ids)))
        warns = [w for w in warns if not w.startswith("the file has")]
    n_gap = sum(1 for i in range(1, len(out)) if out[i]["num"] != out[i - 1]["num"] + 1)
    if n_gap:
        warns.append("%d gaps in the residue numbering (missing residues): the neighbours of a gap are predicted from the coordinates present" % n_gap)
    if ssb:
        warns.append("%d disulfide bond%s found in the structure (SG-SG below 2.5 A): %s" % (len(ssb), "s" if len(ssb) > 1 else "", ", ".join("Cys%d-Cys%d" % (b["a"], b["b"]) for b in ssb)))
    if source == "nmr" and info["n_models"] > 1:
        warns.append("the file has %d models: the first one was used" % info["n_models"])
    present = [at for j, at in enumerate(ens.atoms) if j in keep and any(at in r["shifts"] for r in out)]
    nrm = max(1, sum(counts.values()))
    return dict(model=dict(name=ens.name, kind=ens.kind, members=len(ens.members), parameters_each=ens.n_params), source=source, source_label=SOURCES[source], chain=ch, chains=ids,
                atoms_mode=atoms_mode, atoms=present, ph=ph, temp=temp, cys=cys, n_residues=len(out), first=out[0]["num"], last=out[-1]["num"], sequence="".join(r["one"] for r in out),
                residues=out, ss=ss_seg, ssbonds=ssb, rama_summary=dict(n=sum(counts.values()), **{k: v for k, v in counts.items()}, favored_pct=round(100 * counts["favored"] / nrm, 1),
                                                           outlier_pct=round(100 * counts["outlier"] / nrm, 1)),
                warnings=warns, seconds=round(time.time() - t0, 2))


# ------------------------------------------------------------------------------------------------------------------------------ the project
def result_path(project):
    from .. import paths
    return os.path.join(paths.out_dir(project), RESULT_NAME)


def run(project, body):
    """Predict and keep the run in the project (the names of the inputs, not their contents). ``body``: structure {text, name}, chain, source, atoms, ph, temp, model"""
    st = body.get("structure") or {}
    text = st.get("text")
    if not text:
        raise ValueError("no structure: load a PDB or mmCIF file")
    res = predict(text, source=body.get("source") or "crystal", chain=body.get("chain") or None, ph=body.get("ph"), temp=body.get("temp"), model=body.get("model") or None,
                  atoms_mode=body.get("atoms") or "all", name=st.get("name") or "", cys=body.get("cys") or None)
    out = dict(format="pheasant-s2cs-run", version=1, saved=time.strftime("%Y-%m-%dT%H:%M:%S"),
               inputs=dict(structure=st.get("name") or "structure", chain=res["chain"], source=res["source"], atoms=res["atoms_mode"], ph=res["ph"], temp=res["temp"], cys=res["cys"], model=res["model"]["name"]), result=res)
    if project and os.path.isdir(project):
        p = result_path(project)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(out, fh)
        os.replace(tmp, p)
    return out


def load_result(project):
    """The stored run of the project (dict) or None."""
    if not project:
        return None
    p = result_path(project)
    if not os.path.isfile(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def export(project, fmt):
    """(text, mime, filename) of the stored result: ``csv``, ``nef`` or ``poky`` (the Sparky / Poky resonance list)"""
    run_ = load_result(project)
    if run_ is None:
        raise ValueError("there is no result yet: predict first")
    res = run_["result"]
    base = "s2cs_%s_chain%s" % (re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(run_["inputs"]["structure"])[0]) or "structure", res["chain"])
    if fmt == "csv":
        return to_csv(res), "text/csv", base + ".csv"
    if fmt == "nef":
        return to_nef(res, base), "text/plain", base + ".nef"
    if fmt == "poky":
        return to_poky(res), "text/plain", base + ".list"
    raise ValueError("format: csv | nef | poky")


# ------------------------------------------------------------------------------------------------------------------------------ the tables
def to_csv(res):
    lines = ["chain,residue,resname,atom,shift_ppm,sigma_ppm"]
    for r in res["residues"]:
        for at, (v, s) in r["shifts"].items():
            lines.append("%s,%d,%s,%s,%.3f,%.3f" % (res["chain"], r["num"], r["name"], at, v, s))
    return "\n".join(lines) + "\n"


# methyl groups of the 47-atom set (the names of the data set, see s2cs/atoms.py): one value with the NEF wildcard; the other protons of a CH2 are not told apart by the model: the NEF names of a pair
# that is not stereo-specifically assigned (HBx, HBy), the same value for both
_METHYL = {"ALA": ("HB%", ("HB2", "HB3")), "LEU": ("HD2%", ("HD21", "HD22")), "MET": ("HE%", ("HE1", "HE2", "HE3")), "LYS": ("HZ%", ("HZ2", "HZ3")), "VAL": ("HG1%", ("HG12", "HG13"))}
_PAIRS = [("HB2", "HB3", "HBx", "HBy"), ("HG2", "HG3", "HGx", "HGy"), ("HG12", "HG13", "HG1x", "HG1y"), ("HD2", "HD3", "HDx", "HDy"), ("HE2", "HE3", "HEx", "HEy")]


_NUC = {"H": "1H", "N": "15N", "C": "13C"}


def poky_atoms(resname, shifts):
    """[(atom name, value, sigma)] of one residue as Sparky / Poky names them: a methyl group (and the NH3 of Lys) is one atom (Ala HB, Leu HD2, Met HE, Lys HZ, Val HG1: the values averaged), the two protons of a CH2 keep
    their names (HB2, HB3 ...; the model gives the same kind of number for both), the one HA of a Gly is HA2 and HA3 with the same value."""
    rn, out, done = resname.upper(), [], set()
    if rn in _METHYL:
        nm, members = _METHYL[rn]
        got = [shifts[a] for a in members if a in shifts]
        if got:
            out.append((nm.rstrip("%"), round(sum(g[0] for g in got) / len(got), 3), round(sum(g[1] for g in got) / len(got), 3)))
            done |= set(members)
    for at, (v, sg) in shifts.items():
        if at in done:
            continue
        if rn == "GLY" and at == "HA":
            out += [("HA2", v, sg), ("HA3", v, sg)]
        else:
            out.append((at, v, sg))
    return out


def to_poky(res):
    """The shifts as the resonance list of Sparky / Poky (the format Poky writes for a chemical shift list; ``Group Atom Nuc Shift SDev Assignments``): one line for each atom, the group is the
    one-letter residue and its number (``M1``), SDev is the sigma of the prediction, Assignments is 0 (no peak is assigned). One chain: the number is the residue number of the structure."""
    lines = ["Group   Atom  Nuc    Shift   SDev  Assignments", ""]
    for r in res["residues"]:
        grp = "%s%d" % (r["one"], r["num"])
        for at, v, sg in poky_atoms(r["name"], r["shifts"]):
            lines.append("%6s %6s %4s %8.3f %6.3f %6d" % (grp, at, _NUC.get(at[0], ""), v, sg, 0))
    return "\n".join(lines) + "\n"


def nef_atoms(resname, shifts):
    """[(NEF atom name, value, sigma)] of one residue (see the comment above); the HA of a Gly is HAx / HAy"""
    rn, out, done = resname.upper(), [], set()
    if rn in _METHYL:
        nm, members = _METHYL[rn]
        got = [shifts[a] for a in members if a in shifts]
        if got:
            out.append((nm, round(sum(g[0] for g in got) / len(got), 3), round(sum(g[1] for g in got) / len(got), 3)))
            done |= set(members)
    for a, b, x, y in _PAIRS:
        if a in shifts and b in shifts and a not in done:
            out += [(x, *shifts[a]), (y, *shifts[b])]
            done |= {a, b}
    for at, (v, s) in shifts.items():
        if at in done:
            continue
        if rn == "GLY" and at == "HA":
            out += [("HAx", v, s), ("HAy", v, s)]
        else:
            out.append((at, v, s))
    return out


def to_nef(res, name="s2cs"):
    """NEF 1.1 (NMR Exchange Format): the molecular system (sequence of the chain) and one chemical shift list"""
    try:
        from .. import __version__ as ver
    except Exception:
        ver = ""
    ch = res["chain"]
    L = ["data_" + re.sub(r"[^A-Za-z0-9_]+", "_", name), "",
         "   save_nef_nmr_meta_data", "      _nef_nmr_meta_data.sf_category      nef_nmr_meta_data", "      _nef_nmr_meta_data.sf_framecode     nef_nmr_meta_data",
         "      _nef_nmr_meta_data.format_name      nmr_exchange_format", "      _nef_nmr_meta_data.format_version   1.1", "      _nef_nmr_meta_data.program_name     Pheasant NMR",
         "      _nef_nmr_meta_data.program_version  %s" % (ver or "0.5.5"), "      _nef_nmr_meta_data.creation_date    %s" % time.strftime("%Y-%m-%dT%H:%M:%S"),
         "      _nef_nmr_meta_data.uuid             %s" % uuid.uuid4(), "      _nef_nmr_meta_data.coordinate_file_name .", "   save_", "",
         "   save_nef_molecular_system", "      _nef_molecular_system.sf_category   nef_molecular_system", "      _nef_molecular_system.sf_framecode  nef_molecular_system", "",
         "      loop_", "         _nef_sequence.index", "         _nef_sequence.chain_code", "         _nef_sequence.sequence_code", "         _nef_sequence.residue_name",
         "         _nef_sequence.linking", "         _nef_sequence.residue_variant", "         _nef_sequence.cis_peptide", ""]
    rs = res["residues"]
    for i, r in enumerate(rs):
        link = "start" if i == 0 else ("end" if i == len(rs) - 1 else "middle")
        if len(rs) == 1:
            link = "single"
        L.append("         %d %s %d %s %s . ." % (i + 1, ch, r["num"], r["name"].upper(), link))
    L += ["", "      stop_", "   save_", "",
          "   save_nef_chemical_shift_list_s2cs", "      _nef_chemical_shift_list.sf_category   nef_chemical_shift_list", "      _nef_chemical_shift_list.sf_framecode  nef_chemical_shift_list_s2cs", "",
          "      loop_", "         _nef_chemical_shift.chain_code", "         _nef_chemical_shift.sequence_code", "         _nef_chemical_shift.residue_name", "         _nef_chemical_shift.atom_name",
          "         _nef_chemical_shift.value", "         _nef_chemical_shift.value_uncertainty", "         _nef_chemical_shift.element", "         _nef_chemical_shift.isotope_number", ""]
    for r in rs:
        for an, v, s in nef_atoms(r["name"], r["shifts"]):
            el = an[0]
            L.append("         %s %d %s %s %.3f %.3f %s %d" % (ch, r["num"], r["name"].upper(), an, v, s, el, {"H": 1, "C": 13, "N": 15}.get(el, 1)))
    L += ["", "      stop_", "   save_", ""]
    return "\n".join(L)
