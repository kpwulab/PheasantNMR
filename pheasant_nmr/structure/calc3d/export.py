"""The NOE restraint tables of a calculation in three formats: NEF, CYANA (.upl) and XPLOR-NIH (.tbl). numpy-free, text only.

Every restraint is a pair of proton groups (a methyl, a CH2, a single proton) with an upper bound valid for the r^-6 sum over all proton pairs of the two groups, which is what the
calculation restrains. The formats express this as follows:
  NEF        one row per restraint, a group as ``stem%`` (``HB%``, ``HG1%``); lower limit 1.8 A, upper limit of the class, target value in the middle.
  CYANA      an ambiguous restraint over all proton pairs: the first line has the upper limit, the following lines of the same restraint have the limit 0.00 (CYANA sums r^-6 over
             the assignments); no pseudoatoms and no pseudoatom correction.
  XPLOR-NIH  ``assign (group 1) (group 2) d dminus dplus`` with d = the upper limit, dminus = upper - lower, dplus = 0; a group is one selection with a wildcard (``name HB*``);
             the amide proton is written ``(name HN or name H)`` so both nomenclatures work; the file starts with the averaging statement (SUM).
Atom names are those of the template prepared for the calculation (PDB v3 / IUPAC: amide ``H``, ``HB2`` / ``HB3``).
"""
from __future__ import annotations

import os
import uuid
from typing import Callable, Dict, List, Optional, Tuple

THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")
STD = dict(HID="HIS", HIE="HIS", HIP="HIS", HSD="HIS", HSE="HIS", HSP="HIS", CYX="CYS", CYM="CYS", ASH="ASP", GLH="GLU", LYN="LYS")
Atom = Tuple[int, str, str]                         # residue number, residue name, atom name


def _prefix(names: List[str]) -> str:
    p = os.path.commonprefix(names)
    return p


def _by_residue(group: List[Atom]) -> List[Tuple[int, str, List[str]]]:
    """the atoms of a group by residue, in their order: a group of an ambiguous restraint (overlapping strips) can hold protons of several residues (they were all
    written with the residue of the first atom)"""
    out: List[Tuple[int, str, List[str]]] = []
    for r, rn, an in group:
        if out and out[-1][0] == r:
            out[-1][2].append(an)
        else:
            hit = [x for x in out if x[0] == r]
            if hit:
                hit[0][2].append(an)
            else:
                out.append((r, rn, [an]))
    return out


def _nef_atom(group: List[Atom]) -> List[Tuple[int, str, str]]:
    """[(residue, residue name, NEF atom name)]: per residue one ``stem%`` for a methyl / CH2 group (HB%, HG1%), else the atoms one by one"""
    out = []
    for r, rn, names in _by_residue(group):
        p = _prefix(names)
        if len(names) == 1:
            out.append((r, rn, names[0]))
        elif len(p) >= 2:
            out.append((r, rn, p + "%"))
        else:
            out += [(r, rn, n) for n in names]
    return out


CH2 = dict(GLY=("HA",), ARG=("HB", "HG", "HD"), ASN=("HB",), ASP=("HB",), CYS=("HB",), GLN=("HB", "HG"), GLU=("HB", "HG"), HIS=("HB",), LEU=("HB",), LYS=("HB", "HG", "HD", "HE"),
           MET=("HB", "HG"), PHE=("HB",), PRO=("HB", "HG", "HD"), SER=("HB",), TRP=("HB",), TYR=("HB",), ILE=("HG1",))


def xplor_name(resname: str, name: str) -> str:
    """the Xplor-NIH topology name of an IUPAC proton name (protein-1.0 ... 4.0.top): the CH2 protons are X1 / X2 there, IUPAC X3 / X2 (Gly HA3 -> HA1,
    Lys HB3 -> HB1, Ile HG13 -> HG11); every other name is the same (methyl protons HB1-3 of Ala etc. are not CH2)"""
    for base in CH2.get(resname, ()):
        if name == base + "3":
            return base + "1"
    return name


def _xplor_sel(group: List[Atom]) -> str:
    parts = []
    for res, rn, names in _by_residue(group):
        if len(names) == 1:
            n = names[0]
            parts.append("(resid %d and (name HN or name H))" % res if n == "H" else "(resid %d and name %s)" % (res, xplor_name(rn, n)))
            continue
        p = _prefix(names)
        parts.append("(resid %d and name %s*)" % (res, p) if len(p) >= 2 else "(resid %d and (%s))" % (res, " or ".join("name " + xplor_name(rn, n) for n in names)))
    return parts[0] if len(parts) == 1 else "(" + " or ".join(parts) + ")"


def _std(name: str) -> str:
    return STD.get(name, name)


def groups_of(R, atom_of: Callable[[int], Atom]):
    """[(id, group A atoms, group B atoms, lower, upper)] from restraint objects (``.id .a .b .lower .upper``)."""
    out = []
    for r in R:
        A = [(lambda t: (t[0], _std(t[1]), t[2]))(atom_of(i)) for i in r.a]
        B = [(lambda t: (t[0], _std(t[1]), t[2]))(atom_of(i)) for i in r.b]
        out.append((r.id, A, B, float(r.lower), float(r.upper)))
    return out


def _nef_head(seq: str, first: int, title: str, chain: str = "A") -> List[str]:
    from ... import star
    from ... import __version__
    import time
    out = ["data_nef_%s" % "".join(c if c.isalnum() else "_" for c in title.lower())[:40], ""]
    out += ["save_nef_nmr_meta_data"] + star.tag_lines("_nef_nmr_meta_data.", dict(sf_category="nef_nmr_meta_data", sf_framecode="nef_nmr_meta_data", format_name="nmr_exchange_format", format_version="1.1",
                                                                                program_name="PheasantNMR", program_version=__version__, creation_date=time.strftime("%Y-%m-%dT%H:%M:%S"), uuid=str(uuid.uuid4()))) + ["save_", ""]
    out += ["save_nef_molecular_system"] + star.tag_lines("_nef_molecular_system.", dict(sf_category="nef_molecular_system", sf_framecode="nef_molecular_system"))
    sq = []
    for i, a in enumerate(seq):
        sq.append([i + 1, chain, str(first + i), THREE.get(a, "UNK"), "single" if len(seq) == 1 else "start" if i == 0 else "end" if i == len(seq) - 1 else "middle", None, None])
    out += star.loop_lines("_nef_sequence.", ["index", "chain_code", "sequence_code", "residue_name", "linking", "residue_variant", "cis_peptide"], sq) + ["save_", ""]
    return out


def _nef_distance_frame(rows, name: str, origin: str, chain: str = "A") -> List[str]:
    from ... import star
    out = ["save_nef_distance_restraint_list_%s" % name] + star.tag_lines("_nef_distance_restraint_list.", dict(sf_category="nef_distance_restraint_list", sf_framecode="nef_distance_restraint_list_%s" % name,
                                                                                                         potential_type="square-well-parabolic", restraint_origin=origin))
    lines, k = [], 0
    for n, (rid, A, B, lo, up) in enumerate(rows, 1):
        for ra, rna, a in _nef_atom(A):
            for rb, rnb, b in _nef_atom(B):
                k += 1
                lines.append([k, n, None, chain, str(ra), rna, a, chain, str(rb), rnb, b, 1.0, round((lo + up) / 2, 2), None, None, round(lo, 2), round(up, 2), None])
    out += star.loop_lines("_nef_distance_restraint.", ["index", "restraint_id", "restraint_combination_id", "chain_code_1", "sequence_code_1", "residue_name_1", "atom_name_1", "chain_code_2", "sequence_code_2",
                                                         "residue_name_2", "atom_name_2", "weight", "target_value", "target_value_uncertainty", "lower_linear_limit", "lower_limit", "upper_limit",
                                                         "upper_linear_limit"], lines) + ["save_", ""]
    return out


def _nef_dihedral_frame(tor, chain: str = "A") -> List[str]:
    """``tor``: [(name PHI / PSI, [4 x (residue, residue name, atom name)], target, half width)]; the limits are target -+ half width in degrees."""
    from ... import star
    out = ["save_nef_dihedral_restraint_list_final"] + star.tag_lines("_nef_dihedral_restraint_list.", dict(sf_category="nef_dihedral_restraint_list", sf_framecode="nef_dihedral_restraint_list_final",
                                                                                                         potential_type="square-well-parabolic", restraint_origin="dihedral"))
    lines = []
    for k, (nm, at, c, w) in enumerate(tor, 1):
        row = [k, k, None]
        for r, rn, an in at:
            row += [chain, str(r), rn, an]
        lines.append(row + [1.0, round(c, 1), round(w, 1), None, round(c - w, 1), round(c + w, 1), None, nm])
    cols = ["index", "restraint_id", "restraint_combination_id"] + sum([["chain_code_%d" % i, "sequence_code_%d" % i, "residue_name_%d" % i, "atom_name_%d" % i] for i in range(1, 5)], []) + \
           ["weight", "target_value", "target_value_uncertainty", "lower_linear_limit", "lower_limit", "upper_limit", "upper_linear_limit", "name"]
    out += star.loop_lines("_nef_dihedral_restraint.", cols, lines) + ["save_", ""]
    return out


def write_nef(rows, seq: str, first: int, title: str, chain: str = "A") -> str:
    return "\n".join(_nef_head(seq, first, title, chain) + _nef_distance_frame(rows, "noe", "noe", chain)) + "\n"


def write_nef_final(noe_rows, hb_rows, tor, seq: str, first: int, title: str, chain: str = "A") -> str:
    """One NEF file with the three lists of the final calculation: the NOEs, the H-bonds (distance restraints, origin hbond) and the dihedral angles."""
    return "\n".join(_nef_head(seq, first, title, chain) + _nef_distance_frame(noe_rows, "noe", "noe", chain) + _nef_distance_frame(hb_rows, "hbond", "hbond", chain) + _nef_dihedral_frame(tor, chain)) + "\n"


def write_cyana(rows, title: str = "") -> str:
    out = ["# NOE upper limits of Pheasant NMR (%s). Every restraint is one ambiguous restraint over all proton pairs of its two groups: the first line has the upper limit," % title,
           "# the following lines of the same restraint have the limit 0.00 (the sum of r^-6 over the assignments, no pseudoatoms and no pseudoatom correction). The lower limit is 1.8 A for all (lower limits: not written)."]
    for rid, A, B, lo, up in rows:
        first = True
        for a in A:
            for b in B:
                out.append("%4d %-3s %-4s %4d %-3s %-4s %7.2f" % (a[0], a[1], a[2], b[0], b[1], b[2], up if first else 0.0))
                first = False
    return "\n".join(out) + "\n"


def write_xplor(rows, title: str = "") -> str:
    out = ["! NOE restraints of Pheasant NMR (%s)" % title,
           "! The upper limit (d + dplus) is valid for the r^-6 SUM over all proton pairs of the two selections; a selection with several protons is one group (methyl, CH2). The lower limit is d - dminus = 1.8 A.",
           "! Use before the restraints (classic syntax):   noe  class noe  averaging noe sum  end  end      (python: noePot with aveType 'sum'). Atom names: HN or H for the amide proton, wildcards for groups,",
           "! the Xplor-NIH topology names of the CH2 protons (X1 / X2 for IUPAC X3 / X2: Gly HA1, Lys HB1, Ile HG11 = IUPAC HA3, HB3, HG13; not stereospecific).",
           "! The restraints go in:   noe  class noe  ... assign lines ...  end", ""]
    for rid, A, B, lo, up in rows:
        out.append("assign %s %s %.2f %.2f %.2f" % (_xplor_sel(A), _xplor_sel(B), up, up - lo, 0.0))
    return "\n".join(out) + "\n"


def write_all(outdir: str, name: str, R, atom_of: Callable[[int], Atom], seq: str, first: int, title: str = "") -> List[str]:
    """Write ``<name>.nef`` ``<name>.upl`` ``<name>.tbl`` into ``outdir`` for the restraint objects ``R``; returns the file names."""
    os.makedirs(outdir, exist_ok=True)
    rows = groups_of(R, atom_of)
    files = {name + ".nef": write_nef(rows, seq, first, title or name), name + ".upl": write_cyana(rows, title or name), name + ".tbl": write_xplor(rows, title or name)}
    for fn, txt in files.items():
        with open(os.path.join(outdir, fn), "w") as fh:
            fh.write(txt)
    return sorted(files)


# ---- the other restraints of the final calculation: H-bonds (distance restraints) and phi / psi windows
def hbond_rows(pairs, resname: Dict[int, str]):
    """``pairs``: [[residue of the C=O, residue of the N-H]]; two distance restraints each: H ... O 1.7 - 2.4 A and N ... O 2.6 - 3.4 A."""
    rows = []
    for a, b in pairs:
        if a in resname and b in resname:
            ra, rb = _std(resname[a]), _std(resname[b])
            rows.append(("hb%d_%d_H" % (a, b), [(b, rb, "H")], [(a, ra, "O")], 1.7, 2.4))
            rows.append(("hb%d_%d_N" % (a, b), [(b, rb, "N")], [(a, ra, "O")], 2.6, 3.4))
    return rows


def torsion_rows(tors, resname: Dict[int, str]):
    """``tors``: [dict(res, phi, psi, W)] -> [(name, 4 atoms, target, half width)]: phi = C(i-1) N CA C, psi = N CA C N(i+1) (the atoms of the NEF dictionary's example)."""
    out = []
    for t in tors:
        r = t["res"]
        if r not in resname:
            continue
        n = _std(resname[r])
        W = lambda k: float(t.get("W" + k, t.get("W")))                   # given restraints may have phi or psi alone and a width per angle
        if r - 1 in resname and "phi" in t:                               # (alternative ranges: the first one is written; the files hold one window per angle)
            out.append(("PHI", [(r - 1, _std(resname[r - 1]), "C"), (r, n, "N"), (r, n, "CA"), (r, n, "C")], float(t["phi"]), W("phi")))
        if r + 1 in resname and "psi" in t:
            out.append(("PSI", [(r, n, "N"), (r, n, "CA"), (r, n, "C"), (r + 1, _std(resname[r + 1]), "N")], float(t["psi"]), W("psi")))
    return out


def write_cyana_aco(tor, title: str = "") -> str:
    """CYANA torsion angle restraints: ``residue name angle lower upper`` in degrees, lower < upper < lower + 360 (may pass +-180)."""
    out = ["# phi / psi windows of Pheasant NMR (%s): the angle of the template or of CNNShift +- the width of the window (degrees)" % title]
    for nm, at, c, w in tor:
        r, rn, an = at[1] if nm == "PHI" else at[1]
        out.append("%4d %-3s %-4s %8.1f %8.1f" % (r, rn, nm, c - w, c + w))
    return "\n".join(out) + "\n"


def write_xplor_dihedral(tor, title: str = "", k: float = 200.0) -> str:
    out = ["! phi / psi windows of Pheasant NMR (%s): assign (4 atoms) C target range exponent; target = the angle of the template or of CNNShift, range = the half width of the window (degrees)," % title,
           "! C = %g kcal mol-1 rad-2 (scale it with the SCALe statement), exponent 2. Phi: C(i-1) N CA C, psi: N CA C N(i+1)." % k, "", "restraints dihedral", "  nassign=%d" % max(400, len(tor) + 10), "  scale=1.0"]
    for nm, at, c, w in tor:
        sel = " ".join("(resid %d and name %s)" % (r, an) for r, rn, an in at)
        out.append("  assign %s %g %.1f %.1f 2" % (sel, k, c, w))
    out.append("end")
    return "\n".join(out) + "\n"


def write_cyana_lol(rows, title: str = "") -> str:
    """CYANA lower distance limits (``.lol``), one line per restraint (the first atom pair of each)"""
    out = ["# lower distance limits of Pheasant NMR (%s)" % title]
    for rid, A, B, lo, up in rows:
        a, b = A[0], B[0]
        out.append("%4d %-3s %-4s %4d %-3s %-4s %7.2f" % (a[0], a[1], a[2], b[0], b[1], b[2], lo))
    return "\n".join(out) + "\n"


def write_cyana_bundle(outdir: str, seq: str, first: int, noe, hbr, tor, title: str = "") -> List[str]:
    """``restraints/cyana/``: a CYANA input folder from the final restraints - the sequence,
    the NOE + H-bond upper limits, the H-bond lower limits, the phi / psi windows, init.cya and CALC.cyana (simulated annealing from random structures, restraints only).
    NOT tested with CYANA (no licence here)."""
    d = os.path.join(outdir, "cyana")
    os.makedirs(d, exist_ok=True)
    three = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR",
                 W="TRP", Y="TYR", V="VAL")
    last = first + len(seq) - 1
    files = {
        "pheasant.seq": "".join("%-4s %d\n" % (three.get(a, "UNK"), first + i) for i, a in enumerate(seq)),
        "final.upl": write_cyana(noe, title + ", NOEs") + "".join(l + "\n" for l in write_cyana(hbr, title + ", backbone H-bonds").splitlines()),
        "hbond.lol": write_cyana_lol(hbr, title + ", backbone H-bonds"),
        "torsion.aco": write_cyana_aco(tor, title),
        "init.cya": "# CYANA initialisation (Pheasant NMR, %s)\nname      := pheasant\nrmsdrange := %d..%d\ncyanalib\nread seq $name.seq\n" % (title, first + 3, last - 3),
        "CALC.cyana": ("# CYANA structure calculation from the Pheasant NMR restraints (%s): 100 structures from random starts, the 20 with the lowest target function kept.\n"
                       "# Not tested with CYANA: please tell the Pheasant developers whether it runs.\n"
                       "read upl final.upl\nread lol hbond.lol\nread aco torsion.aco\nseed := 434726\ncalc_all 100 steps=10000\noverview pheasant.ovw structures=20 pdb\n") % title,
        "README.txt": ("CYANA input written by Pheasant NMR from the final restraints of the run (%s).\n"
                       "  pheasant.seq   the sequence (residue numbers of the assignment)\n"
                       "  final.upl      NOE upper limits (an ambiguous restraint: the first line has the limit, the following lines 0.00 = the other assignments; r^-6 sum),\n"
                       "                 then the backbone H-bonds (H...O 2.4 A, N...O 3.4 A)\n"
                       "  hbond.lol      H-bond lower limits (1.7 / 2.6 A)\n"
                       "  torsion.aco    phi / psi windows (degrees)\n"
                       "  init.cya, CALC.cyana   run 'cyana CALC' in this folder\n"
                       "Atom names: IUPAC (H for the amide proton, HB2 / HB3, methyl protons one by one); no pseudoatoms and no pseudoatom correction.\n"
                       "NOT TESTED with CYANA: please report whether it works.\n") % title}
    for fn, txt in files.items():
        with open(os.path.join(d, fn), "w") as fh:
            fh.write(txt)
    return ["cyana/" + f for f in sorted(files)]


def write_final(outdir: str, R, atom_of, seq: str, first: int, resname: Dict[int, str], hb: dict, tors, title: str = "") -> List[str]:
    """The restraints of the final calculation next to the NOE tables: ``final_restraints.nef`` (NOEs, H-bonds, dihedral angles), ``hbond.upl`` / ``hbond.tbl``, ``torsion.aco`` / ``torsion.tbl``."""
    os.makedirs(outdir, exist_ok=True)
    noe, hbr, tor = groups_of(R, atom_of), hbond_rows(hb["accepted"], resname), torsion_rows(tors, resname)
    files = {"final_restraints.nef": write_nef_final(noe, hbr, tor, seq, first, title), "hbond.upl": write_cyana(hbr, title + ", backbone H-bonds"), "hbond.tbl": write_xplor(hbr, title + ", backbone H-bonds"),
             "torsion.aco": write_cyana_aco(tor, title), "torsion.tbl": write_xplor_dihedral(tor, title)}
    for fn, txt in files.items():
        with open(os.path.join(outdir, fn), "w") as fh:
            fh.write(txt)
    return sorted(files) + write_cyana_bundle(outdir, seq, first, noe, hbr, tor, title)


# ---- repair of the NOE files of runs made before (a group with protons of several residues got the residue of its first atom in NEF / XPLOR; CYANA was right)
def rows_from_upl(text: str):
    """The NOE restraints of a CYANA upper-limit file written by ``write_cyana``: a restraint is the line with the limit and the lines after it with 0.00; every atom has its own residue.
    Returns rows as ``groups_of`` makes them (id, atoms A, atoms B, 1.8, upper)."""
    rows = []
    for ln in text.splitlines():
        p = ln.split()
        if not p or ln.startswith("#") or len(p) < 7:
            continue
        a, b, lim = (int(p[0]), p[1], p[2]), (int(p[3]), p[4], p[5]), float(p[6])
        if lim > 0 or not rows:
            rows.append([len(rows) + 1, [], [], 1.8, lim])
        r = rows[-1]
        if a not in r[1]:
            r[1].append(a)
        if b not in r[2]:
            r[2].append(b)
    return [tuple(r) for r in rows]


def replace_noe_frame(nef_text: str, rows, name: str = "noe") -> Optional[str]:
    """``nef_text`` with its distance list ``name`` written again from ``rows``; None when the list is not there or the number of restraints differs (the rows are not the same restraints)."""
    lines = nef_text.splitlines()
    head = "save_nef_distance_restraint_list_%s" % name
    if head not in lines:
        return None
    i = lines.index(head)
    j = next(k for k in range(i + 1, len(lines)) if lines[k].strip() == "save_")
    old = {ln.split()[1] for ln in lines[i:j] if len(ln.split()) >= 17 and ln.split()[0].isdigit()}
    if len(old) != len(rows):
        return None
    return "\n".join(lines[:i] + _nef_distance_frame(rows, name, name)[:-1] + lines[j + 1:]) + "\n"


def repair_run(run_dir: str, backup: str = "before-fix-20261120") -> Dict[str, str]:
    """Write the NOE files of a run again from its CYANA files: ``noe_screen`` / ``noe_clean`` .nef and .tbl, and the NOE list of ``final_restraints.nef`` (from ``noe_clean.upl``). The files
    that change are copied to ``restraints/<backup>/`` first. Returns {file: what happened}."""
    import shutil
    d = os.path.join(run_dir, "restraints")
    out: Dict[str, str] = {}
    if not os.path.isdir(d):
        return out
    new: Dict[str, str] = {}
    for stem in ("noe_screen", "noe_clean"):
        fu = os.path.join(d, stem + ".upl")
        if not os.path.isfile(fu):
            continue
        rows = rows_from_upl(open(fu).read())
        fn = os.path.join(d, stem + ".nef")
        if os.path.isfile(fn):
            t = replace_noe_frame(open(fn).read(), rows)
            if t is None:
                out[stem + ".nef"] = "not changed: its restraints do not match %s.upl" % stem
            else:
                new[stem + ".nef"] = t
        ft = os.path.join(d, stem + ".tbl")
        if os.path.isfile(ft):
            first = open(ft).readline()
            title = first[first.find("(") + 1:first.rfind(")")] if "(" in first else stem
            new[stem + ".tbl"] = write_xplor(rows, title)
        if stem == "noe_clean" and os.path.isfile(os.path.join(d, "final_restraints.nef")):
            t = replace_noe_frame(open(os.path.join(d, "final_restraints.nef")).read(), rows)
            if t is None:
                out["final_restraints.nef"] = "not changed: its NOE list does not match noe_clean.upl"
            else:
                new["final_restraints.nef"] = t
    for fn, t in new.items():
        p = os.path.join(d, fn)
        old = open(p).read()
        if _norm(old) == _norm(t):
            out[fn] = "already right"
            continue
        os.makedirs(os.path.join(d, backup), exist_ok=True)
        bk = os.path.join(d, backup, fn)
        if not os.path.exists(bk):
            shutil.copy2(p, bk)
        with open(p, "w") as fh:
            fh.write(t)
        out[fn] = "written again (the old file is in restraints/%s/)" % backup
    return out


def _norm(t: str) -> str:
    """a NEF / XPLOR text without the lines that change at every writing (creation date, uuid)"""
    return "\n".join(ln for ln in t.splitlines() if "creation_date" not in ln and ".uuid" not in ln)


if __name__ == "__main__":                       # python -m pheasant_nmr.structure.calc3d.export RUN_DIR [RUN_DIR ...]: repair the NOE files of older runs
    import sys
    for rd in sys.argv[1:]:
        print(rd)
        for f, what in repair_run(rd).items():
            print("  %-22s %s" % (f, what))
