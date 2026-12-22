"""Restraint files for the given-restraint mode: reads the distance and dihedral
restraint lists of a NEF file or of a wwPDB / BMRB NMR-STAR file (``<pdb>_nmr-data.str``) into ``setup["given"]`` (given.py). Nothing is added or left out but what
cannot be placed: other chains (intermolecular restraints), residues outside the sequence, lists of other kinds (RDC, PRE, ...), dihedrals other than phi / psi.

Numbering: the residue numbers of the file are matched to the sequence of the setup by the residue names; the expected offset (number = first + position - 1)
is used when at least 90 % of the residues agree, else the offset with the best agreement (at least 90 %), else an error.
NEF names of non-stereospecific atoms (HBx, HGx%, HDy%) become the pair (HB%, HG%, HD%): one r^-6 sum over both, as in the deposited file's meaning."""
from __future__ import annotations

import collections
import re
from typing import Dict, List, Tuple

from ... import star

AA3 = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
       "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}
MATCH_MIN = 0.90


def _int(v):
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def _offset(pairs: List[Tuple[int, str]], seq: str, first: int) -> Tuple[int, float]:
    """``pairs``: (number in the file, residue name); returns (k, agreement) with position = number + k (1-based)."""
    pairs = sorted({(n, (r or "").upper()) for n, r in pairs if n is not None})
    if not pairs:
        raise ValueError("the restraint file has no residue numbers")

    def agree(k):
        ok = sum(1 for n, r in pairs if 1 <= n + k <= len(seq) and AA3.get(seq[n + k - 1]) == r)
        return ok / len(pairs)
    k0 = 1 - first
    a0 = agree(k0)
    if a0 >= MATCH_MIN:
        return k0, a0
    lo, hi = 1 - max(n for n, _ in pairs), len(seq) - min(n for n, _ in pairs)
    best = max(range(lo, hi + 1), key=agree) if hi >= lo else k0
    ab = agree(best)
    if ab < MATCH_MIN:
        raise ValueError("the residue names of the restraint file do not fit the sequence (%.0f %% agree with the first residue = %d, at best %.0f %% with another numbering): "
                         "check the sequence and the number of the first residue" % (100 * a0, first, 100 * ab))
    return best, ab


def _nef_atom(name: str) -> str:
    """HBx -> HB%, HGx% -> HG%, HDy% -> HD%; other names unchanged (given.Given reads %, *, #, Q, M and HN)."""
    m = re.match(r"^([A-Z]+\d*?)[xy]", name or "")
    return m.group(1) + "%" if m else (name or "")


def _dest(origin: str):
    o = (origin or "").strip("'\" ").lower()
    if "hydrogen" in o or "hbond" in o or o == "h-bond":
        return "hbond"
    if o in ("", ".", "?", "noe", "undefined", "unknown", "general distance", "distance", "noe buildup") or ("noe" in o and "not seen" not in o):
        return "noe"
    return None


def _main_chain(chains: collections.Counter, want):
    if want and want in chains:
        return want
    return chains.most_common(1)[0][0] if chains else None


def read_nef(text: str, seq: str, first: int, chain=None) -> Tuple[dict, List[str]]:
    blocks = star.parse(text)
    dfr = star.frames_of(blocks, "nef_distance_restraint_list")
    tfr = star.frames_of(blocks, "nef_dihedral_restraint_list")
    if not dfr and not tfr:
        raise ValueError("the NEF file has no distance or dihedral restraint list (nef_distance_restraint_list / nef_dihedral_restraint_list)")
    lists, chains, numres = [], collections.Counter(), []
    for f in dfr:
        lp = star.loop_of(f, "_nef_distance_restraint.")
        origin = next((v for t, v in f["tags"].items() if t.lower().endswith(".restraint_origin")), "")
        rows = star.rows_as_dicts(lp) if lp else []
        lists.append(("dist", f["name"], origin, rows))
        for r in rows:
            chains[r.get("chain_code_1")] += 1
    for f in tfr:
        lp = star.loop_of(f, "_nef_dihedral_restraint.")
        rows = star.rows_as_dicts(lp) if lp else []
        lists.append(("tors", f["name"], "dihedral", rows))
    ch = _main_chain(chains, chain)
    for kind, _, _, rows in lists:
        for r in rows:
            for i in ((1, 2) if kind == "dist" else (1, 2, 3, 4)):
                if r.get("chain_code_%d" % i) == ch:
                    numres.append((_int(r.get("sequence_code_%d" % i)), r.get("residue_name_%d" % i)))
    k, agr = _offset(numres, seq, first)
    out, bad = dict(noe=[], hbond=[], torsion=[]), collections.Counter()

    def pos(r, i):
        n = _int(r.get("sequence_code_%d" % i))
        p = None if n is None else n + k
        ok = p is not None and 1 <= p <= len(seq) and AA3.get(seq[p - 1]) == (r.get("residue_name_%d" % i) or "").upper()
        return p if ok else None
    for kind, name, origin, rows in lists:
        if kind == "dist":
            dest = _dest(origin)
            if dest is None:
                bad["distance list %s of origin %s" % (name, origin)] += len(rows)
                continue
            by = collections.OrderedDict()
            for r in rows:
                if r.get("chain_code_1") != ch or r.get("chain_code_2") != ch:
                    bad["other chain (intermolecular or another copy)"] += 1
                    continue
                p1, p2 = pos(r, 1), pos(r, 2)
                up = star.num(r.get("upper_limit"))
                if up is None:
                    t, u = star.num(r.get("target_value")), star.num(r.get("target_value_uncertainty"))
                    up = None if t is None else t + (u or 0.0)
                rid = r.get("restraint_id")
                if p1 is None or p2 is None or up is None:
                    bad["residue not in the sequence" if up is not None else "no upper limit"] += 1
                    by[rid] = None                                               # one bad member: the whole restraint is left out (its meaning would change)
                    continue
                if rid in by and by[rid] is None:
                    continue
                g = by.setdefault(rid, dict(id="%s%s-%s" % ("hb" if dest == "hbond" else "", name, rid), pairs=[], lo=star.num(r.get("lower_limit")) or 1.8, up=up, dest=dest))
                g["pairs"].append([p1, _nef_atom(r.get("atom_name_1")), p2, _nef_atom(r.get("atom_name_2"))])
                g["up"] = max(g["up"], up)
            for g in by.values():
                if g is not None:
                    out[g.pop("dest")].append(g)
        else:
            _tors_rows(rows, out, bad, lambda r, i: pos(r, i), lambda r, i: r.get("atom_name_%d" % i), lambda r: r.get("name"),
                       lambda r: (r.get("lower_limit"), r.get("upper_limit"), r.get("target_value"), r.get("target_value_uncertainty")),
                       lambda r: r.get("restraint_id"), lambda r: all(r.get("chain_code_%d" % i) == ch for i in (1, 2, 3, 4)))
    notes = ["NEF restraints: chain %s, numbering %s" % (ch, "as given" if k == 1 - first else "of the file shifted by %+d to match the sequence (first residue %d; %.0f %% of the residue names agree)" % (k - (1 - first), first, 100 * agr))]
    return out, notes + _left_out(bad)


def _tors_rows(rows, out, bad, pos, atom, nm_of, lims, rid_of, same_chain):
    by = collections.OrderedDict()
    for r in rows:
        if not same_chain(r):
            bad["dihedral of another chain"] += 1
            continue
        nm = (nm_of(r) or "").strip("'\" .?").upper()
        if not nm:
            at = tuple((atom(r, i) or "").upper() for i in (1, 2, 3, 4))
            nm = "PHI" if at == ("C", "N", "CA", "C") else "PSI" if at == ("N", "CA", "C", "N") else ""
        if nm not in ("PHI", "PSI"):
            bad["dihedral %s (only phi / psi are used)" % (nm or "?")] += 1
            continue
        res = pos(r, 3)                                                          # CA is atom 3 of phi (C N CA C) and of psi (N CA C N)
        lo, hi, t, u = (star.num(x) for x in lims(r))
        if (lo is None or hi is None) and t is not None and u:
            lo, hi = t - u, t + u
        if lo is None or hi is None or res is None:
            bad["dihedral without limits or residue not in the sequence"] += 1
            continue
        tg = by.setdefault((rid_of(r), res, nm.lower()), dict(res=res, kind=nm.lower(), ranges=[]))
        tg["ranges"].append([lo, hi])
    seen = set()
    for (_, res, kind), tg in by.items():
        if (res, kind) in seen:
            bad["second phi / psi restraint of a residue (the first is used)"] += 1
            continue
        seen.add((res, kind))
        if len(tg["ranges"]) > 4:
            bad["more than 4 alternative ranges (the 4 widest are used)"] += 1
            tg["ranges"] = sorted(tg["ranges"], key=lambda w: -((w[1] - w[0]) % 360))[:4]
        out["torsion"].append(tg)


def read_star(text: str, seq: str, first: int, chain=None) -> Tuple[dict, List[str]]:
    """wwPDB / BMRB NMR-STAR 3: general_distance_constraints (NOE and hydrogen-bond lists; rows of one ID = OR members) and torsion_angle_constraints."""
    blocks = star.parse(text)
    dfr = star.frames_of(blocks, "general_distance_constraints")
    tfr = star.frames_of(blocks, "torsion_angle_constraints")
    if not dfr and not tfr:
        raise ValueError("the NMR-STAR file has no restraint lists (general_distance_constraints / torsion_angle_constraints): the wwPDB file is <pdb>_nmr-data.str")
    dl = [(f, star.rows_as_dicts(star.loop_of(f, "_Gen_dist_constraint.") or dict(tags=[], rows=[]))) for f in dfr]
    tl = [(f, star.rows_as_dicts(star.loop_of(f, "_Torsion_angle_constraint.") or dict(tags=[], rows=[]))) for f in tfr]
    cid = lambda r, i: r.get("Auth_asym_ID_%d" % i) if not star.null(r.get("Auth_asym_ID_%d" % i)) else r.get("Entity_assembly_ID_%d" % i)
    chains = collections.Counter(cid(r, 1) for _, rows in dl for r in rows)
    ch = _main_chain(chains, chain) if chains else _main_chain(collections.Counter(cid(r, 1) for _, rows in tl for r in rows), chain)
    best = None                                                                  # the numbering column that fits the sequence best
    for col in ("Comp_index_ID", "Seq_ID", "Auth_seq_ID"):
        numres = [(_int(r.get("%s_%d" % (col, i))), r.get("Comp_ID_%d" % i)) for rows in [x[1] for x in dl] + [x[1] for x in tl] for r in rows for i in (1, 2) if cid(r, i) == ch]
        numres = [x for x in numres if x[0] is not None]
        if not numres:
            continue
        try:
            k, agr = _offset(numres, seq, 1 if col != "Auth_seq_ID" else first)
        except ValueError:
            continue
        if best is None or agr > best[2]:
            best = (col, k, agr)
        if agr >= 0.999:
            break
    if best is None:
        raise ValueError("the residue names of the restraint file do not fit the sequence: check the sequence and the number of the first residue")
    col, k, agr = best
    out, bad, kinds = dict(noe=[], hbond=[], torsion=[]), collections.Counter(), collections.Counter()

    def pos(r, i):
        n = _int(r.get("%s_%d" % (col, i)))
        p = None if n is None else n + k
        return p if p is not None and 1 <= p <= len(seq) and AA3.get(seq[p - 1]) == (r.get("Comp_ID_%d" % i) or "").upper() else None
    for f, rows in dl:
        ctype = next((v for t, v in f["tags"].items() if t.lower().endswith(".constraint_type")), "")
        dest = _dest(ctype)
        kinds[(ctype or "").strip("'\" ").lower()] += 1
        lid = next((v for t, v in f["tags"].items() if t.lower().endswith("_list.id")), f["name"])
        if dest is None:
            bad["distance list of type %s" % ctype] += len(rows)
            continue
        by = collections.OrderedDict()
        for r in rows:
            key = r.get("ID")
            if cid(r, 1) != ch or cid(r, 2) != ch:
                bad["other chain (intermolecular or another copy)"] += 1
                continue
            p1, p2 = pos(r, 1), pos(r, 2)
            up = star.num(r.get("Distance_upper_bound_val")) or star.num(r.get("Target_val"))
            if p1 is None or p2 is None or up is None:
                bad["residue not in the sequence" if up is not None else "no upper limit"] += 1
                by[key] = None
                continue
            if key in by and by[key] is None:
                continue
            g = by.setdefault(key, dict(id="%s%s-%s" % ("hb" if dest == "hbond" else "", lid, key), pairs=[], lo=star.num(r.get("Distance_lower_bound_val")) or 1.8, up=up, dest=dest))
            g["pairs"].append([p1, r.get("Atom_ID_1"), p2, r.get("Atom_ID_2")])
            g["up"] = max(g["up"], up)
        for g in by.values():
            if g is not None:
                out[g.pop("dest")].append(g)
    for f, rows in tl:
        _tors_rows(rows, out, bad, pos, lambda r, i: r.get("Atom_ID_%d" % i), lambda r: r.get("Torsion_angle_name"),
                   lambda r: (r.get("Angle_lower_bound_val"), r.get("Angle_upper_bound_val"), r.get("Angle_target_val"), None),
                   lambda r: (f["name"], r.get("ID")), lambda r: cid(r, 1) in (ch, None, ".", "?"))
    notes = ["NMR-STAR restraints: chain %s, numbering %s (%s)" % (ch, col, "as given" if k == (0 if col != "Auth_seq_ID" else 1 - first) else "of the file shifted by %+d to match the sequence, %.0f %% of the residue names agree" % (k - (0 if col != "Auth_seq_ID" else 1 - first), 100 * agr))]
    return out, notes + _left_out(bad)


def _left_out(bad: collections.Counter) -> List[str]:
    return ["left out: " + ", ".join("%s %d" % (k, v) for k, v in bad.most_common())] if bad else ["left out: none"]


def read_given(text: str, seq: str, first: int, name: str = "", chain=None) -> Tuple[dict, List[str]]:
    """``setup["given"]`` from the text of a NEF or NMR-STAR restraint file, and notes for the log (format, chain, numbering, what was left out)."""
    if not text or not text.strip():
        raise ValueError("the restraint file is empty")
    low = text[:200000].lower()
    if "_nef_distance_restraint" in low or "_nef_dihedral_restraint" in low or "nef_nmr_meta_data" in low:
        out, notes = read_nef(text, seq, first, chain)
    elif "_gen_dist_constraint" in low or "_torsion_angle_constraint" in low:
        out, notes = read_star(text, seq, first, chain)
    else:
        raise ValueError("not a NEF or NMR-STAR restraint file (no _nef_distance_restraint / _Gen_dist_constraint loop): CYANA .upl and Xplor .tbl are not read")
    if not out["noe"] and not out["hbond"]:
        raise ValueError("no distance restraint could be placed on the sequence (" + "; ".join(notes) + ")")
    out = dict(source=name or "restraint file", **out)
    notes.append("%d distance restraints (%d NOE, %d with OR members; %d H-bond), %d phi / psi" % (
        len(out["noe"]) + len(out["hbond"]), len(out["noe"]), sum(len(g["pairs"]) > 1 for g in out["noe"]), len(out["hbond"]), len(out["torsion"])))
    return out, notes
