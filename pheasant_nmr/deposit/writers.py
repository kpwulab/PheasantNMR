"""The deposition files: NMR-STAR 3.1 assigned chemical shifts, one NEF 1.1 file (molecular system, shifts, the final restraint lists) and the ensemble as mmCIF."""
from __future__ import annotations

import os
import time
from typing import Dict, List

from .. import star
from .shifts import THREE

STAR_COLS = ["ID", "Entity_assembly_ID", "Entity_ID", "Comp_index_ID", "Seq_ID", "Comp_ID", "Atom_ID", "Atom_type", "Atom_isotope_number", "Val", "Val_err", "Assign_fig_of_merit",
             "Ambiguity_code", "Ambiguity_set_ID", "Occupancy", "Resonance_ID", "Auth_entity_assembly_ID", "Auth_asym_ID", "Auth_seq_ID", "Auth_comp_ID", "Auth_atom_ID", "Details",
             "Entry_ID", "Assigned_chem_shift_list_ID"]


def nmrstar_shifts(atoms: List[Dict], first: int, title: str, details: str = "") -> str:
    """NMR-STAR 3.1 ``assigned_chemical_shifts`` save frame (BMRB). Comp_index_ID / Seq_ID count from 1 along the sequence; Auth_seq_ID is the residue number of the
    assignment (the tag keeps its own, e.g. negative, numbers). Val_err is the SD over the observations of the atom (backbone atoms seen in two or more
    spectra), else unknown ('.')."""
    from .. import __version__
    rows = []
    for k, a in enumerate(atoms, 1):
        idx = a["res"] - first + 1
        rows.append([k, 1, 1, idx, idx, a["resname"], a["atom"], a["element"], a["isotope"], a["value"], a.get("err"), None, a["amb"], None, 1.0, None, 1, "A", a["res"], a["resname"], a["atom"], None, None, 1])
    out = ["data_%s" % ("".join(c if c.isalnum() else "_" for c in title.lower())[:40] or "pheasant_shifts"), "", "save_assigned_chem_shift_list_1"]
    out += star.tag_lines("_Assigned_chem_shift_list.", dict(Sf_category="assigned_chemical_shifts", Sf_framecode="assigned_chem_shift_list_1", Entry_ID=None, ID=1,
                                                              Details=details or ("Pheasant NMR %s, %s" % (__version__, time.strftime("%Y-%m-%d")))))
    out += star.loop_lines("_Atom_chem_shift.", STAR_COLS, rows) + ["save_", ""]
    return "\n".join(out) + "\n"


def _xy_partner(name: str):
    """the x / y partner of a NEF name (HBx -> HBy, HDx% -> HDy%, HD2x -> HD2y) and the name of the pair with the x / y replaced by % (HB%, HD%, HD2%), or None"""
    import re
    m = re.fullmatch(r"(.*?)([xy])(%?)", name)
    if not m:
        return None
    other = m.group(1) + ("y" if m.group(2) == "x" else "x") + m.group(3)
    return other, m.group(1) + "%"


def _nef_shift_frame(atoms: List[Dict], chain: str = "A") -> List[str]:
    """NEF 1.1 rules (specification/v1_1/Overview_v1_1.md, sections 11-12): x / y for atoms that are not stereo-specifically assigned, the same suffix along a branch (CDx - HDx%),
    % for the protons of a methyl; a degenerate pair (x and y with the same shift) is ONE entry with % (e.g. HB%: 'it is not necessary to give the same chemical shift twice')."""
    val = {(a["res"], a["nef"]): a["value"] for a in atoms}
    rows, seen = [], set()
    for a in atoms:
        k = (a["res"], a["nef"])
        if k in seen:                                                        # the three protons of a methyl are one NEF name (HB%)
            continue
        name = a["nef"]
        xy = _xy_partner(name)
        if xy is not None and abs(val.get((a["res"], xy[0]), 1e9) - a["value"]) < 0.0005:
            seen.add((a["res"], xy[0]))
            name = xy[1]
        seen.add(k)
        rows.append([chain, str(a["res"]), a["resname"], name, a["value"], a.get("err"), a["element"], a["isotope"]])
    out = ["save_nef_chemical_shift_list_pheasant"] + star.tag_lines("_nef_chemical_shift_list.", dict(sf_category="nef_chemical_shift_list", sf_framecode="nef_chemical_shift_list_pheasant"))
    out += star.loop_lines("_nef_chemical_shift.", ["chain_code", "sequence_code", "residue_name", "atom_name", "value", "value_uncertainty", "element", "isotope_number"], rows) + ["save_", ""]
    return out


def restraint_frames(nef_text: str) -> List[str]:
    """The distance and dihedral restraint save frames of a NEF file (``restraints/final_restraints.nef`` of a run), as lines."""
    out, cur = [], None
    for ln in nef_text.splitlines():
        if cur is None and (ln.startswith("save_nef_distance_restraint_list") or ln.startswith("save_nef_dihedral_restraint_list")):
            cur = [ln]
        elif cur is not None:
            cur.append(ln)
            if ln.strip() == "save_":
                out += cur + [""]
                cur = None
    return out


def nef_combined(seq: str, first: int, title: str, atoms: List[Dict], final_restraints_text: str, chain: str = "A") -> str:
    from ..structure.calc3d.export import _nef_head
    return "\n".join(_nef_head(seq, first, title, chain) + _nef_shift_frame(atoms, chain) + restraint_frames(final_restraints_text)) + "\n"


def mmcif(pdb_text: str, seq: str, path: str, title: str = "") -> int:
    """The ensemble as mmCIF (gemmi): the entity sequence is the whole construct, author residue numbers as in the PDB file (= the numbers of the assignment). Returns the number of models."""
    import gemmi
    st = gemmi.read_pdb_string(pdb_text)
    st.setup_entities()
    for ent in st.entities:
        if ent.entity_type == gemmi.EntityType.Polymer:
            ent.full_sequence = [THREE.get(c, "UNK") for c in seq]
    try:
        gemmi.assign_label_seq_id(st, True)
    except Exception:
        pass
    if title:
        st.info["_struct.title"] = title
    doc = st.make_mmcif_document()
    doc.write_file(path)
    return len(st)
