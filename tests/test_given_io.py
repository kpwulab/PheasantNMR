"""given_io: NEF / NMR-STAR restraint files for the given-restraint mode."""
import pytest

from pheasant_nmr.structure.calc3d import given_io as G

SEQ = "MKVLA"

NEF = """data_nef_test
save_nef_nmr_meta_data
   _nef_nmr_meta_data.sf_category nef_nmr_meta_data
   _nef_nmr_meta_data.format_name nmr_exchange_format
save_
save_nef_distance_restraint_list_noe
   _nef_distance_restraint_list.sf_category nef_distance_restraint_list
   _nef_distance_restraint_list.restraint_origin noe
   loop_
      _nef_distance_restraint.index
      _nef_distance_restraint.restraint_id
      _nef_distance_restraint.chain_code_1
      _nef_distance_restraint.sequence_code_1
      _nef_distance_restraint.residue_name_1
      _nef_distance_restraint.atom_name_1
      _nef_distance_restraint.chain_code_2
      _nef_distance_restraint.sequence_code_2
      _nef_distance_restraint.residue_name_2
      _nef_distance_restraint.atom_name_2
      _nef_distance_restraint.lower_limit
      _nef_distance_restraint.upper_limit
      1 1 A 11 MET H A 12 LYS H 1.8 5.0
      2 2 A 13 VAL HGx% A 14 LEU HDy% 1.8 6.0
      3 2 A 13 VAL HA A 14 LEU HDy% 1.8 5.5
      4 3 B 13 VAL HA A 14 LEU H 1.8 5.0
   stop_
save_
save_nef_distance_restraint_list_hb
   _nef_distance_restraint_list.sf_category nef_distance_restraint_list
   _nef_distance_restraint_list.restraint_origin hbond
   loop_
      _nef_distance_restraint.index
      _nef_distance_restraint.restraint_id
      _nef_distance_restraint.chain_code_1
      _nef_distance_restraint.sequence_code_1
      _nef_distance_restraint.residue_name_1
      _nef_distance_restraint.atom_name_1
      _nef_distance_restraint.chain_code_2
      _nef_distance_restraint.sequence_code_2
      _nef_distance_restraint.residue_name_2
      _nef_distance_restraint.atom_name_2
      _nef_distance_restraint.lower_limit
      _nef_distance_restraint.upper_limit
      1 1 A 11 MET O A 15 ALA H 1.8 2.3
   stop_
save_
save_nef_dihedral_restraint_list_d
   _nef_dihedral_restraint_list.sf_category nef_dihedral_restraint_list
   loop_
      _nef_dihedral_restraint.index
      _nef_dihedral_restraint.restraint_id
      _nef_dihedral_restraint.chain_code_1
      _nef_dihedral_restraint.sequence_code_1
      _nef_dihedral_restraint.residue_name_1
      _nef_dihedral_restraint.atom_name_1
      _nef_dihedral_restraint.chain_code_2
      _nef_dihedral_restraint.sequence_code_2
      _nef_dihedral_restraint.residue_name_2
      _nef_dihedral_restraint.atom_name_2
      _nef_dihedral_restraint.chain_code_3
      _nef_dihedral_restraint.sequence_code_3
      _nef_dihedral_restraint.residue_name_3
      _nef_dihedral_restraint.atom_name_3
      _nef_dihedral_restraint.chain_code_4
      _nef_dihedral_restraint.sequence_code_4
      _nef_dihedral_restraint.residue_name_4
      _nef_dihedral_restraint.atom_name_4
      _nef_dihedral_restraint.lower_limit
      _nef_dihedral_restraint.upper_limit
      _nef_dihedral_restraint.name
      1 1 A 11 MET C A 12 LYS N A 12 LYS CA A 12 LYS C -90 -30 PHI
      2 2 A 12 LYS N A 12 LYS CA A 12 LYS C A 13 VAL N -60 0 .
      3 3 A 12 LYS N A 12 LYS CA A 12 LYS CB A 12 LYS CG -60 60 CHI1
   stop_
save_
"""

STAR = """data_test
save_dist
   _Gen_dist_constraint_list.Sf_category general_distance_constraints
   _Gen_dist_constraint_list.ID 1
   _Gen_dist_constraint_list.Constraint_type NOE
   loop_
      _Gen_dist_constraint.ID
      _Gen_dist_constraint.Entity_assembly_ID_1
      _Gen_dist_constraint.Comp_index_ID_1
      _Gen_dist_constraint.Comp_ID_1
      _Gen_dist_constraint.Atom_ID_1
      _Gen_dist_constraint.Entity_assembly_ID_2
      _Gen_dist_constraint.Comp_index_ID_2
      _Gen_dist_constraint.Comp_ID_2
      _Gen_dist_constraint.Atom_ID_2
      _Gen_dist_constraint.Distance_lower_bound_val
      _Gen_dist_constraint.Distance_upper_bound_val
      1 1 1 MET H 1 2 LYS H 1.8 5.0
      2 1 3 VAL MG1 1 4 LEU QD 1.8 6.0
      2 1 3 VAL MG2 1 4 LEU QD 1.8 6.0
   stop_
save_
"""


def test_nef_renumbered_or_groups_xy_chains_dihedrals():
    g, notes = G.read_given(NEF, SEQ, 1, "t.nef")          # the file numbers from 11: the offset is found from the residue names
    assert "shifted by -10" in notes[0]
    assert [x["id"] for x in g["noe"]] == ["nef_distance_restraint_list_noe-1", "nef_distance_restraint_list_noe-2"]
    amb = g["noe"][1]
    assert amb["pairs"] == [[3, "HG%", 4, "HD%"], [3, "HA", 4, "HD%"]] and amb["up"] == 6.0      # OR members kept together, x / y -> both
    assert len(g["hbond"]) == 1 and g["hbond"][0]["pairs"] == [[1, "O", 5, "H"]]
    assert sorted((t["res"], t["kind"]) for t in g["torsion"]) == [(2, "phi"), (2, "psi")]       # psi named from its atoms, chi1 skipped
    left = notes[1]
    assert "other chain" in left and "CHI1" in left


def test_nef_expected_numbering_and_bad_sequence():
    g, notes = G.read_given(NEF, SEQ, 11)
    assert "as given" in notes[0] and len(g["noe"]) == 2
    with pytest.raises(ValueError, match="do not fit the sequence"):
        G.read_given(NEF, "GGGGG", 11)


def test_star_or_members_and_errors():
    g, notes = G.read_given(STAR, SEQ, 1, "x.str")
    assert len(g["noe"]) == 2 and g["noe"][1]["pairs"] == [[3, "MG1", 4, "QD"], [3, "MG2", 4, "QD"]]
    with pytest.raises(ValueError, match="not a NEF or NMR-STAR"):
        G.read_given("1 A 2 B 5.0\n", SEQ, 1)
