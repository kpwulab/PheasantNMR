"""3D structure from NOESY peaks and a template structure (Structure > 3D structure): NMR "molecular replacement".

The template (a homolog, a known or a predicted structure) guesses the NOE assignments (``pheasant_nmr.autonoe`` engine); the calculation (OpenMM, ff19SB + GBn2, r^-6 sum NOE restraints, phi / psi windows,
backbone H-bonds) runs in rounds that add the assigned NOEs tier by tier (T1 clear ... T5 ambiguous) and shows the lowest-energy conformers after every round; in the end the NOEs are grouped by intensity
(strong / medium / weak / very weak), a run with all of them is checked (forward: violation, hold-out folds; reverse: re-assignment from the ensemble), the NOEs that fail are not used, and a second
run gives the final ensemble. Everything is compared with the template only (a user has no other structure). OpenMM is an optional dependency that runs in its own process (``PHEASANT_OPENMM_PYTHON``).
"""
