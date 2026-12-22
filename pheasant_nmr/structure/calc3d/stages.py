"""The steps of the structure calculation (five rounds, Screen, Clean, and the refinement in water) and their names (one place for the worker, the server and the page)."""
STAGES = [("T1", "Anchor", "clear contacts first: HN-HN, HN-HA, Ala HB, Thr HG, Gly HA"), ("T2", "Backbone", "the other 15N-NOESY contacts and the Ha / Hb contacts of the 13C-NOESY"),
          ("T3", "Methyl", "contacts of residues with methyl groups (Ile, Val, Leu, Ala, Met)"), ("T4", "Side chains", "all other peaks with fewer than 5 candidates"),
          ("T5", "Ambiguous", "peaks with 5 or more candidates (p >= 0.3), assigned from the best ensemble so far"),
          ("A", "Screen", "intensity classes, all NOEs, then three checks on every NOE (violation, hold-out, re-assignment)"), ("B", "Clean", "the NOEs that failed are left out; the 20 lowest-energy conformers are selected"),
          ("W", "Water", "refinement of the selected conformers in explicit water: minimisation and a short restrained run, no annealing")]
NAMES = {k: n for k, n, _ in STAGES}


def label(key: str, extra: str = "") -> str:
    """``T1 · Anchor`` (``A · Screen · hold-out 2 of 5``): the key and the name of a step, and what it is doing."""
    s = "%s · %s" % (key, NAMES.get(key, ""))
    return s + (" · " + extra if extra else "")


def slug(key: str) -> str:
    """``anchor``, ``side_chains`` ...: the name of a step in file names."""
    import re
    return re.sub(r"[^a-z0-9]+", "_", NAMES.get(key, key).lower()).strip("_")


def pdb_names(key: str):
    """(all conformers, selected ensemble): ``screen-all.pdb``, ``screen-select_ensemble.pdb``."""
    return "%s-all.pdb" % slug(key), "%s-select_ensemble.pdb" % slug(key)
