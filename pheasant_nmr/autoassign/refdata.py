"""Reference shift statistics used until S2CS / CNNShift are plugged in.

Random-coil values recalled from Wishart et al. 1995 (approximate, NOT re-verified against the
paper) - good enough for a prototype, to be replaced by structure-based predictions.
(CA, CB, CO) in ppm; Gly has no CB.
"""
RC = {
    "A": (52.5, 19.1, 177.8), "R": (56.0, 30.3, 176.3), "N": (53.1, 38.7, 175.2), "D": (54.2, 41.1, 176.3),
    "C": (58.2, 28.0, 174.6), "Q": (55.7, 29.4, 176.3), "E": (56.6, 29.9, 176.6), "G": (45.1, None, 174.9),
    "H": (55.0, 29.0, 174.1), "I": (61.1, 38.8, 176.4), "L": (55.1, 42.4, 177.6), "K": (56.2, 33.1, 176.6),
    "M": (55.4, 32.9, 176.3), "F": (57.7, 39.6, 175.8), "P": (63.3, 32.1, 177.3), "S": (58.3, 63.8, 174.6),
    "T": (61.8, 69.8, 174.7), "W": (57.5, 28.9, 176.1), "Y": (57.9, 38.8, 175.9), "V": (62.2, 32.9, 176.3),
}
# widths: random-coil scatter + secondary-structure shifts (helix/strand move CA by ~ +-2.5, CB by ~ -+2)
SIGMA = {"CA": 2.2, "CB": 2.5, "CO": 1.8}
NULL = {"CA": (56.0, 6.0), "CB": (33.0, 12.0), "CO": (175.8, 3.0)}

UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
GSGGS_UBQ = "GSGGS" + UBIQUITIN        # 81 residues, numbering used by the ARTINA assignment file


# Secondary-structure shifts added to the random-coil values (ppm), from memory of Spera & Bax 1991 (approximate):
SS_SHIFT = {"H": (3.0, -0.4, 2.2), "E": (-1.4, 2.0, -1.4), "C": (0.0, 0.0, 0.0)}
# Ubiquitin secondary structure (residue numbers WITHOUT the GSGGS tag), standard annotation:
UBQ_SS_RANGES = {"E": [(1, 7), (10, 17), (40, 45), (48, 49), (66, 72)], "H": [(23, 34)]}


def ubq_ss(n_tag: int = 5, length: int = 76):
    """Per-residue SS string for ubiquitin (tag residues are coil)."""
    ss = ["C"] * (n_tag + length)
    for k, rs in UBQ_SS_RANGES.items():
        for a, b in rs:
            for r in range(a, b + 1):
                ss[n_tag + r - 1] = k
    return "".join(ss)


# Aliphatic side-chain carbons beyond CB that C(CO)NH shows for the PREVIOUS residue (mean shifts, ppm; approximate
# BMRB-type averages recalled from memory - not re-verified).  Residues not listed show nothing beyond CA/CB.
SC_EXPECTED = {
    "K": [24.9, 29.0, 41.9], "R": [27.2, 43.2], "E": [36.1], "Q": [33.8], "M": [32.0, 17.3],
    "L": [26.9, 24.9, 24.0], "I": [27.2, 17.5, 13.5], "V": [21.4, 21.2], "T": [21.6], "P": [27.2, 50.0],
}
