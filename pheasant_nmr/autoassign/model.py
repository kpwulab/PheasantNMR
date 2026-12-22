"""Peak-list data model.

A PeakList is one experiment's picked peaks.  Every column ("axis") is tagged
with a *frame* name.  Two axes that carry the same frame name in different
lists are the same nucleus class and are expected to coincide after
calibration (H, N, CALI, CO, HALI ...).  Frame names are deliberately coarse:
HNCA F1 and CBCANH F1 are both "CALI" because both contain aliphatic carbons
that also appear in the other spectrum.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple

# kind -> frame of each column, in file order (w1, w2, w3)
EXPERIMENTS = {
    "HSQC":     ("N", "H"),
    "HNCA":     ("CALI", "N", "H"),
    "HNcoCA":   ("CALI", "N", "H"),
    "HNCO":     ("CO", "N", "H"),
    "HNcaCO":   ("CO", "N", "H"),
    "CBCANH":   ("CALI", "N", "H"),      # ARTINA's name for HNCACB
    "CBCAcoNH": ("CALI", "N", "H"),
    "HNCACBi":  ("CALI", "N", "H"),      # intra-HNCACB (BEST b_hncacbigp3d): the CA and CB of the residue itself only, no i-1
    "CcoNH":    ("CALI", "N", "H"),
    "HcoNH":    ("HALI", "N", "H"),
    # (H)N(CA)NNH: F1 = origin N, F2 = detected N, F3 = H.  F1 gets its own frame
    # ("N1"); tying it to F2 needs the reciprocity check (not implemented yet).
    "HNCANNH":  ("N1", "N", "H"),
    "TOCSY":    ("HALI", "N", "H"),      # 15N-TOCSY-HSQC: side-chain 1H of the SAME residue (+ HN diagonal)
    "HBHAcoNH": ("HALI", "N", "H"),      # Ha/Hb of the PREVIOUS residue
    "HBHANH":   ("HALI", "N", "H"),      # HBHANH: Ha/Hb of the residue itself AND of the previous one (sidechain13c splits them)
    "NOESY":    ("HNOE", "N", "H"),      # 15N-NOESY-HSQC: 1H contacts of the amide proton
    # 13C-edited: the side-chain CH groups (not used by the backbone run; ``sidechain13c``)
    "HSQC13C":   ("CALI", "H"),            # 13C-HSQC of the aliphatic CH groups
    "HCCHCOSY":  ("HALI", "CALI", "H"),    # HCCH-COSY: as the HCCH-TOCSY, the neighbours of one bond only (used together with the HCCH-TOCSY by the side-chain step)
    "HCCHTOCSY": ("HALI", "CALI", "H"),    # HCCH-TOCSY: the indirect proton, the carbon and the detected proton (the carbon is on the INDIRECT proton in the standard experiment; service.run_side_chains reorders, tocsy_pick.hcch_geometry checks)
    "CCHTOCSY":  ("CALI", "C2", "H"),      # CCH-TOCSY: the carbon attached to the detected H, the other carbon of the spin system (C2), the detected H
    "NOESY13C":  ("HNOE", "CALI", "H"),    # 13C-NOESY-HSQC: the contact proton, the carbon and the proton attached to it
}

ALIASES = {
    "hsqc": "HSQC", "n15hsqc": "HSQC", "15nhsqc": "HSQC",
    "hnca": "HNCA", "hncoca": "HNcoCA", "hnco": "HNCO", "hncaco": "HNcaCO",
    "cbcanh": "CBCANH", "hncacb": "CBCANH",
    "cbcaconh": "CBCAcoNH", "cbcacoNH".lower(): "CBCAcoNH",
    "cconh": "CcoNH", "hcconh": "HcoNH", "h(cco)nh": "HcoNH", "tocsy": "TOCSY", "hbhaconh": "HBHAcoNH", "hbhanh": "HBHANH", "noesy": "NOESY", "hncannh": "HNCANNH",
}


def canonical_kind(name: str) -> Optional[str]:
    return ALIASES.get(name.strip().lower())


@dataclass
class PeakList:
    name: str
    kind: str
    xyz: np.ndarray                      # (n, d) ppm, columns follow EXPERIMENTS[kind]
    height: Optional[np.ndarray] = None
    source: str = ""

    @property
    def frames(self) -> Tuple[str, ...]:
        return EXPERIMENTS[self.kind]

    def axis(self, frame: str) -> int:
        return self.frames.index(frame)

    def has(self, frame: str) -> bool:
        return frame in self.frames

    def nh(self) -> np.ndarray:
        """(n, 2) array of (N, H) roots."""
        return self.xyz[:, [self.axis("N"), self.axis("H")]]

    def copy(self) -> "PeakList":
        return PeakList(self.name, self.kind, self.xyz.copy(),
                        None if self.height is None else self.height.copy(), self.source)

    def __len__(self) -> int:
        return len(self.xyz)
