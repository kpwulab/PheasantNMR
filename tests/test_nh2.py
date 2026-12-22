"""Side-chain NH2 of Asn / Gln (autoassign/nh2.py): synthetic HSQC + 15N-TOCSY / NOESY / HBHA(CO)NH."""
import numpy as np
from pheasant_nmr.autoassign import nh2
from pheasant_nmr.autoassign.model import PeakList


def _pl(kind, rows):
    return PeakList(kind, kind, np.array(rows, float).reshape(-1, 3))


def test_nh2_pairs_and_residues():
    seq, first = "MNAQGQK", 1                       # N2, Q4, Q6
    hsqc = np.array([[120.0, 8.3],                  # a backbone amide (used)
                     [112.5, 7.55], [112.5, 6.85],  # NH2 of N2 (HB 2.80 / 2.70, HA 4.60)
                     [111.8, 7.40], [111.8, 6.75],  # NH2 of Q4 (HG 2.31)
                     [113.0, 7.10], [113.0, 6.60]]) # an NH2 with nothing aliphatic: not given to a residue
    used = np.array([True, False, False, False, False, False, False])
    toc = []
    for n, a, b in ((112.5, 7.55, 6.85), (111.8, 7.40, 6.75), (113.0, 7.10, 6.60)):
        toc += [(b, n, a), (a, n, b)]                 # the geminal cross peak, both ways (frames HALI, N, H)
    noe = [(2.80, 112.5, 7.55), (4.60, 112.5, 6.85), (2.31, 111.8, 7.40)]
    lists = dict(TOCSY=_pl("TOCSY", toc), NOESY=_pl("NOESY", noe))
    pairs = nh2.find_pairs(hsqc, used, lists)
    assert sorted(tuple(p["peaks"]) for p in pairs) == [(1, 2), (3, 4), (5, 6)] and all(p["confirmed"] >= 2 for p in pairs)
    side = [dict(residue=2, carbon="CB", tag="x", C=38.8, H=2.80, p=0.9), dict(residue=2, carbon="CB", tag="y", C=38.8, H=2.70, p=0.9), dict(residue=2, carbon="CA", tag="", C=53.0, H=4.60, p=0.9),
            dict(residue=4, carbon="CG", tag="x", C=33.9, H=2.31, p=0.9), dict(residue=4, carbon="CB", tag="x", C=29.0, H=2.05, p=0.9),
            dict(residue=6, carbon="CG", tag="x", C=34.1, H=2.42, p=0.9), dict(residue=6, carbon="CB", tag="x", C=28.5, H=1.95, p=0.9)]
    out = {p["peaks"][0]: p for p in nh2.assign(pairs, seq, first, side, [], lists)}
    assert out[1]["residue"] == 2 and out[1]["atoms"] == ["ND2", "HD21", "HD22"] and out[1]["H1"] == 7.55
    assert out[3]["residue"] == 4 and out[3]["atoms"][0] == "NE2"
    assert out[5]["residue"] is None                  # confident NH2 only


def test_nh2_without_confirmation_needs_the_same_15n():
    hsqc = np.array([[112.5, 7.55], [112.6, 6.85], [111.0, 7.4], [111.0, 6.8]])
    pairs = nh2.find_pairs(hsqc, np.zeros(4, bool), {})
    assert [p["peaks"] for p in pairs] == [[2, 3]]


def test_nh2_offsets_only_nh2_or_whole_spectrum():
    """(ICV84): the NH2 sit ~0.5 ppm upfield in 15N in an NH-selective spectrum (the NHD isotopomer) while the backbone amides agree; a spectrum off as a whole is told apart"""
    pairs = [dict(N=112.5, H1=7.55, H2=6.85), dict(N=111.8, H1=7.40, H2=6.75), dict(N=113.3, H1=7.60, H2=6.90)]
    bb = np.array([[120.0, 8.3], [118.0, 7.9], [125.0, 9.1]])
    rows = [(176.0, n, h) for n, h in bb] + [(177.0, p["N"] - 0.45, p["H1"]) for p in pairs] + [(177.0, p["N"] - 0.60, p["H2"]) for p in pairs]
    o = nh2.nh2_offsets(pairs, dict(HNCO=_pl("HNCO", rows)), bb)["HNCO"]
    assert o["applied"] and abs(o["dN1"] + 0.45) < 0.01 and abs(o["dN2"] + 0.60) < 0.01 and abs(o["bb_dN"]) < 0.01 and o["note"].startswith("only the NH2")
    rows = [(176.0, n - 0.5, h) for n, h in bb] + [(177.0, p["N"] - 0.5, h) for p in pairs for h in (p["H1"], p["H2"])]
    o = nh2.nh2_offsets(pairs, dict(HNCO=_pl("HNCO", rows)), bb)["HNCO"]
    assert o["applied"] and o["note"].startswith("the whole spectrum")
    rows = [(4.0, n, h) for n, h in bb] + [(4.0, p["N"], h) for p in pairs for h in (p["H1"], p["H2"])]        # TOCSY-like: at the HSQC place
    assert not nh2.nh2_offsets(pairs, dict(TOCSY=_pl("TOCSY", rows)), bb)["TOCSY"]["applied"]


def test_nh2_stepwise_and_contested():
    S = np.array([[6.0, 0.0, 0.0],                    # pair 0: clearly residue 0
                  [4.0, 3.0, 0.0],                    # pair 1: also likes residue 0 (the swap test favours pair 0), then takes residue 1
                  [0.0, 0.0, 4.0],                    # pairs 2, 3: residue 2 nearly equally well: neither is given it
                  [0.0, 0.0, 3.8]])
    choice, M, contested = nh2.stepwise_p(S, min_p=0.6)
    assert choice[0] == 0 and choice[1] == 1 and choice[2] == -1 and choice[3] == -1 and contested[2][0] == 2
