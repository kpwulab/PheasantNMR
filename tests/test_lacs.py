"""0.7.5: the LACS-like 13C reference check (autoassign/lacs.py) and the reference-check report / apply of a SpinWeave result."""
import json
import numpy as np
from pheasant_nmr.autoassign import lacs, service as sv
from pheasant_nmr.autoassign.refdata import RC


def _protein(offset, n=80, seed=3, wrong=()):
    rng = np.random.default_rng(seed)
    aas = [a for a in "ADEFIKLMNQRSTVWY"]
    seq = "".join(rng.choice(aas, n))
    rows = []
    for i, a in enumerate(seq):
        s = rng.uniform(0.1, 1.0)                                             # how strongly the residue is in its secondary structure
        helix = i % 20 < 9                                                    # helix-like / strand-like stretches
        dca = (3.1 * s if helix else -1.6 * s) + rng.normal(0, 0.25)
        dcb = (-0.5 * s if helix else 2.4 * s) + rng.normal(0, 0.25)
        dco = (2.1 * s if helix else -1.4 * s) + rng.normal(0, 0.25)
        rows.append(dict(residue=i + 1, CA=RC[a][0] + dca + offset, CB=RC[a][1] + dcb + offset, CO=RC[a][2] + dco + offset))
    for k in wrong:                                                           # a CB that belongs elsewhere
        rows[k]["CB"] = rows[k]["CB"] + 25.0
    return seq, rows


def test_the_offset_is_found_and_zero_is_zero():
    seq, rows = _protein(0.0)
    e = lacs.estimate(rows, seq)
    assert abs(e["aliphatic"]["offset"]) < 0.2 and "CALI" not in e["suggest"]
    seq, rows = _protein(-1.2)
    e = lacs.estimate(rows, seq)
    assert abs(e["aliphatic"]["offset"] + 1.2) < 0.25 and e["suggest"]["CALI"] < -0.9
    assert abs(e["CO"]["offset"] + 1.2) < 0.4


def test_one_wrong_cb_does_not_tilt_the_line_and_is_listed():
    seq, rows = _protein(0.0, wrong=(5,))
    e = lacs.estimate(rows, seq)
    assert abs(e["aliphatic"]["offset"]) < 0.25
    assert any(str(rows[5]["residue"]) in x for x in e["check_residues"])


def test_apply_and_undo_move_every_carbon_and_the_spectra(tmp_path, monkeypatch):
    seq, rows = _protein(-1.0)
    for r in rows:
        r.update(N=120.0, H=8.0, p=1.0, pa=dict(CA=1.0, CB=1.0, CO=1.0), aa=seq[r["residue"] - 1])
    side = dict(rows=[dict(residue=1, carbon="CG", C=30.0, H=1.5, p=1.0)], spectra={"HSQC13C": dict(offsets=dict(CALI=0.1, H=0.0))})
    out = dict(inputs=dict(sequence=seq, first=1, predictor="random coil"), result=dict(rows=rows, sidechain=side, offsets={}, spectra=[dict(job="25", kind="HNCA", offsets=dict(CALI=0.2, N=0.0, H=0.0))]))
    p = tmp_path / "autoassign.json"
    p.write_text(json.dumps(out))
    monkeypatch.setattr(sv, "result_path", lambda project: str(p))
    ca0 = rows[0]["CA"]
    rc = sv.reference_apply(str(tmp_path), dict(apply=True))["reference_check"]
    d = -rc["applied"]["CALI"]
    assert d < -0.8
    R = json.loads(p.read_text())["result"]
    assert abs(R["rows"][0]["CA"] - (ca0 - d)) < 1e-9 and abs(R["sidechain"]["rows"][0]["C"] - (30.0 - d)) < 1e-9 and abs(R["spectra"][0]["offsets"]["CALI"] - (0.2 - d)) < 1e-9
    sv.reference_apply(str(tmp_path), dict(apply=False))
    R = json.loads(p.read_text())["result"]
    assert abs(R["rows"][0]["CA"] - ca0) < 1e-9 and abs(R["sidechain"]["rows"][0]["C"] - 30.0) < 1e-9 and R["reference_check"]["applied"] is None
