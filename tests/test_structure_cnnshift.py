"""Tests of pheasant_nmr.structure.cnnshift that need neither the model bundle nor any data: synthetic inputs with known answers.
(The bundle itself is checked by ``python -m pheasant_nmr.structure.cnnshift --selftest``.)"""
import gzip, json, math, os, sys, tempfile

import numpy as np

tempfile.tempdir = os.path.realpath(tempfile.gettempdir())
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr.structure.cnnshift import checks, net, pdbio, readers, report                                    # noqa: E402
from pheasant_nmr.structure.cnnshift.net import AA20, CEN                                                          # noqa: E402


# ------------------------------------------------------------------------------------------------ a small random "bundle"
class FakeBundle:
    """The attributes of bundle.Bundle that the code uses, with random weights (H = 16) and made-up calibrations."""

    def __init__(self, H=16, ks=(2, 2, 2, 1), n_models=2, seed=0, assign=True, plddt=True):
        rng = np.random.default_rng(seed)
        W = lambda *s: rng.normal(size=s) * 0.3
        self.ks = list(ks)
        self.models = []
        for _ in range(n_models):
            m = {"emb.weight": W(21, H), "pos.weight": W(H, 2), "pos.bias": W(H), "shift.weight": W(H, 12), "shift.bias": W(H),
                 "ln.weight": np.ones(H), "ln.bias": np.zeros(H), "ss.weight": W(3, H), "ss.bias": W(3), "ra.weight": W(1296, H), "ra.bias": W(1296)}
            for i, k in enumerate(self.ks):
                p = "layers.%d." % i
                m.update({p + "ln1.weight": np.ones(H), p + "ln1.bias": np.zeros(H), p + "ln2.weight": np.ones(H), p + "ln2.bias": np.zeros(H),
                          p + "ffn.0.weight": W(4 * H, H), p + "ffn.0.bias": W(4 * H), p + "ffn.2.weight": W(H, 4 * H), p + "ffn.2.bias": W(H),
                          p + "dw.weight": W(H, 1, 2 * k + 1), p + "dw.bias": W(H), p + "pw.weight": W(H, H), p + "pw.bias": W(H)})
            self.models.append(m)
        self.med = np.tile(np.array([8.2, 4.3, 120.0, 175.0, 57.0, 30.0]), (21, 1))
        self.scale = np.array([0.7, 0.4, 5.0, 2.0, 2.0, 3.0])
        self.radius, self.eps = 60.0, 1e-3
        self.has_assign, self.has_plddt = assign, plddt
        self.meta = dict(assign_fpr=[0.005, 0.01, 0.02], ks=self.ks, n_models=n_models)
        # residue-type tables made up from a seed: mean per (type, class, atom), a common spread
        self._mu = np.array([8.2, 4.3, 120.0, 175.0, 57.0, 30.0]) + rng.normal(size=(20, 3, 6)) * np.array([0.5, 0.3, 4, 2, 4, 6])
        self._sd = np.tile(np.array([0.3, 0.15, 1.5, 0.8, 0.8, 0.8]), (20, 3, 1))

    def calib(self, plddt):
        n = 4 if plddt else 3
        return np.zeros(n), np.ones(n), np.array([-2.0] + [0.5] * n), np.array([-1.0, 0.0, 1.0])

    def assign_tables(self):
        return self._mu, self._sd, np.array([8.808, 7.248, 5.36])

    def info(self):
        return dict(file="fake", sha256="0" * 64)


# ------------------------------------------------------------------------------------------------ readers
def test_sparky_2d_hsqc_list_and_unassigned_peaks():
    txt = ("      Assignment         w1         w2   Data Height\n"
           "          A15N-HN    120.500      8.200      1000\n"
           "        G10N-G10HN    109.100      8.350      2000\n"
           "          Thr23N-H    115.700      7.900      1500\n"
           "              ?-?    118.000      8.000       900\n")
    t = readers.read(txt)
    assert t.format == "sparky" and sorted(t.residues) == [10, 15, 23]
    assert t.residues[15] == dict(name="A", vals={"N": 120.5, "H": 8.2})
    assert t.residues[23]["name"] == "T" and t.residues[10]["name"] == "G"
    assert any("only H and N" in w for w in t.warnings) and any("unusable" in w or "no usable" in w for w in t.warnings)


def test_sparky_3d_labels_use_the_residue_of_each_label():
    txt = ("Assignment  w1  w2  w3  Data Height\n"
           "A5N-A5HN-A4CA   120.0   8.20   52.1   100\n"
           "A5N-HN-CA       120.0   8.20   54.3   100\n"        # a bare label belongs to the residue of the first label
           "G6N-G6HN-G6HA2  108.0   8.40    3.90  100\n"
           "G6N-G6HN-G6HA3  108.0   8.40    3.80  100\n")
    t = readers.read(txt)
    assert t.residues[4]["vals"] == {"CA": 52.1}
    assert t.residues[5]["vals"]["CA"] == 54.3 and t.residues[5]["vals"]["N"] == 120.0 and abs(t.residues[5]["vals"]["H"] - 8.2) < 1e-9
    assert abs(t.residues[6]["vals"]["HA"] - 3.85) < 1e-9
    assert not any("not the same" in w for w in t.warnings)          # the two HA of Gly differ on purpose


def test_xeasy_prot_needs_and_uses_the_sequence():
    prot = "     1 120.500   0.000 N       1\n     2   8.200   0.000 H       1\n     3  55.000   0.000 CA      2\n     4   4.100   0.000 HA2     2\n     5   4.300   0.000 HA3     2\n     6   9.9  0.0 QB 2\n"
    try:
        readers.read(prot, fmt="xeasy")
        assert False
    except ValueError as e:
        assert "residue names" in str(e)
    t = readers.read(prot, sequence="AG")
    assert t.format == "xeasy" and t.residues[1] == dict(name="A", vals={"N": 120.5, "H": 8.2}) and t.residues[2]["name"] == "G"
    assert abs(t.residues[2]["vals"]["HA"] - 4.2) < 1e-9 and "QB" not in t.residues[2]["vals"]
    t2 = readers.read(prot, sequence="ALA 1\nGLY 2\n")
    assert t2.residues[2]["name"] == "G"


STAR = """data_x
save_list
   loop_

      _Atom_chem_shift.ID
      _Atom_chem_shift.Comp_index_ID
      _Atom_chem_shift.Comp_ID
      _Atom_chem_shift.Atom_ID
      _Atom_chem_shift.Val
      _Atom_chem_shift.Entry_ID

      1 1 GLY H 8.10 55
      2 1 GLY CA 45.2 55
      3 2 ALA HN 8.40 55
      4 2 ALA CB 19.0 55
      5 2 ALA HB1 1.2 55
   stop_
save_
"""


def test_nmr_star_with_a_blank_line_after_loop_and_hn_alias():
    t = readers.read(STAR)
    assert t.format == "star" and t.residues[1]["name"] == "G" and t.residues[2]["vals"] == {"H": 8.4, "CB": 19.0}
    assert readers.detect(STAR) == "star"


def test_nef_shifts_and_sequence():
    nef = """data_nef_x
save_nef_molecular_system
   loop_
      _nef_sequence.index
      _nef_sequence.chain_code
      _nef_sequence.sequence_code
      _nef_sequence.residue_name
      1 A 10 GLY
      2 A 11 SER
   stop_
save_
save_nef_chemical_shift_list_1
   loop_
      _nef_chemical_shift.chain_code
      _nef_chemical_shift.sequence_code
      _nef_chemical_shift.residue_name
      _nef_chemical_shift.atom_name
      _nef_chemical_shift.value
      A 10 GLY CA 45.1
      A 11 SER CB 63.8
   stop_
save_
"""
    t = readers.read(nef)
    assert t.format == "nef" and t.residues[10] == dict(name="G", vals={"CA": 45.1}) and t.sequence == {10: "G", 11: "S"}


def test_csv_with_bmrb_style_and_plain_headers():
    t = readers.read("resnum,resname,atom,shift\n1,GLY,CA,45.0\n1,GLY,N,109.0\n2,A,CB,19.0\n")
    assert t.format == "csv" and t.residues[1]["vals"] == {"CA": 45.0, "N": 109.0} and t.residues[2]["name"] == "A"
    t = readers.read("Entry_ID\tComp_index_ID\tComp_ID\tAtom_ID\tVal\n7\t3\tSER\tCB\t63.9\n")
    assert t.residues[3] == dict(name="S", vals={"CB": 63.9})


def test_csv_of_s2cs_reads_back():
    """the CSV that the S2CS page exports (residue = number, resname = name) is a valid shift list for CNNShift"""
    from pheasant_nmr.structure import s2cs_service
    res = dict(chain="A", residues=[dict(num=5, name="GLY", shifts={"CA": (45.2, 0.9), "N": (108.7, 2.0)}), dict(num=6, name="ALA", shifts={"CB": (19.1, 1.0)})])
    t = readers.read(s2cs_service.to_csv(res))
    assert t.format == "csv" and t.residues[5]["vals"] == {"CA": 45.2, "N": 108.7} and t.residues[6]["vals"] == {"CB": 19.1}


def test_spread_warning_and_median_of_peaks():
    recs = [(1, "A", "CA", 52.0), (1, "A", "CA", 52.1), (1, "A", "CA", 53.9), (2, "A", "HA", 4.0), (2, "A", "HA", 4.3)]
    t = readers.ShiftTable.from_records(recs)
    assert abs(t.residues[1]["vals"]["CA"] - 52.1) < 1e-9
    assert any("CA1" in w and "HA2" in w for w in t.warnings)


# ------------------------------------------------------------------------------------------------ structures
def _build_backbone(phi, psi):
    """N, CA, C coordinates of a chain with the given dihedrals (ideal bond lengths and angles, trans peptides)"""
    ncac, cacn, cnca = math.radians(111.2), math.radians(116.2), math.radians(121.7)
    bond = dict(N_CA=1.458, CA_C=1.525, C_N=1.329)

    def place(a, b, c, length, angle, dih):
        bc = c - b
        bc /= np.linalg.norm(bc)
        n = np.cross(b - a, bc)
        n /= np.linalg.norm(n)
        m = np.cross(n, bc)
        d = np.array([-length * math.cos(angle), length * math.sin(angle) * math.cos(dih), length * math.sin(angle) * math.sin(dih)])
        return c + d[0] * bc + d[1] * m + d[2] * n

    n = len(phi)
    pts = [np.array([0.0, 0.0, 0.0]), np.array([bond["N_CA"], 0.0, 0.0])]
    pts.append(pts[1] + bond["CA_C"] * np.array([-math.cos(ncac), math.sin(ncac), 0.0]))
    for i in range(1, n):
        pts.append(place(pts[-3], pts[-2], pts[-1], bond["C_N"], cacn, math.radians(psi[i - 1])))      # N(i)
        pts.append(place(pts[-3], pts[-2], pts[-1], bond["N_CA"], cnca, math.radians(180.0)))           # CA(i)
        pts.append(place(pts[-3], pts[-2], pts[-1], bond["CA_C"], ncac, math.radians(phi[i])))          # C(i)
    return np.array(pts).reshape(n, 3, 3)


def _pdb_text(xyz, names, nums, chain="A", model=True, bfac=None):
    ln, k = [], 1
    for i in range(len(names)):
        for a, nm in enumerate(("N", "CA", "C")):
            x, y, z = xyz[i, a]
            ln.append("ATOM  %5d  %-3s %3s %s%4d    %8.3f%8.3f%8.3f  1.00%6.2f           %s" % (k, nm, names[i], chain, nums[i], x, y, z,
                                                                                               50.0 if bfac is None else bfac[i], nm[0]))
            k += 1
    return ("MODEL        1\n" if model else "") + "\n".join(ln) + "\nENDMDL\n" + "MODEL        2\nATOM      1  N   GLY A   1       9.0 9.0 9.0  1.00 10.00\nENDMDL\n"


def test_pdb_reader_recovers_phi_psi_numbering_and_first_model_only():
    rng = np.random.default_rng(1)
    phi = np.r_[np.nan, rng.uniform(-150, -50, 11)]
    psi = np.r_[rng.uniform(-60, 150, 11), np.nan]
    xyz = _build_backbone(np.nan_to_num(phi), np.nan_to_num(psi))
    names = ["ALA", "GLY", "SER", "LEU", "MSE", "HIS", "PRO", "THR", "VAL", "ASN", "LYS", "GLU"]
    nums = np.arange(21, 33)
    S = pdbio.read_backbone(_pdb_text(xyz, names, nums, bfac=np.linspace(40, 95, 12)))
    assert list(S["nums"]) == list(nums) and "".join(S["one"]) == "AGSLMHPTVNKE" and S["chain"] == "A"
    ok = np.isfinite(S["phi"])
    assert ok.sum() == 11 and np.isnan(S["phi"][0]) and np.isnan(S["psi"][-1])
    assert np.allclose(S["phi"][ok], phi[ok], atol=0.2) and np.allclose(S["psi"][np.isfinite(S["psi"])], psi[:11], atol=0.2)
    assert abs(S["bfac"][0] - 40) < 1e-9 and abs(S["bfac"][-1] - 95) < 1e-9


def test_pdb_reader_gz_cif_chain_selection_and_chain_break():
    xyz = _build_backbone(np.r_[0.0, [-60.0] * 5], np.r_[[-45.0] * 5, 0.0])
    names, nums = ["ALA"] * 6, np.arange(1, 7)
    txt = _pdb_text(xyz, names, nums, chain="B")
    p = os.path.join(tempfile.mkdtemp(), "m.pdb.gz")
    with gzip.open(p, "wt") as f:
        f.write(txt)
    S = pdbio.read_backbone(p)
    assert S["chain"] == "B" and S["chains"] == ["B"]
    try:
        pdbio.read_backbone(txt, chain="Z")
        assert False
    except ValueError:
        pass
    # the same atoms as mmCIF
    rows = []
    k = 1
    for i in range(6):
        for a, nm in enumerate(("N", "CA", "C")):
            x, y, z = xyz[i, a]
            rows.append("ATOM %d %s %s . ALA B 1 %d ? %.3f %.3f %.3f 1.0 50.0 %d B %d %s 1" % (k, nm[0], nm, i + 1, x, y, z, i + 1, i + 1, nm))
            k += 1
    cif = ("data_t\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
           "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
           "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n_atom_site.auth_atom_id\n"
           + "\n".join("ATOM %d %s %s . ALA B 1 %d ? %.3f %.3f %.3f 1.0 50.0 %d B 1 %s" % (j + 1, nm[0], nm, (j // 3) + 1, *xyz[j // 3, j % 3], (j // 3) + 1, nm)
                       for j, nm in enumerate(("N", "CA", "C") * 6)) + "\n#\n")
    S2 = pdbio.read_backbone(cif)
    assert S2["chain"] == "B" and list(S2["nums"]) == [1, 2, 3, 4, 5, 6] and np.allclose(S2["phi"][1:5], -60.0, atol=0.2)


# ------------------------------------------------------------------------------------------------ numbering, referencing, assignment
def test_numbering_offset_is_found_from_the_residue_names():
    seq = "MKTAYIAKQRQISFVKSHFSRQ"
    t = readers.ShiftTable.from_records([(i + 1 + 7, c, "CA", 50.0) for i, c in enumerate(seq)])
    off, agree = checks.find_offset(t, list(seq), np.arange(1, len(seq) + 1))
    assert off == -7 and agree == 1.0
    X, wrong = checks.place_shifts(t, np.arange(1, len(seq) + 1), list(seq), off)
    assert wrong == 0 and np.isfinite(X[:, 4]).all()


def _world(seed=0):
    rng = np.random.default_rng(seed)
    base = np.array([8.2, 4.3, 120.0, 175.0, 57.0, 30.0]) + rng.normal(size=(20, 1, 6)) * np.array([0.6, 0.3, 4, 2, 4, 6])
    sec = np.array([[0, 0, 0, 0, 0, 0], [-0.3, -0.4, 0, 1.5, 2.5, -0.5], [0.4, 0.5, 0, -1.5, -2, 1.5]])
    sd = np.tile(np.array([0.25, 0.15, 1.5, 0.8, 0.8, 0.8]), (20, 3, 1))
    return rng, base, sec, sd


def _chain(rng, base, sec, sd, n=90):
    aa = rng.integers(0, 20, n)
    X = base[aa, 0] + sec[rng.integers(0, 3, n)] + rng.normal(size=(n, 6)) * sd[0, 0]
    X[rng.random((n, 6)) < 0.15] = np.nan
    return aa, X


def test_referencing_estimate_recovers_injected_offsets_and_survives_misassigned_residues():
    rng, base, sec, sd = _world()
    mu = base + sec[None, :, :] if False else base[:, :1, :] + sec[None, :, :]               # [20, 3, 6]
    for g, delta in (("13C", -2.7), ("13C", 0.0), ("1H", 0.3), ("15N", 3.0)):
        atoms, step, rg, _ = checks.GROUPS[g]
        errs = []
        for _ in range(12):
            aa, X = _chain(rng, base, sec, sd)
            X[:, atoms] += delta
            X[rng.integers(0, 90, 3)] = X[rng.integers(0, 90, 3)]                              # three misplaced residues
            e = checks.estimate_offset(mu, sd, aa, X, atoms, step, rg)
            errs.append(e[0] - delta)
        assert abs(np.mean(errs)) < 0.15 * max(1.0, abs(delta)) and np.std(errs) < 0.4, (g, delta, np.mean(errs), np.std(errs))


def test_assignment_score_prefers_the_true_residue_type():
    rng, base, sec, sd = _world(3)
    mu = base[:, :1, :] + sec[None, :, :]
    q = np.array([0.3, 0.4, 0.3])
    good, bad = [], []
    for _ in range(300):
        a = int(rng.integers(0, 20))
        x = base[a, 0] + sec[rng.integers(0, 3)] + rng.normal(size=6) * sd[0, 0]
        b = int((a + 1 + rng.integers(0, 19)) % 20)
        good.append(checks.aa_post(mu, sd, a, x, q)[0])
        bad.append(checks.aa_post(mu, sd, b, x, q)[0])                                            # the shifts of type a, labelled as type b
        assert checks.aa_post(mu, sd, a, x, q)[1] in range(20)
    assert np.median(bad) > np.median(good) + 3 and np.mean(np.array(bad) > 5.36) > 0.6


# ------------------------------------------------------------------------------------------------ the network and the whole analysis
def test_network_outputs_are_probabilities_and_the_hidden_window_is_exact():
    b = FakeBundle()
    rng = np.random.default_rng(5)
    L = 40
    aa = rng.integers(0, 21, L)
    X = rng.normal(size=(L, 6)) * 2 + np.array([8.2, 4.3, 120.0, 175.0, 57.0, 30.0])
    X[rng.random((L, 6)) < 0.2] = np.nan
    Ps, Pr = net.ensemble(b, aa, X)
    assert Ps.shape == (L, 3) and Pr.shape == (L, 1296) and np.allclose(Ps.sum(1), 1) and np.allclose(Pr.sum(1), 1)
    pos = net.positions(L)
    feat = net.features(aa, X, b.med, b.scale)
    for i in (0, 3, 7, 20, 38, 39):
        window = 0
        R = sum(b.ks)
        lo, hi = max(0, i - R), min(L, i + R + 1)
        for m in b.models:
            window = window + net.forward_one(m, b.ks, aa[lo:hi], pos[lo:hi], feat[lo:hi])[0][i - lo]
        assert np.allclose(window / len(b.models), Ps[i], atol=1e-12)                              # a window of the receptive field reproduces the full output
    assert not np.allclose(net.hidden_ss(b, aa, pos, feat, 20), Ps[20])                            # hiding the residue's own shifts changes it


def test_analyse_end_to_end_with_a_fake_bundle_cs_only_and_with_a_structure():
    b = FakeBundle()
    rng, base, sec, sd = _world(9)
    seq = "".join(AA20[i] for i in rng.integers(0, 20, 60))
    recs = []
    for i, c in enumerate(seq):
        for a, atom in enumerate(("H", "HA", "N", "C", "CA", "CB")):
            if rng.random() < 0.9:
                recs.append((i + 5, c, atom, float(base[AA20.index(c), 0, a] + rng.normal() * sd[0, 0, a])))
    t = readers.ShiftTable.from_records(recs, source="synthetic")
    res = checks.analyse(b, t)
    json.dumps(res)                                                              # the result is plain JSON
    assert res["format"] == "pheasant-cnnshift" and len(res["residues"]) == 60 and res["sequence"] == seq and res["numbering"]["offset"] == 0
    assert res["residues"][0]["resnum"] == 5 and abs(res["residues"][3]["p_loop"] + res["residues"][3]["p_helix"] + res["residues"][3]["p_strand"] - 1) < 2e-3
    assert res["summary"]["assignment"]["scored"] > 50 and "structure" not in res["summary"] and set(res["referencing"]) == {"13C", "1H", "15N"}
    # with a structure
    phi = np.r_[np.nan, [-65.0] * 59]
    psi = np.r_[[-40.0] * 59, np.nan]
    xyz = _build_backbone(np.nan_to_num(phi), np.nan_to_num(psi))
    names = [{v: k for k, v in readers.AA3.items() if k not in ("MSE", "HID", "HIE", "HIP", "HSD", "HSE", "CYX", "CYM")}[c] for c in seq]
    S = pdbio.read_backbone(_pdb_text(xyz, names, np.arange(5, 65), bfac=np.full(60, 90.0)))
    res2 = checks.analyse(b, t, structure=S, use_plddt=True)
    assert res2["summary"]["structure"]["plddt_used"] and "structure" in res2["residues"][5] and res2["numbering"]["name_agreement"] == 1.0
    assert sum(res2["summary"]["structure"]["counts"].values()) == 60
    assert "structure check (with pLDDT from the B-factor column)" in report.to_text(res2) and report.to_tsv(res2).splitlines()[0].endswith("verdict")
    try:
        checks.analyse(b, t, use_plddt=True)
        assert False
    except ValueError:
        pass
    # a shift list that does not belong to the structure is refused unless forced
    t_bad = readers.ShiftTable.from_records([(i + 5, "W", "CA", 55.0) for i in range(60)])
    try:
        checks.analyse(b, t_bad, structure=S)
        assert False
    except ValueError as e:
        assert "agree" in str(e)


def test_correct_offsets_subtracts_only_alarms_in_the_named_groups():
    b = FakeBundle(assign=True)
    rng = np.random.default_rng(2)
    mu, sd, _ = b.assign_tables()
    L = 80
    aa = rng.integers(0, 20, L)
    cls = rng.integers(0, 3, L)
    X = mu[aa, cls] + rng.normal(size=(L, 6)) * sd[0, 0]
    X[:, [3, 4, 5]] += -2.8
    X1, ref = checks.referencing(b, aa, X, correct=())
    assert ref["13C"]["alarm"] and not ref["13C"]["applied"] and np.allclose(X1, X, equal_nan=True)
    X2, ref2 = checks.referencing(b, aa, X, correct=("13C",))
    assert ref2["13C"]["applied"] and np.nanmean(X2[:, 4] - X[:, 4]) > 2.5 and np.allclose(X2[:, [0, 1, 2]], X[:, [0, 1, 2]], equal_nan=True)


def test_report_outputs_and_files():
    b = FakeBundle()
    t = readers.ShiftTable.from_records([(i + 1, "A", a, v) for i in range(30) for a, v in (("H", 8.2), ("N", 120.0), ("CA", 52.0), ("CB", 19.0), ("C", 177.0), ("HA", 4.3))])
    res = checks.analyse(b, t)
    txt = report.to_text(res)
    assert "referencing check" in txt and "assignment check" in txt and "scope and limits" in txt and "usable" not in txt.replace("not usable", "")
    prefix = os.path.join(tempfile.mkdtemp(), "out", "r")
    paths = report.write_files(prefix, res)
    assert all(os.path.getsize(p) > 0 for p in paths) and json.load(open(paths[0]))["version"] == checks.VERSION
    assert len(report.to_tsv(res).splitlines()) == 31


def test_sparky_headerless_and_bare_number_lists_and_merge():
    hl = "Q2 8.740 124.000\nK3 8.100 120.500\nbad line\n"
    t = readers.read(hl)
    assert t.format == "sparky" and len(t.residues) == 2 and t.residues[2]["vals"] == {"H": 8.74, "N": 124.0}
    bare = "Assignment  w1  w2\n2  124.0  8.74\n3  120.5  8.10\n"
    t = readers.read(bare)
    assert len(t.residues) == 2 and t.residues[3]["vals"]["N"] == 120.5 and t.residues[3]["vals"]["H"] == 8.10
    a = readers.read("Assignment  w1  w2\nA5N-A5HN  120.0  8.0\n")
    b = readers.read("Assignment  w1  w2  w3\nA5CA-A5N-A5HN  55.0  120.2  8.0\n")
    m = readers.merge([a, b])
    assert m.residues[5]["vals"]["CA"] == 55.0 and abs(m.residues[5]["vals"]["N"] - 120.1) < 1e-9


def test_bundle_selftest_if_a_bundle_is_installed():
    from pheasant_nmr.structure.cnnshift import bundle
    try:
        b = bundle.load_bundle()
    except bundle.BundleNotFound:
        print("  (no bundle installed: skipped)")
        return
    d1, d2 = bundle.selftest(b)
    assert max(d1, d2) < 1e-3, (d1, d2)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception as e:                                           # noqa: BLE001
                fails += 1
                print("FAIL ", name, repr(e)[:300])
    print("%d failed" % fails)
    sys.exit(1 if fails else 0)
