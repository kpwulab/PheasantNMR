"""NumPy-only inference of the S2CS ensembles (no PyTorch, no gemmi): the forward pass of ``s2cs.model.S2CS`` (the graph network, ``arch="gnn"``) ported to NumPy, for use where PyTorch is not wanted (Pheasant NMR).

    from s2cs.numpy_infer import NumpyEnsemble
    ens = NumpyEnsemble("GNN_1.0M_v2r.npz")                              # made by scripts/66_export_numpy.py from a pack of 60_pack_ensemble.py
    mu, sigma = ens.predict_arrays(aa, xyz, amask, bfac, lane=0)     # [L, n_atoms] ppm each; same arguments and result as ``s2cs.predict.Ensemble.predict_arrays``
    res, mu, sigma = ens.predict_atoms(atoms, source="crystal", ph=None, temp=None, chain=None)   # atoms: (chain, residue number, residue name, atom name, (x, y, z), bfactor) of one structure

The result agrees with the PyTorch model to about 1e-4 ppm (``scripts/66_export_numpy.py --check``). The weights file is a plain .npz (the weights of every member + a JSON line with the architecture).
"""
import json

import numpy as np

from . import resfeat
from .atoms import AA20, ATOM14, RENAME, SLOT

N_RBF = 12
RF_DIM = 13
RING_TYPES = [{"F": ("CG", "CD1", "CE1", "CZ", "CE2", "CD2"), "Y": ("CG", "CD1", "CE1", "CZ", "CE2", "CD2")}, {"W": ("CG", "CD1", "NE1", "CE2", "CD2", None)},
              {"W": ("CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3")}, {"H": ("CG", "ND1", "CE1", "NE2", "CD2", None)}]
RING_SLOTS = np.full((len(RING_TYPES), 21, 6), -1, np.int64)
for _t, _d in enumerate(RING_TYPES):
    for _c, _names in _d.items():
        for _k, _nm in enumerate(_names):
            if _nm is not None:
                RING_SLOTS[_t, AA20.index(_c), _k] = SLOT[_c][_nm]
CHI1_G = np.full(21, -1, np.int64)
CHI2_D = np.full(21, -1, np.int64)
for _c in AA20:
    _a = AA20.index(_c)
    for _nm in ("CG", "CG1", "SG", "OG", "OG1"):
        if _nm in SLOT[_c]:
            CHI1_G[_a] = SLOT[_c][_nm]
            break
    for _nm in ("CD", "CD1", "SD", "OD1", "ND1", "OE1"):
        if _nm in SLOT[_c] and _c not in "VTSCAG":
            CHI2_D[_a] = SLOT[_c][_nm]
            break
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
         "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}


# ------------------------------------------------------------------ small ops
def _erf(x):
    """Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7)"""
    s = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x * 0.70710678118654752).astype(x.dtype))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def layer_norm(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def norm(v, eps=1e-12):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = norm(b1)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    return np.arctan2((np.cross(b1n, v) * w).sum(-1), (v * w).sum(-1))


def virtual_cb(xyz):
    n, ca, c = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    b, cc = ca - n, c - ca
    return -0.58273431 * np.cross(b, cc) + 0.56802827 * b - 0.54067466 * cc + ca


def local_frame(xyz):
    n, ca, c = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    e1 = norm(c - ca)
    u = n - ca
    e2 = norm(u - (u * e1).sum(-1, keepdims=True) * e1)
    return np.stack([e1, e2, np.cross(e1, e2)], -2)                                        # [L, 3 axes, 3]


def pick(xyz, amask, slot):
    s = np.maximum(slot, 0)
    pos = xyz[np.arange(len(xyz)), s]
    ok = amask[np.arange(len(xyz)), s] & (slot >= 0)
    return pos, ok


def ring_current(aa, xyz, amask, valid, targets, reach=15.0, chunk=96):
    """[L_target, T, 4]: point-dipole ring-current term of every aromatic ring on every target position (x10); the targets are taken ``chunk`` residues at a time (memory: L x chunk x T x 3 numbers)"""
    out = []
    for t in range(len(RING_TYPES)):
        sl = RING_SLOTS[t][aa]
        pts, ok = [], []
        for k in range(6):
            p, o = pick(xyz, amask, sl[:, k])
            pts.append(p)
            ok.append(o | (sl[:, k] < 0))
        pts = np.stack(pts, 1)
        present = np.stack([sl[:, k] >= 0 for k in range(6)], 1)
        full = np.all(np.stack(ok, 1), 1) & (present.sum(1) >= 5) & valid
        w = present.astype(np.float32)[..., None]
        cen = (pts * w).sum(1) / np.maximum(w.sum(1), 1)
        r = (pts - cen[:, None]) * w
        nrm = np.zeros_like(cen)
        for k in range(6):
            nrm += np.cross(r[:, k], r[:, (k + 1) % 6]) * (present[:, k] & present[:, (k + 1) % 6]).astype(np.float32)[:, None]
        nrm = norm(nrm)
        res = np.zeros((len(targets), targets.shape[1]), np.float32)
        use = np.where(full)[0]                                                              # only the residues that have a complete ring are sources
        if len(use):
            for a in range(0, len(targets), chunk):
                v = targets[a:a + chunk, None] - cen[None, use, None]                         # [chunk, rings, T, 3]
                d2 = (v ** 2).sum(-1)
                cos2 = ((v * nrm[None, use, None, :]).sum(-1)) ** 2 / (d2 + 1e-6)
                f = (1 - 3 * cos2) / (d2 + 1.0) ** 1.5
                res[a:a + chunk] = (f * (d2 < reach ** 2)).sum(1) * 10.0
        out.append(res)
    return np.stack(out, -1)


def target_positions(xyz, link_prev, cb):
    n, ca, c = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    cprev = np.roll(c, 1, 0)
    u = norm(n - cprev) + norm(n - ca)
    h = n + 1.01 * norm(u)
    ha = ca - 1.09 * norm(norm(n - ca) + norm(c - ca) + norm(cb - ca))
    h = np.where(link_prev[:, None], h, n)
    return np.stack([h, ha, n, c, ca, cb], 1)


def env_features(xyz, cb, valid):
    L = len(valid)
    ok = valid[:, None] & valid[None]
    near = np.abs(np.arange(L)[:, None] - np.arange(L)[None]) < 2
    dcb = np.where(~ok | near, 1e4, np.linalg.norm(cb[:, None] - cb[None], axis=-1))
    n8, n12 = (dcb < 8.0).sum(-1) / 10.0, (dcb < 12.0).sum(-1) / 20.0
    dno = np.where(~ok | near, 1e4, np.linalg.norm(xyz[:, None, 0] - xyz[None, :, 3], axis=-1))
    d_n = np.clip(dno.min(1), 2.2, 8.0)
    d_o = np.clip(dno.min(0), 2.2, 8.0)
    c_n, c_o = (dno < 3.5).sum(1), (dno < 3.5).sum(0)
    return np.stack([n8, n12, 1.0 / d_n, 1.0 / d_o, c_n, c_o, (n12 < 0.3)], -1).astype(np.float32)


# ------------------------------------------------------------------ one member
class Member:
    def __init__(self, W, args, n_out):
        if args.get("arch", "gnn") != "gnn":
            raise NotImplementedError("only the graph network is ported")
        self.W, self.n_out = W, n_out
        self.sc, self.env, self.cond, self.rf = args.get("sc", 0), args.get("env", 0), args.get("cond", 0), args.get("rf", 0)
        self.layers = args["layers"]
        keep = np.ones(RF_DIM, np.float32)
        for ch, cols in ("c", [0]), ("o", [1, 2, 3]), ("e", [4, 5, 6, 7]), ("f", [8, 9, 10]), ("s", [11, 12]):
            if ch in args.get("rf_drop", ""):
                keep[cols] = 0.0
        self.rf_keep = keep

    def lin(self, x, name):
        return x @ self.W[name + ".weight"].T + self.W[name + ".bias"]

    def forward(self, aa, xyz, amask, bfac, lane, valid, cond, extra):
        W = self.W
        L = len(aa)
        cb = virtual_cb(xyz)
        npt = 5 + (1 if self.sc >= 1 else 0)
        pts = np.concatenate([xyz[:, :4], cb[:, None]], 1)
        fr = local_frame(xyz)
        phi = dihedral(np.roll(xyz[:, 2], 1, 0), xyz[:, 0], xyz[:, 1], xyz[:, 2])
        psi = dihedral(xyz[:, 0], xyz[:, 1], xyz[:, 2], np.roll(xyz[:, 0], -1, 0))
        link_prev = np.zeros(L, bool)
        link_prev[1:] = np.linalg.norm(xyz[1:, 0] - xyz[:-1, 2], axis=-1) < 2.0
        link_next = np.zeros(L, bool)
        link_next[:-1] = link_prev[1:]
        phi, psi = phi * link_prev, psi * link_next
        feats = [np.stack([np.sin(phi), np.cos(phi), np.sin(psi), np.cos(psi), np.clip(bfac, 0, 200) / 100.0], -1)]
        if self.sc >= 1:
            g, og = pick(xyz, amask, CHI1_G[aa])
            dl, od = pick(xyz, amask, CHI2_D[aa])
            chi1 = dihedral(xyz[:, 0], xyz[:, 1], cb, g)
            chi2 = dihedral(xyz[:, 1], cb, g, dl)
            ogf, odf = og.astype(np.float32), (od & og).astype(np.float32)
            feats.append(np.stack([np.sin(chi1) * ogf, np.cos(chi1) * ogf, np.sin(chi2) * odf, np.cos(chi2) * odf, ogf, odf], -1))
            sw = amask[:, 4:].astype(np.float32)[..., None]
            scc = (xyz[:, 4:] * sw).sum(1) / np.maximum(sw.sum(1), 1)
            scc = np.where((sw.sum(1) > 0), scc, cb)
            pts = np.concatenate([pts, scc[:, None]], 1)
        if self.sc >= 2:
            feats.append(ring_current(aa, xyz, amask, valid, target_positions(xyz, link_prev, cb)).reshape(L, -1))
        if self.sc >= 3:
            loc = np.einsum("lca,lja->ljc", fr, (xyz - xyz[:, 1:2]) * amask[..., None]) / 5.0
            feats.append((loc * amask[..., None]).reshape(L, -1))
            rc = ring_current(aa, xyz, amask, valid, xyz * amask[..., None])
            feats.append((rc * amask[..., None]).reshape(L, -1))
        if self.cond:
            feats.append(np.repeat(cond[None], L, 0))
        if self.rf:
            feats.append(extra * self.rf_keep)
        if self.env:
            feats.append(env_features(xyz, cb, valid))
        node = np.concatenate(feats, -1).astype(np.float32)
        h = W["aa.weight"][aa] + W["lane.weight"][lane][None] + self.lin(gelu(self.lin(node, "node_in.0")), "node_in.2")
        dcb = np.linalg.norm(cb[:, None] - cb[None], axis=-1)
        ok = valid[:, None] & valid[None]
        dcb = np.where(~ok | np.eye(L, dtype=bool), 1e4, dcb)
        k = min(32, L - 1) if L > 1 else 1
        part = np.argpartition(dcb, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(dcb, part, 1), axis=1, kind="stable")
        idx = np.take_along_axis(part, order, 1)
        dk = np.take_along_axis(dcb, idx, 1)
        nmask = (dk < 1e3).astype(np.float32)
        pj = pts.reshape(L, npt * 3)[idx].reshape(L, k, npt, 3)
        dist = np.linalg.norm(pts[:, None, :, None, :] - pj[:, :, None, :, :], axis=-1).reshape(L, k, npt * npt)
        dvec = pj[:, :, 1] - xyz[:, 1][:, None]
        loc = np.einsum("lca,lka->lkc", fr, dvec) / 10.0
        pos = np.arange(L)
        rel = np.clip(idx - pos[:, None], -32, 32) + 32
        far = (np.abs(idx - pos[:, None]) > 32).astype(np.float32)[..., None]
        mu = np.linspace(2.0, 22.0, N_RBF, dtype=np.float32)
        s = (22.0 - 2.0) / N_RBF
        rb = np.exp(-(((dist[..., None] - mu) / s) ** 2)).reshape(L, k, -1)
        e = self.lin(gelu(self.lin(np.concatenate([rb, loc, far], -1).astype(np.float32), "edge_in.0")), "edge_in.2") + W["sep.weight"][rel] + W["aa_edge.weight"][aa][idx]
        for i in range(self.layers):
            p = "layers.%d." % i
            hj = h[idx]
            x = np.concatenate([np.repeat(h[:, None], k, 1), hj, e], -1)
            m = self.lin(gelu(self.lin(x, p + "msg.0")), p + "msg.2") * sigmoid(self.lin(x, p + "gate")) * nmask[..., None]
            agg = m.sum(1) / np.maximum(nmask.sum(1, keepdims=True), 1)
            h = layer_norm(h + self.lin(gelu(self.lin(np.concatenate([h, agg], -1), p + "upd.0")), p + "upd.2"), W[p + "n1.weight"], W[p + "n1.bias"])
            h = layer_norm(h, W[p + "n2.weight"], W[p + "n2.bias"])
        wc = W["conv.weight"][:, 0, :]                                                      # depth-wise, kernel 7, padding 3
        hp = np.pad(h, ((3, 3), (0, 0)))
        conv = sum(hp[j:j + L] * wc[:, j] for j in range(7)) + W["conv.bias"]
        h = h + conv
        out = self.lin(gelu(self.lin(layer_norm(h, W["head.0.weight"], W["head.0.bias"]), "head.1")), "head.3")
        return out[:, :self.n_out], np.clip(out[:, self.n_out:], -6, 4)


# ------------------------------------------------------------------ the ensemble
class NumpyEnsemble:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        self.name, self.kind, self.atoms = meta["name"], meta["kind"], meta["atoms"]
        self.med, self.sd = z["med"].astype(np.float32), z["sd"].astype(np.float32)
        self.members = []
        for i, a in enumerate(meta["members"]):
            W = {k.split("|", 1)[1]: z[k] for k in z.files if k.startswith("m%d|" % i)}
            self.members.append(Member(W, a, len(self.atoms)))
        self.n_params = int(meta.get("n_params", 0))

    def predict_arrays(self, aa, xyz, amask, bfac, lane, members=False, ph=None, temp=None, cys_state=None):
        aa = np.asarray(aa, np.int64)
        L = len(aa)
        am = np.asarray(amask, bool)
        valid = am[:, :3].all(-1)
        x = np.nan_to_num(np.asarray(xyz, np.float32)) * am[..., None]
        x = np.where(valid[:, None, None], x, np.zeros_like(x) + (np.arange(L, dtype=np.float32) * 10.0)[:, None, None])
        bf = np.nan_to_num(np.asarray(bfac, np.float32), nan=50.0)
        kp, kt = ph is not None and np.isfinite(ph), temp is not None and np.isfinite(temp)
        cond = np.array([(ph - 6.5) / 1.5 if kp else 0.0, (temp - 298.0) / 10.0 if kt else 0.0, float(kp), float(kt)], np.float32)
        extra = np.zeros((L, RF_DIM), np.float32)
        if any(m.rf for m in self.members):
            extra[:, :11] = resfeat.compute(aa, np.asarray(xyz), am)
            for i, ox in (cys_state or {}).items():
                extra[i, 11], extra[i, 12] = 1.0, float(ox)
        mus, sigs = [], []
        for m in self.members:
            mu, ls = m.forward(aa, x, am, bf, int(lane), valid, cond, extra)
            mus.append(mu * self.sd + self.med[aa])
            sigs.append(np.exp(ls) * self.sd)
        mus, sigs = np.stack(mus), np.stack(sigs)
        mu = mus.mean(0)
        sigma = np.sqrt((sigs ** 2).mean(0) + mus.var(0))
        return (mu, sigma, mus) if members else (mu, sigma)

    def predict_atoms(self, atoms, source="crystal", ph=None, temp=None, chain=None, cys_state=None):
        """atoms: iterable of (chain, residue number, residue name, atom name, (x, y, z), bfactor) of ONE model; the first peptide chain (or ``chain``) is predicted.
        -> ([(residue number, residue name)], mu, sigma)"""
        res, order, ch0 = {}, [], None
        for ch, num, name, atom, xyz, b in atoms:
            if THREE.get(str(name).upper()) is None:
                continue
            if ch0 is None:
                ch0 = ch
            if (chain or ch0) != ch:
                continue
            key = (ch, num)
            if key not in res:
                res[key] = dict(num=num, name=str(name).upper(), atoms={}, b=None)
                order.append(key)
            a = RENAME.get(atom, atom)
            if a is not None and a not in res[key]["atoms"]:
                res[key]["atoms"][a] = xyz
                if a == "CA":
                    res[key]["b"] = b
        n = len(order)
        aa = np.full(n, 20, np.int64)
        xyz = np.full((n, 14, 3), np.nan, np.float32)
        am = np.zeros((n, 14), bool)
        bf = np.full(n, np.nan, np.float32)
        for i, key in enumerate(order):
            r = res[key]
            letter = THREE[r["name"]]
            aa[i] = AA20.index(letter)
            for a, p in r["atoms"].items():
                j = SLOT[letter].get(a)
                if j is not None:
                    xyz[i, j], am[i, j] = p, True
            if r["b"] is not None:
                bf[i] = r["b"]
        if source == "boltz" and np.nanmax(bf) <= 1.0:
            bf = bf * 100.0
        if isinstance(cys_state, str):                                                       # a mode for every Cys of the chain: "ss" (oxidised when SG is bonded to another SG in the structure, else reduced), "reduced", "oxidised"
            from .disulfide import cys_ss_flags
            cidx = np.where(aa == AA20.index("C"))[0]
            ssf = cys_ss_flags(aa, xyz, am) if cys_state == "ss" else None
            cys_state = {int(i): (int(ssf[i]) if ssf is not None else int(cys_state == "oxidised")) for i in cidx}
        elif cys_state:                                                                       # {residue number: 1 oxidised / 0 reduced}
            pos = {res[k]["num"]: i for i, k in enumerate(order)}
            cys_state = {pos[n]: ox for n, ox in cys_state.items() if n in pos}
        mu, sigma = self.predict_arrays(aa, xyz, am, bf, {"crystal": 0, "boltz": 1, "nmr": 2}[source], ph=ph, temp=temp, cys_state=cys_state)
        return [(res[k]["num"], res[k]["name"]) for k in order], mu, sigma
