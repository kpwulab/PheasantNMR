"""NOEmatch-4 network (the definitions only; an optional tool). Needs torch.

Observed graph: roots (kind, X shift, H shift, strip histogram, shared fraction); edges: strip a has a peak at H_b (within- and cross-spectrum pairs, the NOE seen
from both sides), co-occurring indirect peaks, geminal CH2 / NH2 cue, H overlap. Template graph: protons (residue type, class, kind, carbon type, methyl, DSSP);
edges: proton-proton distance (RBF), same residue, sequence separation, sibling. Type mask: amide roots -> amide protons, NH roots -> side-chain NH protons,
13C roots -> CH protons. Edge-gated message passing, neighbourhood consensus, Sinkhorn with a dust-bin. The layer names must stay as they are (saved weights)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NB = 44


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load(p):
    d = np.load(p, allow_pickle=False)
    return {k: d[k] for k in d.files}


def observe(D, dev):
    roots = D["roots"].astype(np.float64)
    st = D["strips"].astype(np.float64)
    n = len(roots)
    kind = roots[:, 0].astype(int)
    X = roots[:, 1]
    Hh = roots[:, 2]
    hist = np.zeros((n, NB))
    cnt = np.zeros(n)
    sh = np.zeros(n)
    r_ = st[:, 0].astype(int)
    b_ = np.clip((st[:, 1] / 0.25).astype(int), 0, NB - 1)
    np.maximum.at(hist, (r_, b_), np.clip(st[:, 2], 0, 1.5))
    np.add.at(cnt, r_, 1)
    np.add.at(sh, r_, (st[:, 3] > 1))
    xs = np.where(kind < 2, (X - 118) / 6, (X - 40) / 20)
    x = np.concatenate([np.eye(3)[kind], np.stack([xs, (Hh - 5) / 3, cnt / 20, sh / np.maximum(cnt, 1)], 1), hist], 1)
    E = np.zeros((n, n, 7), np.float32)
    order = np.argsort(Hh)
    Hs = Hh[order]
    for q in range(len(st)):                                   # hits: strip a has a non-diagonal peak within 0.025 ppm of H_b
        a = r_[q]
        h = st[q, 1]
        if abs(h - Hh[a]) < 0.04:
            continue
        lo, hi = np.searchsorted(Hs, h - 0.025), np.searchsorted(Hs, h + 0.025)
        for b in order[lo:hi]:
            if b != a:
                E[a, b, 0] = 1
                E[a, b, 1] = max(E[a, b, 1], min(1.0, st[q, 2]))
    E[:, :, 2] = E[:, :, 0].T
    E[:, :, 3] = E[:, :, 0] * E[:, :, 2]                       # reverse, and confirmed from both sides (pair)
    key = np.round(st[:, 1] / 0.02).astype(int)                # co-occurring indirect peaks (0.02 ppm bins)
    C = np.zeros((n, n), np.float32)
    for kk in np.unique(key):
        rs = np.unique(r_[key == kk])
        if 1 < len(rs) < 40:
            C[np.ix_(rs, rs)] += 1
    np.fill_diagonal(C, 0)
    E[:, :, 4] = np.minimum(C, 6) / 6
    dX = np.abs(X[:, None] - X[None, :])
    dH = np.abs(Hh[:, None] - Hh[None, :])
    kk2 = (kind[:, None] == 2) & (kind[None, :] == 2)
    kk1 = (kind[:, None] == 1) & (kind[None, :] == 1)
    E[:, :, 5] = (kk2 & (dX < 0.15) & (dH > 0.02) & (dH < 1.0)) | (kk1 & (dX < 0.15) & (dH > 0.35) & (dH < 1.3))   # geminal CH2 / NH2 pair
    E[:, :, 6] = np.exp(-dH / 0.03)
    for c in (0, 2, 3, 4, 5):
        np.fill_diagonal(E[:, :, c], 0)
    return torch.tensor(x, dtype=torch.float32, device=dev), torch.tensor(E, device=dev)


def rbf(d, lo=1.5, hi=9.0, k=12):
    mu = torch.linspace(lo, hi, k, device=d.device)
    return torch.exp(-((d[..., None] - mu) / ((hi - lo) / k)) ** 2)


def template(D, dev):
    nd = torch.tensor(D["nodes"], device=dev).long()
    m = len(nd)
    p = torch.tensor(D["pos"], device=dev)
    x = torch.cat([F.one_hot(nd[:, 0], 20), F.one_hot(nd[:, 1], 4), F.one_hot(nd[:, 2], 3), F.one_hot(nd[:, 3], 8), nd[:, 4:5], F.one_hot(nd[:, 5], 3)], 1).float()
    d = torch.cdist(p, p)
    rid = nd[:, 6].float()
    sp = rid[None, :] - rid[:, None]
    sib = torch.zeros((m, m), device=dev)
    s = nd[:, 7]
    ok = s >= 0
    sib[torch.arange(m, device=dev)[ok], s[ok]] = 1
    E = torch.cat([rbf(d), (sp == 0).float()[..., None], torch.tanh(sp / 3)[..., None], (sp.abs() == 1).float()[..., None], sib[..., None]], -1)
    return x, E, nd[:, 2], nd[:, 7]


class MP(nn.Module):
    def __init__(s, d, de):
        super().__init__()
        s.g = nn.Sequential(nn.Linear(de, 32), nn.GELU(), nn.Linear(32, d))
        s.w = nn.Linear(d, d)
        s.u = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        s.n = nn.LayerNorm(d)

    def forward(s, h, E):
        g = torch.sigmoid(s.g(E))
        m = (g * s.w(h)[None]).sum(1) / (g.sum(1) + 1)
        return s.n(h + s.u(torch.cat([h, m], -1)))


def sinkhorn(Z, alpha, iters=40):
    n, m = Z.shape
    Zb = torch.cat([torch.cat([Z, alpha.expand(n, 1)], 1), torch.cat([alpha.expand(1, m), alpha.view(1, 1)], 1)], 0)
    lmu = torch.cat([torch.zeros(n, device=Z.device), torch.log(torch.tensor([float(m)], device=Z.device))])
    lnu = torch.cat([torch.zeros(m, device=Z.device), torch.log(torch.tensor([float(n)], device=Z.device))])
    u = torch.zeros(n + 1, device=Z.device)
    v = torch.zeros(m + 1, device=Z.device)
    for _ in range(iters):
        u = lmu - torch.logsumexp(Zb + v[None], 1)
        v = lnu - torch.logsumexp(Zb + u[:, None], 0)
    return Zb + u[:, None] + v[None]


class Net(nn.Module):
    def __init__(s, d=96, K=4, T=5):
        super().__init__()
        s.T = T
        s.pin = nn.Sequential(nn.Linear(7 + NB, d), nn.GELU(), nn.Linear(d, d))
        s.rin = nn.Sequential(nn.Linear(39, d), nn.GELU(), nn.Linear(d, d))
        s.pmp = nn.ModuleList([MP(d, 7) for _ in range(3)])
        s.rmp = nn.ModuleList([MP(d, 16) for _ in range(3)])
        s.qa, s.qb = nn.Linear(d, d), nn.Linear(d, d)
        s.ap = nn.Sequential(nn.Linear(7, 16), nn.GELU(), nn.Linear(16, K))
        s.ar = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, K))
        s.comb = nn.Sequential(nn.Linear(K + 1, 32), nn.GELU(), nn.Linear(32, 1))
        s.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(s, xp, Ep, xr, Er, mask, anchors=None):
        hp, hr = s.pin(xp), s.rin(xr)
        for l in s.pmp:
            hp = l(hp, Ep)
        for l in s.rmp:
            hr = l(hr, Er)
        Z0 = s.qa(hp) @ s.qb(hr).T / np.sqrt(hp.shape[1]) - 30.0 * (~mask)
        if anchors:                                            # known root -> proton pairs (the training used random anchors the same way)
            A = torch.tensor(anchors, device=Z0.device)
            bm = torch.zeros_like(Z0, dtype=torch.bool)
            bm[A[:, 0], :] = True
            bm[:, A[:, 1]] = True
            bonus = torch.zeros_like(Z0)
            bonus[bm] = -30.0
            bonus[A[:, 0], A[:, 1]] = 30.0
            Z0 = Z0 + bonus
        Ap = torch.sigmoid(s.ap(Ep)).permute(2, 0, 1)
        Ar = torch.sigmoid(s.ar(Er)).permute(2, 0, 1)
        Ap = Ap / (Ap.sum(2, keepdim=True) + 1)
        Ar = Ar / (Ar.sum(2, keepdim=True) + 1)
        outs = []
        Z = Z0
        for t in range(s.T):
            LP = sinkhorn(Z, s.alpha)
            outs.append(LP)
            P = LP[:-1, :-1].exp()
            Cc = torch.einsum("kab,bj,kij->kai", Ap, P, Ar) * 10
            Z = Z0 + s.comb(torch.cat([Cc.permute(1, 2, 0), Z0[..., None]], -1)).squeeze(-1)
        outs.append(sinkhorn(Z, s.alpha))
        return outs


def probabilities(case_npz: str, models: list, anchors=None):
    """(Ps (n_models, n_roots, n_nodes + 1), type mask (n_roots, n_nodes), D) of a case; ``anchors``: [[root, node], ...] fixed"""
    dev = device()
    D = load(case_npz)
    xp, Ep = observe(D, dev)
    xr, Er, kn, sib = template(D, dev)
    k = torch.tensor(D["roots"][:, 0].astype(int), device=dev)
    mask = k[:, None] == kn[None, :]
    Ps = []
    for mp in models:
        net = Net().to(dev)
        net.load_state_dict(torch.load(mp, map_location=dev, weights_only=True))
        net.eval()
        with torch.no_grad():
            Ps.append(net(xp, Ep, xr, Er, mask, anchors)[-1].exp()[:-1].cpu().numpy())
    return np.array(Ps), mask.cpu().numpy(), D
