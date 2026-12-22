"""The trained CNN ensemble in numpy: sequence + backbone shifts -> secondary structure and phi/psi probabilities.

The network (4 residual layers of depthwise convolution + feed-forward, hidden size 256, receptive field = sum of the kernel half-widths)
was trained with PyTorch; this is its forward pass in numpy, checked against the torch ensemble (largest difference 1.4e-7 in the
probabilities, see ``bundle.selftest``).  Inputs: ``aa`` residue types (0-19 in ``AA20`` order, 20 = unknown) and ``X`` [L, 6] backbone shifts
in the order ``ATOMS`` (NaN = missing).
"""
from __future__ import annotations

import math

import numpy as np

try:                                            # scipy gives the exact error function; the polynomial below is the fallback
    from scipy.special import erf as _erf
except Exception:                               # pragma: no cover
    _erf = None

AA20 = "ACDEFGHIKLMNPQRSTVWY"
ATOMS = ["H", "HA", "N", "C", "CA", "CB"]
NB = 36                                          # the phi/psi grid: 36 x 36 cells of 10 degrees, centres at -175 ... 175
CEN = -175.0 + 10.0 * np.arange(NB)


def circ(a, b):
    """signed angular difference a - b in degrees, in [-180, 180)"""
    return (a - b + 180.0) % 360.0 - 180.0


def erf(x):
    if _erf is not None:
        return _erf(x)
    s = np.sign(x); a = np.abs(x)                # Abramowitz-Stegun 7.1.26, abs. error < 1.5e-7
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def layer_norm(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def dwconv(h, w, b, k):
    """depthwise Conv1d, kernel 2k+1, zero padding, along the residues; h [L, H], w [H, 1, 2k+1]"""
    L = h.shape[0]
    hp = np.pad(h, ((k, k), (0, 0)))
    y = np.zeros_like(h)
    for j in range(2 * k + 1):
        y += hp[j:j + L] * w[:, 0, j][None, :]
    return y + b


def features(aa, X, med, scale):
    """secondary shifts (shift minus the median of the residue type) in robust units, clipped to +-6, plus a mask of what is present: [L, 12]"""
    Z = (X - med[aa]) / scale
    miss = np.isnan(Z)
    Z = np.where(miss, 0.0, np.clip(Z, -6, 6))
    return np.concatenate([Z, (~miss).astype(np.float64)], 1)


def positions(L):
    i = np.arange(L)
    return np.stack([np.minimum(i, 10) / 10.0, np.minimum(L - 1 - i, 10) / 10.0], 1)


def forward_one(m, ks, aa, pos, feat):
    """one network: (secondary-structure probabilities [L, 3] in the order loop, helix, strand; phi/psi probabilities [L, 1296])"""
    x = m["emb.weight"][aa] + pos @ m["pos.weight"].T + m["pos.bias"]
    x = x + feat @ m["shift.weight"].T + m["shift.bias"]
    for i, k in enumerate(ks):
        p = "layers.%d." % i
        if k > 0:
            h = layer_norm(x, m[p + "ln1.weight"], m[p + "ln1.bias"])
            y = dwconv(h, m[p + "dw.weight"], m[p + "dw.bias"], k)
            x = x + gelu(y) @ m[p + "pw.weight"].T + m[p + "pw.bias"]
        h = layer_norm(x, m[p + "ln2.weight"], m[p + "ln2.bias"])
        x = x + gelu(h @ m[p + "ffn.0.weight"].T + m[p + "ffn.0.bias"]) @ m[p + "ffn.2.weight"].T + m[p + "ffn.2.bias"]
    x = layer_norm(x, m["ln.weight"], m["ln.bias"])
    return softmax(x @ m["ss.weight"].T + m["ss.bias"]), softmax(x @ m["ra.weight"].T + m["ra.bias"])


def ensemble(bundle, aa, X):
    """mean over the networks of the bundle: (ss [L, 3], phi/psi [L, 1296])"""
    L = len(aa)
    pos = positions(L)
    feat = features(aa, X, bundle.med, bundle.scale)
    Ps = Pr = 0
    for m in bundle.models:
        a, r = forward_one(m, bundle.ks, aa, pos, feat)
        Ps = Ps + a
        Pr = Pr + r
    n = len(bundle.models)
    return Ps / n, Pr / n


def hidden_ss(bundle, aa, pos, feat, i):
    """secondary-structure probabilities of residue i when its own shifts are hidden (sequence and the neighbours' shifts only).  Exact: the
    receptive field is the sum of the kernel half-widths, so a window of that size on each side reproduces the full computation."""
    ks = bundle.ks
    R = sum(ks)
    lo, hi = max(0, i - R), min(len(aa), i + R + 1)
    f = feat[lo:hi].copy()
    f[i - lo] = 0.0
    s = 0
    for m in bundle.models:
        s = s + forward_one(m, ks, aa[lo:hi], pos[lo:hi], f)[0][i - lo]
    return s / len(bundle.models)
