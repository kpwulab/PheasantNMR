"""Bruker TopSpin reader (acqus / ser / fid), directly from the raw files.

Handles DTYPA (0 int32, 1 float32, 2 float64), BYTORDA, 1024-byte row padding,
the digital-filter group delay, and echo-antiecho / States / TPPI pairing for
the 2D indirect dimension.  NUS and >2D are not handled yet.
"""
from __future__ import annotations

import os
import re
import numpy as np

from .core import Axis, Spectrum


def read_jcamp(path: str) -> dict:
    """Parse a Bruker JCAMP-style parameter file into a flat dict."""
    out, key, buf = {}, None, []

    def flush():
        if key is not None:
            out[key] = _convert(" ".join(buf).strip())

    with open(path, "r", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("$$") or line.startswith("##END"):
                continue
            m = re.match(r"##\$?([^=]+)=\s*(.*)", line)
            if m:
                flush()
                key, buf = m.group(1).strip(), [m.group(2)]
            elif key is not None:
                buf.append(line.strip())
    flush()
    return out


def _convert(val: str):
    if val.startswith("(") and ")" in val:  # array header like (0..63)
        val = val[val.index(")") + 1:].strip()
    if val.startswith("<") and val.endswith(">"):
        return val[1:-1]
    toks = val.split()
    try:
        nums = [float(t) for t in toks]
    except ValueError:
        return val
    if len(nums) == 1:
        n = nums[0]
        return int(n) if n.is_integer() and "." not in toks[0] and "e" not in toks[0].lower() else n
    return nums


def _dtype(acqus: dict) -> np.dtype:
    code = int(acqus.get("DTYPA", 0))
    endian = ">" if int(acqus.get("BYTORDA", 0)) == 1 else "<"
    return np.dtype({0: "i4", 1: "f4", 2: "f8"}[code]).newbyteorder(endian)


def digital_filter_delay(acqus: dict) -> float:
    """Group delay in complex points (GRPDLY if present, else 0)."""
    g = acqus.get("GRPDLY", -1)
    return float(g) if g is not None and g > 0 else 0.0


def remove_group_delay(fid: np.ndarray, grpdly: float) -> np.ndarray:
    """Circularly advance each FID by ``grpdly`` points (exact for fractions),
    then drop the wrapped filter tail so only valid points remain."""
    if grpdly <= 0:
        return fid
    n = fid.shape[-1]
    k = np.fft.fftfreq(n)
    spec = np.fft.fft(fid, axis=-1) * np.exp(2j * np.pi * k * grpdly)
    out = np.fft.ifft(spec, axis=-1)
    return out[..., : n - int(np.ceil(grpdly))]


def read_ser(expdir: str, dim2: bool = True) -> tuple[np.ndarray, dict, dict]:
    acqus = read_jcamp(os.path.join(expdir, "acqus"))
    acqu2s = read_jcamp(os.path.join(expdir, "acqu2s")) if dim2 and os.path.exists(os.path.join(expdir, "acqu2s")) else {}
    if acqu2s and int(acqu2s.get("TD", 0) or 0) <= 1 and os.path.exists(os.path.join(expdir, "acqu3s")):
        # a 3D of which only the third file's dimension was acquired (a 2D plane, TD 2048 x 1 x 128): its nucleus, spectral width, carrier and
        # acquisition mode are in acqu3s, not in acqu2s (which would give the wrong nucleus and ppm scale)
        a3 = read_jcamp(os.path.join(expdir, "acqu3s"))
        if int(a3.get("TD", 0) or 0) > 1:
            acqu2s = a3
    fname = "ser" if os.path.exists(os.path.join(expdir, "ser")) else "fid"
    dt = _dtype(acqus)
    td = int(acqus["TD"])
    raw = np.fromfile(os.path.join(expdir, fname), dtype=dt)
    # rows are padded to a multiple of 1024 bytes
    row_bytes = td * dt.itemsize
    padded = -(-row_bytes // 1024) * 1024
    row_words = padded // dt.itemsize
    nrows = raw.size // row_words
    raw = raw[: nrows * row_words].reshape(nrows, row_words)[:, :td].astype(np.float64)
    cplx = raw[:, 0::2] + 1j * raw[:, 1::2]
    return cplx, acqus, acqu2s


_NUC = re.compile(r"(\d+)([A-Za-z]+)")


def _label(nuc: str) -> str:
    m = _NUC.search(nuc or "")
    return f"{m.group(1)}{m.group(2)}" if m else (nuc or "")


def is_ipap(expdir: str) -> bool:
    """IPAP data: an IPAP pulse program whose ``ser`` holds twice the F1 increments (two interleaved
    spin-state FIDs per quadrature row)."""
    try:
        acqus = read_jcamp(os.path.join(expdir, "acqus"))
        acqu2s = read_jcamp(os.path.join(expdir, "acqu2s"))
    except OSError:
        return False
    name = str(acqus.get("PULPROG", "")).lower()
    if "ipap" not in name and "iap" not in name:
        return False
    fname = os.path.join(expdir, "ser")
    if not os.path.exists(fname) or not acqu2s:
        return False
    dt = _dtype(acqus)
    padded = -(-int(acqus["TD"]) * dt.itemsize // 1024) * 1024
    return os.path.getsize(fname) // padded == 2 * int(acqu2s.get("TD", 0))


LIST_NAMES = ("vdlist", "vclist", "vplist", "vtlist", "valist", "fq1list", "fq2list", "fq3list")
_TIME_LISTS = ("vdlist", "vplist")          # lists of times (m / u / s suffix -> milliseconds)


def read_list(path: str, kind: str = "") -> list:
    """Values of a Bruker list file. ``kind`` is the list type (``vdlist`` ...; default: the file name): vdlist and vplist hold
    times with an m / u / s suffix (-> milliseconds); a value **without a suffix is read as seconds**; vclist holds loop counters; the others plain numbers."""
    kind = kind or os.path.basename(path)
    out = []
    for tok in open(path, errors="replace").read().split():
        m = re.fullmatch(r"([-+0-9.eE]+)([mnus]?)", tok)
        if not m:
            continue
        v, u = float(m.group(1)), m.group(2)
        out.append(v * {"": 1e3, "m": 1.0, "u": 1e-3, "n": 1e-6, "s": 1e3}[u] if kind in _TIME_LISTS else v)
    return out


def list_has_unitless_times(path: str, kind: str = "") -> bool:
    """True when a time list (vdlist, vplist) has values without an m / u / s suffix; ``read_list`` reads them as **seconds** (a T1 list of ``0.010 0.960 1.200``
    is seconds; read as ms it would be 0.01 ms). The unit is not stored anywhere else, so the pages say so."""
    kind = kind or os.path.basename(path)
    if kind not in _TIME_LISTS:
        return False
    for tok in open(path, errors="replace").read().split():
        m = re.fullmatch(r"([-+0-9.eE]+)([mnus]?)", tok)
        if m and not m.group(2):
            return True
    return False


def list_path(expdir: str, name: str):
    """Where the list ``name`` (``vdlist`` ...) of this experiment is: a file of that name in the experiment folder, or the list in use
    (``acqus`` VDLIST etc.) in TopSpin's ``lists/vd/<name>`` folder."""
    p = os.path.join(expdir, name)
    if os.path.isfile(p):
        return p
    try:
        ref = str(read_jcamp(os.path.join(expdir, "acqus")).get(name.upper(), "") or "").strip()
    except OSError:
        return None
    q = os.path.join(expdir, "lists", name[:-4], ref) if ref else ""
    return q if q and os.path.isfile(q) else None


def list_files(expdir: str) -> dict:
    """The list files of an experiment, as {name: values}; times in ms."""
    out = {}
    for n in LIST_NAMES:
        p = list_path(expdir, n)
        if p:
            out[n] = read_list(p, n)
    return out


def counter_times(expdir: str, counters: list):
    """Times (ms) for the loop counters of a vclist, from a two-column text file of (counter, time in s) whose name contains
    "time" (for example ``T2-time``) in the experiment folder; None when there is no such file or a counter is missing."""
    try:
        names = [f for f in os.listdir(expdir) if "time" in f.lower() and os.path.isfile(os.path.join(expdir, f))]
    except OSError:
        return None
    for fn in names:
        try:
            rows = [ln.split() for ln in open(os.path.join(expdir, fn), errors="replace").read().splitlines() if ln.strip()]
            mp = {float(r[0]): float(r[1]) * 1000.0 for r in rows if len(r) >= 2}
        except (ValueError, OSError):
            continue
        if mp and all(float(c) in mp for c in counters):
            return [mp[float(c)] for c in counters]
    return None


def loop_delay(expdir: str):
    """The delay of one loop that the pulse program documents (``;d31: length of single cpmg loop``) as dict(name, ms, description), or None. A loop-counter
    list (vclist) times this delay is the delay of each plane of a relaxation series; it is a derived value (the pulse program is only read, not run)."""
    try:
        from .expinfo import delays
        for d in delays(expdir)["all"]:
            if d["name"].startswith("d") and d["value"] and re.search(r"length of (a |one |single )?.*loop|loop delay|loop time", d["description"], re.I):
                return dict(name=d["name"], ms=float(d["value"]) * 1e3, description=d["description"])
    except Exception:
        return None
    return None


def series_layout(expdir: str) -> dict:
    """Is the ``ser`` a stack of several 2D planes (pseudo-3D / interleaved series)? The plane count comes from the list files
    (one value per plane, also those in ``lists/vd|vc/...``) or from the size of the third dimension (``acqu3s`` TD) when the rows
    fit; returns dict(rows, rows_per_plane, nplanes, source, values, unit) with nplanes = 1 when nothing indicates a stack. ``values``
    are delays in ms (``unit`` "ms") or, for loop counters without a time file, the counters (``unit`` "counts").
    The row layout (planes one after the other or interleaved) cannot be read from the parameters: see ``guess_plane_layout``."""
    acqus = read_jcamp(os.path.join(expdir, "acqus"))
    acqu2s = read_jcamp(os.path.join(expdir, "acqu2s")) if os.path.exists(os.path.join(expdir, "acqu2s")) else {}
    acqu3s = read_jcamp(os.path.join(expdir, "acqu3s")) if os.path.exists(os.path.join(expdir, "acqu3s")) else {}
    dt = _dtype(acqus)
    padded = -(-int(acqus["TD"]) * dt.itemsize // 1024) * 1024
    rows = os.path.getsize(os.path.join(expdir, "ser")) // padded if os.path.exists(os.path.join(expdir, "ser")) else 0
    td2, td3 = int(acqu2s.get("TD", 0) or 0), int(acqu3s.get("TD", 0) or 0)
    out = dict(rows=rows, f1_td=td2, nplanes=1, source=None, values=None, rows_per_plane=rows, unit=None)
    ok = lambda n: n > 1 and rows % n == 0 and (rows // n) % 2 == 0 and rows // n >= 8
    out["unused_lists"] = []
    for name, vals in list_files(expdir).items():
        n = len(vals)
        if ok(n) and (not td3 or n == td3):          # a list that disagrees with the size of the 3rd dimension is not the plane list
            out.update(nplanes=n, source=name, values=vals, rows_per_plane=rows // n, unit="ms" if name in _TIME_LISTS else "counts")
            if name == "vclist":
                t = counter_times(expdir, vals)
                if t:
                    out.update(values=t, unit="ms")
                else:
                    ld = loop_delay(expdir)          # no time file: counter x the documented loop delay (a derived value, say so)
                    if ld:
                        out.update(values=[c * ld["ms"] for c in vals], unit="ms", derived=dict(ld, counters=vals))
            break
        out["unused_lists"].append(dict(name=name, n=n))
    if out["nplanes"] == 1 and ok(td3) and td2 and rows == td2 * td3:
        out.update(nplanes=td3, source="TD of the 3rd dimension", rows_per_plane=rows // td3)
    if out["source"] == "TD of the 3rd dimension":
        out["list_mismatch"] = [u for u in out["unused_lists"] if u["n"] != out["nplanes"]]
    return out


def series_delay_note(expdir: str, nplanes: int):
    """What the user must know about the delays of a stack of planes (relaxation: T1, T2, ...): dict(level "ok" | "warn", text), or None for a stack that is
    not a delay series (a 3D whose planes are an ordinary dimension). Nothing is guessed: ok only when a list was found whose number of values equals the
    number of planes; a list that does not fit, a list that ``acqus`` names but the folder does not hold (older TopSpin does not always keep it there), or
    no list at all is a warning, because then the time of each plane is not known."""
    try:
        a1 = read_jcamp(os.path.join(expdir, "acqus"))
    except OSError:
        return None
    sl = series_layout(expdir)
    named = {n: str(a1.get(n.upper(), "") or "").strip("<> ") for n in ("vdlist", "vclist", "vplist")}
    named = {n: v for n, v in named.items() if v and re.fullmatch(r"[\w.\-]+", v) and v.lower() != "off"}
    prog = str(a1.get("PULPROG", "")).lower()
    delay_like = (int(a1.get("NBL", 1) or 1) > 1 or bool(list_files(expdir))
                  or bool(re.search(r"(?<![a-z])t[12](?![a-z])|hsqct[12]|t1rho|t2rho|relax|cpmg", prog)))
    if not delay_like or nplanes < 2:
        return None
    if sl.get("values") and len(sl["values"]) == nplanes and sl.get("source") in LIST_NAMES:
        p = list_path(expdir, sl["source"])
        where = "the experiment folder" if p and os.path.dirname(p) == os.path.abspath(expdir).rstrip("/") else "lists/"
        txt = f"Delays: {sl['source']} found in {where}, {len(sl['values'])} values for {nplanes} planes."
        if p and list_has_unitless_times(p, sl["source"]):
            txt += " The values have no unit (m, u, s): they are read as seconds. If they are not, change the delays in the Relaxation tab."
        if sl.get("derived"):
            d = sl["derived"]
            txt += f" They are loop counters; the times are derived: counter x {d['name']} ({d['ms']:g} ms, \"{d['description']}\"). Check that against your pulse program."
        elif sl.get("unit") == "counts":
            txt += " They are loop counters, the folder has no time file and the pulse program documents no loop delay: the planes are labelled with counters, not with times."
        return dict(level="ok", text=txt)
    bad = sl.get("list_mismatch") or sl.get("unused_lists") or []
    if bad:
        u = bad[0]
        return dict(level="warn", text=f"Delays unknown: the {u['name']} in this folder has {u['n']} values but {nplanes} planes were acquired, so it is not the list that was used"
                                      + (f" (acqus names {', '.join(named.values())})" if named else "") + ". Older TopSpin does not always keep the list with the data: find the list that was used.")
    if named:
        return dict(level="warn", text=f"Delays unknown: acqus names {', '.join(f'{n.upper()} = {v}' for n, v in named.items())} but no such list is in this folder. "
                                       "Older TopSpin does not always keep the list with the data: find it, or the planes cannot be given a time.")
    return dict(level="warn", text=f"Delays unknown: no delay list (vdlist, vclist, ...) was found for these {nplanes} planes.")


def _plane_rows(c, n, k, layout):
    m = c.shape[0] // n
    return c[k * m:(k + 1) * m] if layout == 1 else c[k::n]


def guess_plane_layout(expdir: str, nplanes: int, sample: int = 5) -> dict:
    """Are the planes stored one after the other (layout 1) or interleaved (layout 2: plane k = rows k, k + n, k + 2n ...)?

    0. ``NBL`` in acqus equal to the number of planes: interleaved (certain).
    1. With a delay list (relaxation, temperature ... series) the plane signal varies smoothly with the list value when the planes are
       assembled correctly, and not otherwise: the layout whose plane intensities correlate best (Spearman) with the list values wins.
       (32 relaxation stacks of the laboratory: rho -0.8 to -1.00 for the interleaved layout in 25 of them, all of them interleaved.)
       This comes before the rule ``NBL 1 and TD3 = planes``, which is wrong for the relaxation experiments (TD3 = 12, NBL 1, interleaved).
    1b. No clear delay test, a ``hsqct1 / hsqct2 ... 3d`` relaxation program with TD3 = planes: interleaved ("program family").
    1c. NBL 1 and TD3 = planes for any other experiment: one after the other (a real 3D).
    2. Without a usable list, a plane assembled in the wrong order has aliased replica peaks and a lower signal-to-noise; this is only
       trusted when the difference is large, because on other kinds of data the sign of the peak count can be the other way round.
    Layout 1 (the usual Bruker order) is returned when neither is convincing.
    Returns dict(layout, basis, confidence, detail)."""
    import numpy as np
    from scipy.stats import spearmanr
    # 1. ``NBL`` (acqus) is the number of FIDs stored one after the other for every t1 increment (the pulse program loops over the list inside the increment and writes
    #    the block with ``wr #0``): NBL = number of planes means interleaved. This is certain.
    # 2. The delay list: the plane signal must vary smoothly with the delays when the planes are assembled correctly (physics, not a convention).
    # 3. ``NBL`` 1 with ``TD`` of acqu3s = number of planes does NOT say "one after the other" for the relaxation experiments (hsqct1 / hsqct2 ... 3d): they have
    # TD3 = 12 and NBL = 1 and are interleaved (the delay loop is the inner one). 32 relaxation stacks of the laboratory: the delay test gave rho = -0.8 to
    #    -1.00 for the interleaved layout in 25 of them (the other 7: weaker test, same layout as their sibling experiments); so the old "TD3 = planes means stacked" rule was
    # wrong for them. It stays only as the fallback for other experiments (a true 3D with no list).
    try:
        nbl = int(read_jcamp(os.path.join(expdir, "acqus")).get("NBL", 1) or 1)
        a3 = os.path.join(expdir, "acqu3s")
        td3 = int(read_jcamp(a3).get("TD", 0) or 0) if os.path.isfile(a3) else 0
        prog = str(read_jcamp(os.path.join(expdir, "acqus")).get("PULPROG", "")).strip().lower()
    except (OSError, ValueError):
        nbl, td3, prog = 1, 0, ""
    if nbl > 1 and nbl == nplanes:
        return dict(layout=2, basis=f"NBL = {nbl} in acqus: {nbl} FIDs are stored one after the other for every increment", confidence="from the acquisition parameters",
                    detail=dict(nbl=nbl))
    vals = (series_layout(expdir).get("values") or [])
    if len(vals) == nplanes and len(set(vals)) > 2:
        c, _, _ = read_ser(expdir)
        e = {L: np.array([float((np.abs(_plane_rows(c, nplanes, k, L)[:, :60]) ** 2).sum()) for k in range(nplanes)]) for L in (1, 2)}
        rho = {L: spearmanr(e[L], vals).correlation for L in (1, 2)}
        if all(np.isfinite(list(rho.values()))):
            r1, r2 = abs(rho[1]), abs(rho[2])
            best, gap = (2, r2 - r1) if r2 > r1 else (1, r1 - r2)
            if max(r1, r2) >= 0.7 and gap >= 0.25:
                return dict(layout=best, basis="plane intensity against the delay list", confidence="clear" if gap >= 0.5 else "probable",
                            detail=dict(rho1=float(rho[1]), rho2=float(rho[2])))
    if nbl == 1 and td3 > 1 and td3 == nplanes and re.match(r"hsqct[12]\w*3d|trt[12]\w*3d", prog):
        return dict(layout=2, basis=f"relaxation experiment {prog} with TD = {td3} of the third dimension: this family is interleaved in every case measured (the delay test of the siblings: rho -0.8 to -1.00)",
                    confidence="probable (program family)", detail=dict(td3=td3, program=prog))
    if nbl == 1 and td3 > 1 and td3 == nplanes:
        return dict(layout=1, basis=f"TD = {td3} of the third dimension (acqu3s): the planes are the outer loop", confidence="from the acquisition parameters (no delay list to check it)",
                    detail=dict(td3=td3))
    from scipy.ndimage import maximum_filter
    from .orient import hypercomplex_magnitude

    def measure(layout, k):
        m = hypercomplex_magnitude(read_bruker(expdir, nplanes=nplanes, plane=k, layout=layout))[0]
        noise = float(np.median(m) / 0.6745) or 1e-30
        return int(((m == maximum_filter(m, size=5)) & (m > 20 * noise)).sum()), float(m.max() / noise)

    ks = sorted({min(nplanes - 1, max(1, int(round(i * (nplanes - 1) / max(sample - 1, 1))))) for i in range(sample)})
    res = {L: [measure(L, k) for k in ks] for L in (1, 2)}
    med = lambda L, i: float(np.median([r[i] for r in res[L]]))
    p1, p2, s1, s2 = med(1, 0), med(2, 0), med(1, 1), med(2, 1)
    score = float(np.log(max(p1, 1) / max(p2, 1)) + np.log(max(s2, 1e-9) / max(s1, 1e-9)))     # > 0 favours layout 2
    if abs(score) >= 1.0:
        return dict(layout=2 if score > 0 else 1, basis="peak counts and signal-to-noise (less reliable)", confidence="probable",
                    detail=dict(peaks=(p1, p2), snr=(s1, s2), score=score))
    return dict(layout=1, basis="default (no convincing evidence)", confidence="uncertain", detail=dict(peaks=(p1, p2), snr=(s1, s2), score=score))


def _ser_rows(expdir: str, acqus: dict) -> int:
    """Number of FID rows in ``ser`` (rows are padded to 1024 bytes)."""
    dt = _dtype(acqus)
    padded = -(-int(acqus["TD"]) * dt.itemsize // 1024) * 1024
    fn = os.path.join(expdir, "ser")
    return os.path.getsize(fn) // padded if os.path.exists(fn) else 0


def is_topspin_split(expdir: str) -> bool:
    """A data set written by TopSpin's ``split`` (one of the classes of an interleaved experiment): its audit trail says "created by split", or its acqus was
    written by the split AU program. Such a set is an ordinary experiment of its own."""
    try:
        with open(os.path.join(expdir, "audita.txt"), errors="replace") as fh:
            if "created by split" in fh.read(4000):
                return True
    except OSError:
        pass
    try:
        with open(os.path.join(expdir, "acqus"), errors="replace") as fh:
            head = fh.read(2000)
        return "/au/bin/split" in head
    except OSError:
        return False


def is_hetnoe(expdir: str) -> bool:
    """Interleaved heteronuclear NOE (``hsqcnoe...``): two FID classes (saturated and reference) alternate, each as an
    echo-antiecho pair, so ``ser`` holds 2 x TD1 rows. A plain experiment of the same pulse program (for instance one of the two
    spectra written by TopSpin's ``split``) has TD1 rows and is an ordinary 2D data set."""
    try:
        acqus = read_jcamp(os.path.join(expdir, "acqus"))
        acqu2s = read_jcamp(os.path.join(expdir, "acqu2s"))
    except OSError:
        return False
    if not ("hsqcnoe" in str(acqus.get("PULPROG", "")).lower() and int(acqu2s.get("FnMODE", 0)) == 6):
        return False
    if is_topspin_split(expdir):                       # one class written by TopSpin's split (Ub job 25, TD = NusTD = rows, was split again by the rule below)
        return False
    td1, rows = int(acqu2s.get("TD", 0) or 0), _ser_rows(expdir, acqus)
    if not (td1 and rows and rows <= td1):             # 2 x TD1 rows (or sizes that are not known): interleaved
        return True
    # TD1 rows: either one class of a split (TopSpin's ``split`` halves TD and keeps NusTD of the original, so TD < NusTD or no NusTD), or an interleaved
    # experiment whose TD1 counts all its FIDs
    nus = int(acqu2s.get("NusTD", 0) or 0)
    return nus > 1 and nus == td1 and rows == td1 and not os.path.isfile(os.path.join(expdir, "nuslist"))


def nus_schedule_2d(expdir: str, acqu2s: dict):
    """The sampled t1 increments of a non-uniformly sampled 2D (``nuslist``: one complex-point index per line, the same order as the row pairs of
    ``ser``), or None when the experiment is not one: a 2D whose ``acqu2s`` has ``NusTD`` larger than ``TD`` and a ``nuslist``, and no third
    dimension. ``NusTD`` / 2 is the full grid of complex points."""
    path = os.path.join(expdir, "nuslist")
    nus_td, td = int(acqu2s.get("NusTD", 0) or 0), int(acqu2s.get("TD", 0) or 0)
    if not os.path.isfile(path) or nus_td < 2 or td >= nus_td:
        return None
    a3 = os.path.join(expdir, "acqu3s")
    if os.path.isfile(a3):
        d3 = read_jcamp(a3)
        if int(d3.get("TD", 0) or 0) > 1 or int(d3.get("NusTD", 0) or 0) > 1:
            return None
    nl = np.array([int(ln.split()[0]) for ln in open(path, errors="replace") if ln.strip()], dtype=int)
    if len(nl) * 2 != td:
        raise ValueError(f"nuslist has {len(nl)} points but TD of the indirect dimension is {td} (two rows per point expected)")
    if nl.min() < 0 or nl.max() >= nus_td // 2:
        raise ValueError("the nuslist has points outside the grid given by NusTD")
    return nl


def _fnmode_message(expdir, mode):
    """Why a 2D acquisition mode is not processed, and what TopSpin used for it (MC2 of the processing parameters), as a hint for the user."""
    names = {0: "undefined", 1: "QF (magnitude)", 2: "QSEQ", 3: "TPPI", 4: "States", 5: "States-TPPI", 6: "echo-antiecho"}
    msg = f"FnMODE={mode} ({names.get(mode, '?')}) is not processed by Pheasant NMR yet"
    try:
        mc2 = int(read_jcamp(os.path.join(expdir, "pdata", "1", "procs")).get("MC2"))
        proc = {0: "QF", 1: "QSEQ", 2: "TPPI", 3: "States", 4: "States-TPPI", 5: "echo-antiecho"}.get(mc2)
        if proc:
            msg += f"; the TopSpin processing of this experiment used MC2 = {mc2} ({proc})"
    except (OSError, TypeError, ValueError):
        pass
    if mode == 0:
        msg += ". An undefined FnMODE in acqu2s means the pulse program does not say how the indirect dimension was recorded."
    return msg


def read_bruker(expdir: str, carrier_ppm=None, ipap: str = "ip", part: str = "noe", plane: int = 0, nplanes: int = 1,
                layout: int = 1) -> Spectrum:
    """Read a 1D or 2D Bruker experiment into a time-domain Spectrum.

    2D data are returned as hypercomplex ``(n_t1, 2, n_t2)`` (cos, sin rows).
    IPAP data (see ``is_ipap``) hold adjacent row pairs (X, Y); the in-phase part is X-Y or X+Y,
    whichever is strong at t1 = 0, and the anti-phase part is the other one. ``ipap`` selects
    ``"ip"`` or ``"ap"``.
    """
    ser, acqus, acqu2s = read_ser(expdir)
    if acqu2s and int(acqu2s.get("FnMODE", 0) or 0) not in (3, 4, 5, 6):          # refuse at once what cannot be processed (before the slow checks below)
        from .dosy import is_dosy
        if not is_dosy(expdir):
            raise NotImplementedError(_fnmode_message(expdir, int(acqu2s.get("FnMODE", 0) or 0)))
    if nplanes > 1:
        # a stack of planes (pseudo-3D / interleaved series): layout 1 = planes one after the other, 2 = planes interleaved row by row
        if ser.shape[0] % nplanes:
            raise ValueError(f"{ser.shape[0]} rows cannot be split into {nplanes} planes")
        m = ser.shape[0] // nplanes
        ser = ser[plane * m:(plane + 1) * m] if int(layout) == 1 else ser[plane::nplanes]
    two_state = is_ipap(expdir) if nplanes <= 1 else False
    noe_set = (not two_state) and is_hetnoe(expdir)
    grp = digital_filter_delay(acqus)
    grp_estimated = False
    if grp <= 0 and acqus.get("DSPFVS") is not None and float(acqus.get("DECIM", 1) or 1) > 1:
        # an older console that records DSPFVS / DECIM but not GRPDLY: the filter delays the FID, whose largest point then
        # comes about ``grpdly`` points late; use that (a fraction of a point is left to p1)
        grp, grp_estimated = float(np.argmax(np.abs(ser[0, :400]))), True
    fid = remove_group_delay(ser, grp)
    if two_state:
        x, y = fid[0::2], fid[1::2]
        s_, d_ = x + y, x - y
        e_s, e_d = np.abs(s_[:4]).sum(), np.abs(d_[:4]).sum()          # the in-phase part is strong at t1 = 0
        ip_, ap_ = (d_, s_) if e_d >= e_s else (s_, d_)
        fid = ip_ if ipap == "ip" else ap_
    if noe_set:
        # per F1 increment the sequence records [class 0, class 1] for the first and again for the second echo-antiecho state;
        # ``part`` "noe" = the even FIDs and "ref" = the odd FIDs *as recorded* (the names are historical: which class is the
        # saturated one is decided in pipeline.process_noe, from the data or by the user); each class is an echo-antiecho set
        fid = fid[0::2] if part == "noe" else fid[1::2]
    sfo1 = float(acqus["SFO1"])
    car_ppm = carrier_ppm if carrier_ppm is not None else (float(acqus["O1"]) / sfo1)
    ax_x = Axis(label=_label(acqus.get("NUC1", "1H")), n=fid.shape[-1], td=fid.shape[-1],
                sw_hz=float(acqus["SW_h"]), obs_mhz=sfo1, car_ppm=car_ppm,
                domain="time", grpdly=grp)
    meta = dict(te=float(acqus["TE"]) if acqus.get("TE") else None, ipap=two_state, hetnoe=noe_set,
                solvent=str(acqus.get("SOLVENT", "")), pulprog=str(acqus.get("PULPROG", "")), grpdly=grp, grpdly_estimated=grp_estimated)
    if not acqu2s:
        return Spectrum(fid[0] if fid.shape[0] == 1 else fid, [ax_x], meta)

    from .dosy import is_dosy
    if is_dosy(expdir):         # a DOSY series: the rows are 1D FIDs at different gradient strengths; the first (strongest) is the 1D spectrum to phase, see dosy.py
        meta.update(dosy=True, nfids=int(fid.shape[0]))
        return Spectrum(fid[0], [ax_x], meta)
    mode = int(acqu2s.get("FnMODE", 0))
    nuc2 = acqu2s.get("NUC1", "15N")
    sfo2 = float(acqu2s["SFO1"])
    ax_y = Axis(label=_label(nuc2), n=0, sw_hz=float(acqu2s["SW_h"]), obs_mhz=sfo2,
                car_ppm=float(acqu2s["O1"]) / sfo2, domain="time")
    if mode in (3, 4, 5, 6) and fid.shape[0] > 2 and fid.shape[0] % 2 == 1:
        fid = fid[:-1]       # the acquisition stopped between the two FIDs of a complex t1 point: the unpaired last FID cannot be used
    if mode == 6:        # echo-antiecho: (A,B) -> cos = A+B, sin = i(A-B)
        # Verified on a float64 NEO hsqcetfpf3gpsi data set: A+B is the strong,
        # absorptive-capable row at t1=0, and peak positions match TopSpin 2rr
        # (the sign of the sine row sets the F1 direction).
        a, b = fid[0::2], fid[1::2]
        cos, sin = a + b, 1j * (a - b)
    elif mode in (4, 5, 3):  # States / States-TPPI / TPPI-ish: rows alternate cos,sin
        cos, sin = fid[0::2], fid[1::2]
    else:
        raise NotImplementedError(_fnmode_message(expdir, mode))
    nl = nus_schedule_2d(expdir, acqu2s) if (nplanes <= 1 and not two_state and not noe_set) else None
    if mode == 5:        # States-TPPI: the phase advances 180 degrees per complex point, i.e. every second point is negated (by the increment index)
        cos, sin = cos.copy(), sin.copy()
        odd = (nl % 2 == 1) if nl is not None else (np.arange(cos.shape[0]) % 2 == 1)
        cos[odd] *= -1
        sin[odd] *= -1
    data = np.stack([cos, sin], axis=1)       # (n_t1, 2, n_t2)
    if nl is not None:
        # non-uniformly sampled 2D: the sampled increments are put at their places on the full grid (zero elsewhere); the missing points are
        # filled in by nus.reconstruct_2d (IST) right after the direct-dimension FT (pipeline.direct_ft)
        grid = int(acqu2s["NusTD"]) // 2
        full = np.zeros((grid,) + data.shape[1:], data.dtype)
        full[nl] = data
        data = full
        meta["nus2d"] = dict(sampled=int(len(nl)), grid=grid, index=[int(i) for i in nl])
    ax_y.n = ax_y.td = data.shape[0]
    return Spectrum(data, [ax_y, ax_x], meta)
