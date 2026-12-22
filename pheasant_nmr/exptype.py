"""What kind of experiment a Bruker folder is, in words: ``3D HNCO``, ``2D 15N HSQC``; and how much of it was acquired.

The name comes from the pulse program (a table of the usual Bruker programs; a program that is not in it keeps its own name). Bruker names are the experiment
followed by technical suffixes (``gp`` gradient pulses, ``wg`` WATERGATE, ``et`` echo-antiecho, ``si`` sensitivity improved, ``f3`` flip-back, ``3d``, a trailing ``.2``
or ``.kpw``): the table is matched on the start of the name, the longer names first (``hncannh`` before ``hnca``), so the suffixes never matter and the dimensions
from the nuclei of the acquisition files. ``kind`` says what is in ``ser``: ``full`` (all planned points), ``nus`` (a non-uniformly sampled
experiment: ``nuslist``), ``plane`` (a 3D of which only one indirect dimension was acquired, so the data are a 2D plane), ``partial``
(the acquisition stopped before the planned points) or ``empty`` (no data). Nothing here depends on TopSpin titles or processed data.
"""
from __future__ import annotations

import os
import re

from .bruker import read_jcamp, _label

# (regular expression on the pulse program name, name; "{n}" = the indirect nucleus such as 15N / 13C of the first indirect dimension)
# (r"^hncoco"): hncocogp3d1/2 (TopSpin 5.1) is (HN)CO(CO)NH, a CO-CO TOCSY, not an HNCO (the Bruker library)
_PROGRAMS = [
    (r"^hncannh", "HNCANNH"), (r"^hbhaconh", "HBHA(CO)NH"), (r"^hbhanh", "HBHANH"),
    (r"^hncocacb", "HN(CO)CACB"), (r"^hncacbi", "intra-HNCACB"), (r"^hncacb", "HNCACB"), (r"^cbcaconh", "CBCA(CO)NH"), (r"^cbcanh", "CBCANH"), (r"^hncoca", "HN(CO)CA"),
    (r"^hncaco", "HN(CA)CO"), (r"^hnca", "HNCA"), (r"^hncoco", "(HN)CO(CO)NH"), (r"^hnco", "HNCO"), (r"^hccconh|^hcconh", "HCCCONH"), (r"^hcchco|^hcchcosy|^hcch.*cosy", "HCCH-COSY"), (r"^hcch", "HCCH-TOCSY"),
    (r"^dipsihsqc", "15N-TOCSY-HSQC"), (r"^noesyhsqc", "15N-NOESY-HSQC"), (r"^hsqcnoesy", "15N-HSQC-NOESY"),
    (r"^noesytr|^noesy.*trosy", "15N-NOESY-TROSY"), (r"^(dipsi|tocsy|mlev)tr", "15N-TOCSY-TROSY"),      # TROSY-detected NOESY / TOCSY
    (r"^hbcbcgcdcehe", "(HB)CB(CGCDCE)HE"), (r"^hbcbcgcdhd", "(HB)CB(CGCD)HD"), (r"^trosyar|^hsqcar", "{n} aromatic TROSY"),      # the aromatic ring experiments
    (r"hsqct1", "{n} HSQC T1"), (r"hsqct2", "{n} HSQC T2"), (r"hsqcnoe", "{n} hetNOE"), (r"hsqcct", "{n} CT-HSQC"),
    (r"trosy", "{n} TROSY"), (r"ipap|iap", "{n} IPAP-HSQC"), (r"hsqc", "{n} HSQC"),
    (r"hmqc", "{n} HMQC"), (r"hmbc", "{n} HMBC"),
    (r"^led|dosy|^ste", "DOSY"), (r"^noesygp|^noesypr", "NOESY presat"), (r"^cosy", "COSY"), (r"^tocsy|mlev|dipsi", "TOCSY"), (r"^noesy", "NOESY"),
    (r"^zg|^zgpr|^zgcppr|^zgig|^zgpg", "pulse-acquire"),
]


def program_name(pulprog, nuc=""):
    """The experiment of a Bruker pulse program name (``hncannhgpwg3d`` -> ``HNCANNH``), or None if the table does not know it. A copy of a program
    (``hncannhgpwg3d.kpw``, ``hmqcetgpsi.2``) is the same program."""
    low = re.sub(r"\.[a-z0-9_]+$", "", str(pulprog).strip("<> ").lower())
    low = re.sub(r"^b_", "", low)                                       # a BEST version of the program (b_hncacbgp3d: author ICV68 600 MHz)
    if low.startswith("tr") and not low.startswith("trosy"):           # the TROSY version of a triple-resonance program (trhncogp2h3d, trhncacbgp2h3d, b_trhncagp3d):
        rest = low[2:]                                                  # the same experiment (trosy.is_trosy_program tells it apart)
        if any(rx.startswith("^") and re.search(rx, rest) for rx, _ in _PROGRAMS):
            low = rest
    for rx, nm in _PROGRAMS:
        if re.search(rx, low):
            if nm.startswith("15N-") and nuc == "13C":                     # a carbon-edited NOESY / TOCSY-HSQC (noesyhsqcetgpsi3d: 1H x 13C x 1H),
                nm = "13C-" + nm[4:]
            return nm.replace("{n}", nuc)
    return None


_NOT_A_NAME = re.compile(r"sequence|correlation|version|modif|change|test|note|written|using|\bwith\b|\bfor\b|\bfrom\b|phase|sensitiv|inept|transfer|suppression|gradient|decoupl|detect", re.I)


_LOOKS_LIKE_A_PROGRAM = re.compile(r"gp|\d{6}|(?:^|[^a-z])[234]d(?:$|[^a-z])", re.I)       # the name of another program or a date (``trhncaetgp3d``, ``(090604)``), not an experiment


def header_info(expdir, pulprog):
    """What the pulse program says about itself: its experiment name and dimension. TopSpin keeps a copy of the program in the experiment (``pulseprogram``,
    ``lists/pp/<name>``, ``pulseprogram.precomp``); the comment block at its top reads ``;<program name>``, ``;avance-version (...)``, ``;<experiment>`` (for example
    ``;(H)N(CA)NNH`` or ``;HCCH-TOCSY``), ``;3D sequence with ...`` and ``;$DIM=3D``. Returns dict(name, dim); name is '' when the third line is not a short name (a long
    description, a note of the author: the name of the program is used then)."""
    out = dict(name="", dim=0)
    for p in (os.path.join(expdir, "pulseprogram"), os.path.join(expdir, "lists", "pp", os.path.basename(str(pulprog))), os.path.join(expdir, "pulseprogram.precomp")):
        if not os.path.isfile(p):
            continue
        try:
            with open(p, errors="replace") as fh:
                head = []
                for ln in fh:
                    t = ln.strip()
                    if t.startswith(";"):
                        head.append(t[1:].strip())
                    elif t and head:
                        break
                    if len(head) > 60:
                        break
        except OSError:
            continue
        lines = [h for h in head if h]
        for h in lines:
            m = re.match(r"\$DIM\s*=\s*(\d)D", h, re.I)
            if m:
                out["dim"] = int(m.group(1))
        body = [h for h in lines if not h.startswith("$") and not re.match(r"(avance-)?version", h, re.I)]
        stem = re.sub(r"\.[a-z0-9_]+$", "", os.path.basename(str(pulprog)).lower())
        if body and re.sub(r"\.[a-z0-9_]+$", "", body[0].lower()) == stem:
            body = body[1:]                                                          # the first line is the name of the program itself
        for _ in range(2):                                                           # the name of the original program (a copy keeps the header of its source): not the experiment
            if body and " " not in body[0] and _LOOKS_LIKE_A_PROGRAM.search(body[0]):
                body = body[1:]
        nm = body[0] if body else ""                                                 # the experiment is the first line after the program name: the lines after it describe the sequence ("phase sensitive", "using ...")
        if 2 <= len(nm) <= 32 and re.search(r"[A-Za-z]", nm) and not _NOT_A_NAME.search(nm) and not _LOOKS_LIKE_A_PROGRAM.search(nm):
            out["name"] = nm
        return out
    return out


def variant_tag(pulprog, name=""):
    """``SOFAST `` or ``BEST `` for the programs that are such versions of an experiment without saying so: SOFAST-HMQC programs have ``sf`` in their name
    (``sfhmqcf3gpph``, ``dh_sfhmqcf2``), BEST programs start with ``b_`` (``b_hsqcetf3gpsi``). Nothing if the name of the experiment says it already."""
    low = str(pulprog).lower()
    tag = "SOFAST " if re.search(r"(?:^|[_.-])sfc?hmqc|sofast", low) else "BEST " if low.startswith("b_") else ""
    return "" if tag and tag.strip().lower() in name.lower() else tag


def _is_dosy(expdir):
    from .dosy import is_dosy
    return is_dosy(expdir)


def _acq(expdir, name):
    try:
        return read_jcamp(os.path.join(expdir, name))
    except OSError:
        return None


def _bytes_per_point(a1):
    return {0: 4, 1: 4, 2: 8}.get(int(a1.get("DTYPA", 0) or 0), 4)


def _sampled_nuclei(expdir, nucs, planned, has_nuslist):
    """The nuclei of the indirect dimensions that really EVOLVE (are sampled), in the order of the files. A dimension counts when it has more than one planned point and, for a NUS
    experiment, when the schedule uses more than the first point of it (a ``nuslist`` column that is all 0 is a dimension that was not sampled)."""
    used = [p > 1 for p in planned]
    if has_nuslist:
        try:
            cols = [[int(v) for v in ln.split()] for ln in open(os.path.join(expdir, "nuslist"), errors="replace") if ln.strip()]
            for k in range(min(len(used), min((len(c) for c in cols), default=0))):
                used[k] = used[k] and max(c[k] for c in cols) > 0
        except (OSError, ValueError):
            pass
    return [n for n, u in zip(nucs[1:], used) if u]


def evolving_name(name, evolving):
    """A more exact name for the experiments whose Bruker program name does not say which nuclei carry a frequency label. The rule: **the name lists the nuclei that evolve**, a nucleus
    that only starts or relays the magnetisation is in parentheses; the pulse program says the family, the nuclei of the sampled indirect dimensions say the rest.
        HCCH-TOCSY family:  1H and 13C evolve -> ``HCCH-TOCSY``;  13C only, or two 13C -> ``(H)CCH-TOCSY`` (also written CCH-TOCSY; the first proton is not labelled)
        HCCCONH family:     15N and 13C evolve -> ``(H)CCCONH`` (also CCCONH: the 13C of the side chain evolves, the first proton does not);  15N and 1H -> ``H(CC)CONH`` (the 1H evolves)
    Anything else keeps its name."""
    n = str(name or "")
    ev = list(evolving)
    if n in ("HCCH-TOCSY", "(H)CCH-TOCSY"):
        if ev.count("13C") >= 1 and "1H" in ev:
            return "HCCH-TOCSY"
        if ev.count("13C") >= 1 and "1H" not in ev:
            return "(H)CCH-TOCSY"
    if n in ("HCCCONH", "(H)CCCONH", "H(CC)CONH"):
        if "15N" in ev and "13C" in ev:
            return "(H)CCCONH"
        if "15N" in ev and "1H" in ev:
            return "H(CC)CONH"
    return n


def classify(expdir: str) -> dict:
    """dict(label, pulprog, kind, td (the TD of every dimension as acquired), text (the line shown in the TD bar), note)."""
    a1 = _acq(expdir, "acqus")
    if a1 is None:
        return dict(label="", pulprog="", kind="full", td=[], text="", note="")
    pulprog = str(a1.get("PULPROG", "")).strip()
    others = [_acq(expdir, fn) for fn in ("acqu2s", "acqu3s", "acqu4s")]
    others = [a for a in others if a]
    td1 = int(a1.get("TD", 0) or 0)
    tds = [int(a.get("TD", 0) or 0) for a in others]
    nustd = [int(a.get("NusTD", 0) or 0) for a in others]
    has_nuslist = os.path.isfile(os.path.join(expdir, "nuslist"))
    planned = [(n if (has_nuslist and n > 1) else max(t, n if n > 1 else 0)) for t, n in zip(tds, nustd)]
    nucs = [_label(a1.get("NUC1", ""))] + [_label(a.get("NUC1", "")) for a in others]
    acquired = [i for i, p in enumerate(planned) if p > 1]                      # indirect dimensions that are really acquired
    ndim = 1 + len(acquired) if others else 1
    # the planned number of dimensions: a 3D pulse program stays 3D even when only one indirect dimension was acquired
    name_nuc = next((nucs[1 + i] for i in acquired), "")
    base = program_name(pulprog, name_nuc)
    low = pulprog.lower()
    is3dprog = bool(low.endswith("3d") or "3d" in low) or (base or "") in ("HNCO", "HNCA", "HNCANNH", "HBHA(CO)NH", "HBHANH", "HN(CO)CA", "HN(CA)CO", "HNCACB", "CBCA(CO)NH", "HN(CO)CACB", "CBCANH",
                                                                         "HCCCONH", "HCCH-TOCSY", "15N-TOCSY-HSQC", "15N-NOESY-HSQC", "15N-HSQC-NOESY",
                                                                         "13C-TOCSY-HSQC", "13C-NOESY-HSQC", "13C-HSQC-NOESY")
    planned_dim = 3 if is3dprog else (ndim if base != "pulse-acquire" else (1 if not acquired else ndim))
    if base and re.search(r"HSQC T[12]$|hetNOE$|IPAP", base):
        planned_dim = 2                                  # a series of 2D planes (pseudo-3D): the third dimension is the delay, not a nucleus
    if base == "pulse-acquire":
        base = f"{nucs[0]}"
    hdr = header_info(expdir, pulprog)                                  # the name the program gives itself comes first, the table of file names is the fallback
    if hdr["dim"] == 4 or (hdr["dim"] == 3 and planned_dim < 3 and not (base and re.search(r"HSQC T[12]$|hetNOE$|IPAP", base))):
        planned_dim = hdr["dim"]
    shown = hdr["name"]
    evolving = _sampled_nuclei(expdir, nucs, planned, has_nuslist)
    if len(evolving) >= 2:                                              # which nuclei really evolve gives the exact name of the TOCSY / CONH family (see evolving_name)
        if shown:
            shown = evolving_name(shown, evolving)
        elif base:
            base = evolving_name(base, evolving)
    if base and re.search(r"HSQC T[12]$|hetNOE$", base):
        shown = ""                                                      # a relaxation or hetNOE series: Pheasant NMR's name (T1, T2, hetNOE); the header only says HSQC
    if shown and base and re.search(r"CT-", base) and "ct" not in shown.lower():
        shown = "CT-" + shown                                           # constant time: the header of hsqcctetgpsp only says HSQC
    if shown and re.search(r"(?i)hsqc|hmqc|hmbc|trosy", shown) and name_nuc and not shown.startswith(name_nuc) and planned_dim == 2:
        shown = f"{name_nuc} {shown}"                                   # the nucleus of the second dimension from the data, as before
    het = next((n for n in nucs[1:] if n in ("13C", "15N")), "")
    if het and planned_dim >= 3:                                        # an edited NOESY / TOCSY-HSQC says 15N or 13C (the header only says NOESY-HSQC)
        fix = lambda t: (f"{het}-{t}" if t and re.search(r"(?i)(NOESY|TOCSY)-(HSQC|TROSY)|HSQC-(NOESY|TOCSY)", t) and not re.match(r"(13C|15N)", t)
                         else (het + t[3:] if t and re.match(r"(13C|15N)-", t) and re.search(r"(?i)(NOESY|TOCSY)-(HSQC|TROSY)|HSQC-(NOESY|TOCSY)", t) else t))
        shown, base = fix(shown), fix(base)
    text = shown or base or ""
    tag = variant_tag(pulprog, text)
    if tag and name_nuc and text.startswith(name_nuc + " "):
        text = f"{name_nuc} {tag}{text[len(name_nuc) + 1:]}"            # 15N BEST HSQC, 13C SOFAST HMQC
    else:
        text = tag + text
    label = (f"{planned_dim}D {text}" if (shown or base) else pulprog) if (base or pulprog or shown) else ""
    kind, note = "full", ""

    # what ser really holds
    ser = os.path.join(expdir, "ser" if others else "fid")
    if not os.path.isfile(ser):
        ser = os.path.join(expdir, "ser")
    size = os.path.getsize(ser) if os.path.isfile(ser) else 0
    row = -(-td1 * _bytes_per_point(a1) // 1024) * 1024 if td1 else 0
    rows = size // row if row else 0
    expected = 1
    for t in tds:
        expected *= max(t, 1)
    lst = os.path.join(expdir, "nuslist")
    sampled = None
    if os.path.isfile(lst):
        with open(lst, errors="replace") as fh:
            sampled = sum(1 for ln in fh if ln.strip())
    full_rows = 1
    for p in planned:
        full_rows *= max(p, 1)
    mode2 = int(others[0]["FnMODE"]) if len(others) == 1 and others[0].get("FnMODE") is not None else None      # None: not given, taken as supported
    if size == 0:
        kind, note = "empty", "No FID was collected: the experiment was set up but never run (no fid / ser data)"
    elif len(others) == 1 and tds[0] > 1 and _is_dosy(expdir):
        kind = "dosy"
        note = f"DOSY: {tds[0]} FIDs at different gradient strengths; phase the first spectrum, then fit the diffusion coefficients (DOSY box)"
    elif len(others) == 1 and tds[0] > 1 and mode2 is not None and mode2 not in (3, 4, 5, 6):
        kind = "unsupported"
        note = ((f"{tds[0]} FIDs in one file (pseudo-2D, acquisition mode FnMODE {mode2}): a series of 1D spectra, for example saturation transfer, "
                 f"relaxation in a spin lock or diffusion. Pheasant NMR does not process this kind yet") if tds[0] <= 64 else
                (f"a 2D experiment recorded in acquisition mode FnMODE {mode2} (not echo-antiecho, States or TPPI): Pheasant NMR does not process this mode yet"))
    elif sampled and len(planned) >= 3:                                   # a 4D NUS: three indirect grids; the tab 4D spectra reconstructs it
        grid = 1
        for p_ in planned[:3]:
            grid *= max(1, p_ // 2)
        kind = "nus4d"
        note = f"4D NUS: {sampled} of {grid} points ({100.0 * sampled / grid:.0f} %); reconstruct it in the tab 4D spectra (not in Process 3D)"
    elif sampled:
        grid = max(1, (planned[0] // 2 if len(planned) > 0 else 1)) * max(1, (planned[1] // 2 if len(planned) > 1 else 1))
        kind = "nus"
        note = f"NUS: {sampled} of {grid} points ({100.0 * sampled / grid:.0f} %); reconstructed by IST when it is processed (Process 3D tab; docs/NUS.md)"
    elif planned_dim == 3 and is3dprog and len(acquired) == 1:
        keep = nucs[1 + acquired[0]]
        kind, note = "plane", f"only the {nucs[0]}-{keep} plane of the 3D was acquired: process it as a 2D"
    elif len(others) >= 1 and rows and rows < 0.98 * full_rows:
        kind, note = "partial", f"acquisition stopped: {rows} of {full_rows} increments (TD in the parameters: {' x '.join(str(t) for t in tds)})"
    elif rows and expected and rows != expected and rows == full_rows:
        note = f"the parameters say TD {' x '.join(str(t) for t in tds)} but ser holds {rows} increments (NusTD {' x '.join(str(n) for n in nustd)})"
    tag = {"nus": " NUS", "plane": " plane", "partial": " partial", "empty": " empty", "unsupported": " series", "dosy": " DOSY"}.get(kind, "")
    label = (label + tag) if label else label
    if kind == "dosy":
        label = f"DOSY, {tds[0]} gradients"
    td_text = " × ".join(str(x) for x in [td1] + tds)
    text = f"{pulprog} · TD {td_text}" + (f" · {note}" if note else "")
    return dict(label=label, pulprog=pulprog, kind=kind, td=[td1] + tds, text=text, note=note, nuclei=nucs[:1 + len(others)], rows=rows)
