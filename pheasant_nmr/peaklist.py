"""Peak lists: Sparky / POKY ``.list`` files (Assignment, w1, w2, Data Height ...) and plain CSV / TSV tables.

A peak is a dict(assign, w1, w2, height, volume, res): w1 = indirect (15N) ppm, w2 = direct (1H) ppm, ``res`` the residue number
parsed from the assignment (None if there is none).
"""
from __future__ import annotations

import os
import re

_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def residue_number(assign: str):
    """Residue number of an assignment such as ``M1N-H``, ``A15N-HN``, ``G10N-G10HN`` or ``Thr23N-H`` (the first number); None for ``?-?``."""
    m = re.search(r"(\d+)", assign or "")
    return int(m.group(1)) if m else None


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _pick(header, *candidates):
    for c in candidates:
        for i, h in enumerate(header):
            if _norm(h) == c:
                return i
    return None


def read_peaklist(path: str) -> list:
    """Read a peak list file (see ``parse_peaklist``)."""
    return parse_peaklist(open(path, errors="replace").read())


def parse_peaklist(text: str) -> list:
    """Parse a peak list given as text. Sparky / POKY ``.list`` (header line starting with ``Assignment``) or a CSV / TSV with a header row
    (columns named like w1 / w2, 15N / 1H, N / H; optional assignment, height / intensity, volume)."""
    lines = [ln.rstrip("\n") for ln in text.splitlines()]
    lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    head = lines[0]
    if re.match(r"\s*Assignment\b", head, re.I) and "," not in head and "\t" not in head:     # Sparky / Poky
        names = re.split(r"\s{2,}", head.strip())
        peaks = []
        for ln in lines[1:]:
            tok = ln.split()
            if len(tok) < 3:
                continue
            assign, vals = tok[0], tok[1:]
            row = {names[i + 1]: float(v) for i, v in enumerate(vals) if i + 1 < len(names) and _NUM.match(v)}
            w1 = row.get("w1")
            w2 = row.get("w2")
            if w1 is None or w2 is None:
                continue
            h = next((v for k, v in row.items() if "height" in k.lower()), None)
            vol = next((v for k, v in row.items() if "volume" in k.lower()), None)
            peaks.append(dict(assign=assign, w1=w1, w2=w2, height=h, volume=vol, res=residue_number(assign)))
        return peaks
    sep = "\t" if "\t" in head else ("," if "," in head else None)
    split = (lambda s: [x.strip() for x in s.split(sep)]) if sep else (lambda s: s.split())
    header = split(head)
    i1 = _pick(header, "w1", "15n", "n15", "n", "nitrogen", "y")
    i2 = _pick(header, "w2", "1h", "h1", "h", "hn", "proton", "x")
    ia = _pick(header, "assignment", "assign", "label", "name", "peak", "residue")
    ih = _pick(header, "height", "intensity", "dataheight", "int")
    iv = _pick(header, "volume", "vol")
    if i1 is None or i2 is None:
        raise ValueError("could not find the 15N / 1H (w1 / w2) columns in the peak list")
    peaks = []
    for ln in lines[1:]:
        t = split(ln)
        try:
            w1, w2 = float(t[i1]), float(t[i2])
        except (ValueError, IndexError):
            continue
        a = t[ia] if ia is not None and ia < len(t) else "?-?"
        peaks.append(dict(assign=a, w1=w1, w2=w2, height=float(t[ih]) if ih is not None and ih < len(t) and _NUM.match(t[ih]) else None,
                          volume=float(t[iv]) if iv is not None and iv < len(t) and _NUM.match(t[iv]) else None, res=residue_number(a)))
    return peaks


def write_poky_list(path: str, peaks: list) -> None:
    """Write peaks (dicts with w1, w2, optional assign / height) as a Sparky / POKY ``.list`` file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("      Assignment         w1         w2   Data Height\n\n")
        for p in peaks:
            fh.write(f"{p.get('assign') or '?-?':>16s} {p['w1']:10.3f} {p['w2']:10.3f} {p.get('height') or 0:12.4g}\n")
