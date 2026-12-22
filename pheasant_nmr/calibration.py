"""Explicit, user-confirmed ppm-axis calibration; pulse text is never executed."""
import math
import os
import re
from pathlib import Path
from .bruker import read_jcamp
from .core import Spectrum

DIMS = ('f1', 'f2', 'f3')

def normalize(value=None):
    value = value or {}
    offsets = {d: float((value.get('offsets') or {}).get(d, 0)) for d in DIMS}
    if not all(math.isfinite(v) and abs(v) <= 1000 for v in offsets.values()):
        raise ValueError('Calibration offsets must be finite, between -1000 and 1000 ppm')
    decisions = {d: str((value.get('decisions') or {}).get(d, 'pending')) for d in DIMS}
    if any(v not in ('pending', 'applied', 'dismissed') for v in decisions.values()):
        raise ValueError('Invalid calibration decision')
    units = {d: str((value.get('units') or {}).get(d, 'ppm')) for d in DIMS}
    if any(u not in ('ppm', 'Hz') for u in units.values()):
        raise ValueError('Calibration units must be ppm or Hz')
    return dict(offsets=offsets, decisions=decisions, units=units)


def to_flat(value):
    """The calibration as `offset_f1`, `decision_f1`, `unit_f1` ... for the params text file."""
    c = normalize(value)
    out = {}
    for d in DIMS:
        out['offset_'+d], out['decision_'+d], out['unit_'+d] = c['offsets'][d], c['decisions'][d], c['units'][d]
    return out


def from_flat(flat):
    """Inverse of to_flat; missing keys keep their defaults."""
    flat = flat or {}
    return normalize(dict(offsets={d: flat.get('offset_'+d, 0) for d in DIMS},
                          decisions={d: flat.get('decision_'+d, 'pending') for d in DIMS},
                          units={d: flat.get('unit_'+d, 'ppm') for d in DIMS}))


def shifted(spec, offsets):
    """Copy axes only; neither rotate samples nor mutate the input spectrum."""
    axes = [a.copy() for a in spec.axes]
    for a, delta in zip(axes, offsets):
        a.car_ppm += delta
        if a.domain == 'freq':
            a.hi_ppm += delta
    return Spectrum(spec.data, axes, dict(spec.meta))


def suggestions(expdir, ndim=3):
    from .expinfo import data_roots, in_data_roots
    """SR notes of the pulse program; ndim 3: F1 -> acqu3s, F2 -> acqu2s, F3 -> acqus; ndim 2: F1 -> acqu2s, F2 -> acqus."""
    files_of = {'1':'acqu3s', '2':'acqu2s', '3':'acqus'} if ndim == 3 else {'1':'acqu2s', '2':'acqus'}
    root = Path(expdir).resolve()
    a1 = read_jcamp(str(root/'acqus'))
    name = os.path.basename(str(a1.get('PULPROG', '')).strip('<>'))
    files = [root/'pulseprogram', root/'lists'/'pp'/name, root/'pulseprogram.precomp']
    notes, seen = [], set()
    for path in files:
        if not path.is_file() or not in_data_roots(path, data_roots(expdir)):
            continue
        for number, line in enumerate(path.read_text(errors='replace').splitlines(), 1):
            if not line.lstrip().startswith(';'):
                continue
            match = re.search(r'\bSR\s*\(\s*F([123])\s*\)\s*:\s*(.*)', line, re.I)
            if not match:
                continue
            dim, expr = match.groups()
            if dim not in files_of:
                continue
            key = (dim, expr.strip())
            if key in seen:
                continue
            seen.add(key)
            fn = files_of[dim]
            acq = read_jcamp(str(root/fn))
            sw, sf = float(acq.get('SW_h', 0)), float(acq.get('SFO1', 0))
            # Intentionally narrow grammar: unsupported notes remain visible for manual review.
            quarter = re.fullmatch(r'(?:1\s*/\s*4\s*\*?\s*SWH\s*\(\s*F'+dim+r'\s*\)|SWH\s*\(\s*F'+dim+r'\s*\)\s*/\s*4)\s*', expr, re.I)
            notes.append(dict(dim='f'+dim, text=line.strip().lstrip(';').strip(),
                              source=str(path.relative_to(root)), line=number,
                              ppm=-sw/sf/4 if quarter and sf > 0 else None,
                              hz=-sw/4 if quarter and sf > 0 else None, sr_hz=sw/4 if quarter and sf > 0 else None))
    return notes
