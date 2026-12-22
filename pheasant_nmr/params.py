"""Processing-parameter files: a readable text format (``key = value``) that
``pheasant process --params`` reads back. JSON files from earlier versions are
still accepted."""
from __future__ import annotations

import datetime
import json
import os

from . import __version__
from .pipeline import merged


def _fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float) and v.is_integer():
        return f"{v:.1f}"
    return str(v)


def write_params_txt(path: str, params: dict, source: str = "", output: str = "") -> None:
    p = merged(params)
    ext = "none" if not p["ext"] else f"{p['ext'][0]:g}:{p['ext'][1]:g}"
    lines = [
        "# Pheasant NMR processing parameters",
        f"# written {datetime.datetime.now():%Y-%m-%d %H:%M}  by Pheasant NMR {__version__}",
        f"# source = {source}",
        "# reproduce:  pheasant process SOURCE --params THIS_FILE -o OUT.ucsf",
        "#",
        "# recipe: SP -> ZF -> FT (direct) -> PS direct -> [EXT] -> [POLY] -> TP",
        "#         -> [LP] -> SP -> ZF -> FT (indirect) -> PS indirect -> [POLY]; indirect optionally flipped",
        "",
        "# direct dimension (1H): phase in degrees, NMRPipe convention (p0 = phase at point 1)",
        f"p0 = {_fmt(float(p['p0']))}",
        f"p1 = {_fmt(float(p['p1']))}",
        f"ext = {ext}            # direct-dimension region, ppm (hi:lo) or none",
        "",
        "# indirect dimension (15N)",
        f"p0_2 = {_fmt(float(p['p0_2']))}",
        f"p1_2 = {_fmt(float(p['p1_2']))}",
        f"flip = {_fmt(bool(p['flip']))}               # mirror the indirect dimension",
        "",
        "# zero filling: size = next power of 2 >= factor x acquired points",
        f"zf.direct = {_fmt(float(p['zf']['direct']))}",
        f"zf.indirect = {_fmt(float(p['zf']['indirect']))}",
        "",
        "# window function of the direct dimension (and of the indirect one unless sp_ind is given): sin(pi*off + pi*(end-off)*t)^pow, first point x c;",
        "# sp.type = em | gm | gmb | tm | tri | none chooses another (NMRPipe names and parameters: em lb; gm g1 g2 g3; gmb lb gb; tm t1 t2; tri loc lhi rhi; all with c)",
    ]
    lines += [f"sp.{k} = {_fmt(float(v)) if k != 'type' else v}" for k, v in p["sp"].items()]
    if p.get("sp_ind"):
        lines += ["", "# window function of the indirect dimension (when it is not the one above)"]
        lines += [f"sp_ind.{k} = {_fmt(float(v)) if k != 'type' else v}" for k, v in p["sp_ind"].items()]
    lines += ["", "# baseline correction (POLY)",
              f"poly.direct = {_fmt(bool(p['poly']['direct']))}",
              f"poly.indirect = {_fmt(bool(p['poly']['indirect']))}",
              f"poly.order = {int(p['poly']['order'])}", "",
              "# linear prediction of the indirect dimension (pred 0 = as many new points as acquired)",
              f"lp.on = {_fmt(bool(p['lp']['on']))}",
              f"lp.order = {int(p['lp']['order'])}",
              f"lp.pred = {int(p['lp']['pred'])}",
              f"lp.fb = {_fmt(bool(p['lp']['fb']))}", "",
              "# 2D display (not used for processing): lowest contour in x noise, level spacing, signs shown, zoom window in ppm",
              f"display.thr = {float(p['display']['thr']):g}",
              f"display.fac = {float(p['display']['fac']):g}",
              f"display.pos = {_fmt(bool(p['display']['pos']))}",
              f"display.neg = {_fmt(bool(p['display']['neg']))}"]
    extra = [f"oned.{k} = {v if isinstance(v, str) else format(float(v), 'g')}" for k, v in p["oned"].items() if k not in ("win", "lb", "off", "end", "pow")]
    lines += ["", "# 1D window: win 1 = exponential (lb Hz), 2 = sine bell (off, end, pow); first point x 0.5; oned.type = em | sp | gm | gmb | tm | tri | none (with the parameters of that window) replaces win",
              f"oned.win = {int(p['oned']['win'])}", f"oned.lb = {float(p['oned']['lb']):g}", f"oned.off = {float(p['oned']['off']):g}",
              f"oned.end = {float(p['oned']['end']):g}", f"oned.pow = {float(p['oned']['pow']):g}"] + extra
    lines += ["", "# solvent suppression of the direct dimension (time domain): smoother half-width in points, shape 1 box / 2 sine / 3 sine^2",
              f"sol.on = {_fmt(bool(p['sol']['on']))}", f"sol.fl = {int(p['sol']['fl'])}", f"sol.shape = {int(p['sol']['shape'])}"]
    lines += ["", "# IPAP data: AP scale k, and AP phase offsets (degrees) relative to IP in F2 / F1; IP +- k*AP give the two doublet components",
              f"noe.sat = {p['noe']['sat']}               # interleaved hetNOE: which recorded FID class is saturated: auto | even | odd",
              f"ipap.k = {float(p['ipap']['k']):g}", f"ipap.d0 = {float(p['ipap']['d0']):g}", f"ipap.d0_2 = {float(p['ipap']['d0_2']):g}"]
    lines += ["", "# a stack of 2D planes in one ser (pseudo-3D / interleaved series): n planes; layout 1 = one after the other, 2 = interleaved",
              f"series.n = {int(p['series']['n'])}", f"series.layout = {int(p['series']['layout'])}"]
    from .calibration import to_flat
    cal = to_flat(p.get("calibration"))
    lines += ["", "# axis calibration, confirmed by you: ppm offsets added to the axes (the data are not changed); f1 = indirect, f2 = direct; decision pending | applied | dismissed",
              *[f"calibration.{k} = {v:g}" if isinstance(v, float) else f"calibration.{k} = {v}" for k, v in cal.items() if not k.endswith("_f3")]]
    lines += ["", "# NUS 2D only: IST reconstruction of the missing t1 increments (iterations, threshold decay per iteration)",
              f"ist.itr = {int(p['ist']['itr'])}", f"ist.gamma = {float(p['ist']['gamma']):g}"]
    lines += ["", "# ppm referencing from the water signal and the temperature (15N / 13C follow via IUPAC ratios)",
              f"ref.on = {_fmt(bool(p['ref']['on']))}"]
    for k, note in (("temp", "K (default: TE from the data)"), ("water_obs", "ppm where the water peak is on the unreferenced axis (default: carrier)"),
                    ("water_ref", "ppm the water should have (default: from the temperature)")):
        if p["ref"].get(k) is not None:
            lines.append(f"ref.{k} = {float(p['ref'][k]):g}     # {note}")
    for k in ("x_hi", "x_lo", "y_hi", "y_lo"):
        if p["display"].get(k) is not None:
            lines.append(f"display.{k} = {float(p['display'][k]):g}")
    lines.append("")
    if output:
        lines.insert(3, f"# spectrum = {output}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def read_params(path: str) -> dict:
    text = open(path).read()
    if text.lstrip().startswith("{"):
        return json.loads(text)
    out: dict = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        k, v = (x.strip() for x in line.split("=", 1))
        if v.lower() in ("yes", "true", "no", "false"):
            val = v.lower() in ("yes", "true")
        elif k.endswith(".type"):
            val = v.strip().lower()
        elif k == "noe.sat":
            val = v.strip().lower()
        elif k.startswith("calibration.decision_") or k.startswith("calibration.unit_"):
            val = v.strip()
        elif k == "ext":
            val = None if v.lower() == "none" else [float(x) for x in v.split(":")]
        else:
            val = float(v)
            if k in ("poly.order", "lp.order", "lp.pred", "sol.fl", "sol.shape", "oned.win", "series.n", "series.layout", "ist.itr"):
                val = int(val)
        if "." in k:
            a, b = k.split(".", 1)
            out.setdefault(a, {})[b] = val
        else:
            out[k] = val
    if "calibration" in out:
        from .calibration import from_flat
        out["calibration"] = from_flat(out["calibration"])
    return out
