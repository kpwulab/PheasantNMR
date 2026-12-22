"""What the experiment information page shows: what was recorded, from the Bruker parameter files, the pulse program comments and the list files.

Everything is read, nothing is guessed silently: a delay is shown with the name and the description the pulse program gives it and the file the value
comes from, a list with the place it was found (the experiment folder, or ``lists/<type>/<name>`` as named in ``acqus``), and a time that is derived
(loop counter x loop delay) says so. Only reading; the raw Bruker files are never written.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

from . import paths

from .bruker import list_has_unitless_times, loop_delay, nus_schedule_2d, read_jcamp, read_list, list_path, counter_times, _label, LIST_NAMES, _TIME_LISTS

# the lists/<folder> TopSpin keeps each list type in, and the acqus key that names the list in use
_LIST_DIRS = dict(vdlist=("vd", "VDLIST"), vclist=("vc", "VCLIST"), vplist=("vp", "VPLIST"), vtlist=("vt", "VTLIST"), valist=("va", "VALIST"),
                  fq1list=("f1", "FQ1LIST"), fq2list=("f2", "FQ2LIST"), fq3list=("f3", "FQ3LIST"))
_MIXING = re.compile(r"mixing|spin.?lock|diffusion time|big delta|little delta|\bnoe\b.*time|exchange time|relaxation time", re.I)
_DOC = re.compile(r"^;\s*(d|p|l|cnst|pl|sp)\s*(\d+)\s*:\s*(.*)$", re.I)


def _read(expdir, name):
    try:
        return read_jcamp(os.path.join(expdir, name))
    except OSError:
        return None


def _num(a, key, i):
    v = (a or {}).get(key)
    return v[i] if isinstance(v, list) and 0 <= i < len(v) else None


def _fmt_time(seconds):
    if seconds is None:
        return ""
    s = abs(seconds)
    return f"{seconds:g} s" if s >= 1 else f"{seconds * 1e3:g} ms" if s >= 1e-3 else f"{seconds * 1e6:g} us"


def topspin_version(expdir):
    """The TopSpin that wrote the parameter files, from the first line of ``acqus`` (``Parameter file, TopSpin 4.3.0``; older: ``TOPSPIN  Version 3.2``)."""
    try:
        first = open(os.path.join(expdir, "acqus"), errors="replace").readline()
    except OSError:
        return ""
    m = re.search(r"TOPSPIN\s+Version\s+([\d.]+)|TopSpin\s+([\d.]+(?:\s+pl\s+\d+)?)", first, re.I)
    return (m.group(1) or m.group(2)) if m else ""


def _clock(epoch):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(int(epoch))) if isinstance(epoch, (int, float)) and epoch > 0 else ""


def run_time(expdir):
    """The time the acquisition took: ``DATE`` minus ``DATE_START`` of ``acqus`` (wall clock, so a pause is included). ``DATE_START`` is written by newer
    TopSpin only: in the data seen so far every job of TopSpin 3.6.4, 4.1.3, 4.2.0 and 4.3.0 has it and none of 3.6.2 or older. Without it nothing is
    shown as a time (no estimate), and ``note`` says why."""
    a = _read(expdir, "acqus") or {}
    ver, start, end = topspin_version(expdir), a.get("DATE_START"), a.get("DATE")
    if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end >= start > 0:
        return dict(topspin=ver, start=_clock(start), end=_clock(end), elapsed_s=int(end - start), note="")
    return dict(topspin=ver, start="", end=_clock(end), elapsed_s=None,
                note="No start time in this experiment: the acquisition time is recorded only by TopSpin 3.6.4 and newer (DATE_START)" + (f"; this one was written by TopSpin {ver}." if ver else "."))


def title_lines(expdir):
    """All non-empty lines of the TopSpin title of the experiment (``pdata/<n>/title``, the lowest processing number that has one): what the person typed at the
    spectrometer, often the experiment, the sample, the concentrations, the temperature and the solvent, one per line. [] when there is none."""
    base = os.path.join(expdir, "pdata")
    try:
        names = sorted((n for n in os.listdir(base) if n.isdigit()), key=int)
    except OSError:
        return []
    for n in names:
        for t in ("title", "Title"):
            p = os.path.join(base, n, t)
            if os.path.isfile(p):
                try:
                    return [ln.strip() for ln in open(p, errors="replace").read().splitlines() if ln.strip()]
                except OSError:
                    return []
    return []


def experiment(expdir):
    a = _read(expdir, "acqus") or {}
    title = ""
    for t in ("pdata/1/title", "pdata/1/Title"):
        p = os.path.join(expdir, t)
        if os.path.isfile(p):
            title = open(p, errors="replace").read().strip().splitlines()[0:1]
            title = title[0] if title else ""
            break
    lines = title_lines(expdir)
    date = a.get("DATE")
    return dict(
        name=os.path.basename(expdir.rstrip("/")), title=title, title_lines=lines, title_text=" · ".join(lines), pulprog=str(a.get("PULPROG", "")).strip(),
        date=time.strftime("%Y-%m-%d %H:%M", time.localtime(int(date))) if isinstance(date, (int, float)) and date > 0 else "",
        instrument=str(a.get("INSTRUM", "")), probe=str(a.get("PROBHD", "")), solvent=str(a.get("SOLVENT", "")),
        temperature_k=a.get("TE"), ns=a.get("NS"), ds=a.get("DS"), rg=a.get("RG"), d1_s=_num(a, "D", 1),
        aunm=str(a.get("AUNM", "")), run=run_time(expdir))


def channels(expdir):
    """The RF channels that were used (``NUC<n>`` not ``off``): nucleus, base frequency BF, operating frequency SFO, offset O (Hz and ppm of SFO). The
    order is that of the channels; 1H, 13C, 15N, 31P ... show up as they were set, nothing is added for a nucleus that was not set."""
    a = _read(expdir, "acqus") or {}
    out = []
    for n in range(1, 9):
        nuc = str(a.get(f"NUC{n}", "") or "").strip("<> ")
        if not nuc or nuc.lower() == "off":
            continue
        sfo, bf, o = (float(a.get(f"{k}{n}", 0) or 0) for k in ("SFO", "BF", "O"))
        out.append(dict(channel=f"f{n}", nucleus=_label(nuc), bf_mhz=bf or None, sfo_mhz=sfo or None, o_hz=o, o_ppm=(o / sfo if sfo else None)))
    return out


def dimensions(expdir):
    """Per acquired dimension, direct first: nucleus, frequency, carrier, SW, TD, mode, NUS grid."""
    out = []
    for i, fn in enumerate(("acqus", "acqu2s", "acqu3s", "acqu4s")):
        a = _read(expdir, fn)
        if a is None:
            break
        td, nus = int(a.get("TD", 0) or 0), int(a.get("NusTD", 0) or 0)
        if i and td <= 1 and nus <= 1:
            continue
        sfo, o1, swh = float(a.get("SFO1", 0) or 0), float(a.get("O1", 0) or 0), float(a.get("SW_h", 0) or 0)
        mode = int(a.get("FnMODE", 0) or 0) if i else None
        out.append(dict(
            dim="F%d" % (len(out) + 1) if len(out) else "F(direct)", file=fn, nucleus=_label(a.get("NUC1", "")), sfo_mhz=sfo, bf_mhz=a.get("BF1"),
            o1_hz=o1, o1_ppm=(o1 / sfo if sfo else None), sw_hz=swh, sw_ppm=(swh / sfo if sfo else None),
            td=td, complex_points=(td // 2 if td else None), nus_grid_td=nus if nus > 1 and nus != td else None,
            mode={0: "QF", 1: "QSEQ", 2: "TPPI", 3: "States", 4: "States-TPPI", 5: "States-TPPI", 6: "echo-antiecho", 7: "QF-no-freq"}.get(mode, str(mode)) if i and mode is not None else "",
            fnmode=mode, acquisition_time_ms=((td // 2) / swh * 1e3 if swh and td > 1 else None)))
    return out


def nus(expdir):
    from .threed import nus_info
    try:                                                              # a 4D NUS: its own summary; the tab 4D spectra reconstructs it
        from .nus4d import service as _s4
        if _s4.is_4d(expdir):
            i = _s4.info(expdir)
            if i["nus"]["is_nus"]:
                return dict(sampled=i["nus"]["n"], grid=list(i["grid"]), amount_percent=round(100.0 * i["nus"]["fraction"], 1), nuslist=True, four_d=True)
    except Exception:
        pass
    try:
        n = nus_info(expdir)
    except Exception:
        n = None
    if not n:
        a2 = _read(expdir, "acqu2s")
        try:
            nl = nus_schedule_2d(expdir, a2) if a2 else None
        except ValueError:
            nl = None
        if nl is None:
            return None
        g = int(a2["NusTD"]) // 2
        return dict(sampled=len(nl), grid=[g], amount_percent=round(100.0 * len(nl) / g, 1), nuslist=True)
    return dict(sampled=n.get("sampled"), grid=list(n.get("grid") or []), amount_percent=n.get("amount"), nuslist=os.path.isfile(os.path.join(expdir, "nuslist")))


def data_roots(expdir):
    """The folders a file of this experiment may really lie in: the experiment folder itself and, for the job of a combined project whose files are links, the folder the
    experiment's ``acqus`` really is in (a link that leaves both is not followed: nothing else is read)"""
    root = Path(expdir).resolve()
    out = [root]
    try:
        real = Path(os.path.realpath(os.path.join(expdir, "acqus"))).parent
        if real != root:
            out.append(real)
    except OSError:
        pass
    return out


def in_data_roots(path, roots):
    try:
        r = Path(path).resolve()
    except OSError:
        return False
    return any(r.is_relative_to(x) for x in roots)


def pulse_program_text(expdir):
    """(path, lines) of the pulse program that was run: ``pulseprogram``, else ``lists/pp/<name>``, else ``pulseprogram.precomp``; None when there is none."""
    root = Path(expdir).resolve()
    a = _read(expdir, "acqus") or {}
    name = os.path.basename(str(a.get("PULPROG", "")).strip("<>"))
    for path in (root / "pulseprogram", root / "lists" / "pp" / name, root / "pulseprogram.precomp"):
        if name or path.name != name:
            if path.is_file() and in_data_roots(path, data_roots(expdir)):      # a job of a combined project holds links to its data folder
                return str(path.relative_to(root)), path.read_text(errors="replace").splitlines()
    return None, []


def delays(expdir):
    """Delays, pulses, loop counters and constants that the pulse program documents (``;d8 : mixing time``), with their values from ``acqus`` (D in s,
    P in us); ``mixing`` is the subset whose description names a mixing / spin-lock / diffusion time. A parameter without a comment is not listed."""
    a = _read(expdir, "acqus") or {}
    src, lines = pulse_program_text(expdir)
    items, seen = [], set()
    for ln in lines:
        m = _DOC.match(ln.strip())
        if not m:
            continue
        kind, idx, text = m.group(1).lower(), int(m.group(2)), m.group(3).strip()
        if (kind, idx) in seen:
            continue
        seen.add((kind, idx))
        key = {"d": "D", "p": "P", "l": "L", "cnst": "CNST", "pl": "PLW", "sp": "SPW"}[kind]
        v = _num(a, key, idx)
        if v is None:
            continue
        unit = {"d": "s", "p": "us", "l": "", "cnst": "", "pl": "W", "sp": "W"}[kind]
        shown = _fmt_time(v) if kind == "d" else (f"{v:g} us" if kind == "p" else f"{v:g}" + (f" {unit}" if unit else ""))
        items.append(dict(name=f"{kind}{idx}", description=re.sub(r"\s*\[.*?\]\s*$", "", text), value=v, unit=unit, shown=shown,
                          source=f"acqus {key}[{idx}]", mixing=bool(_MIXING.search(text))))
    return dict(program_source=src, mixing=[i for i in items if i["mixing"]], all=[i for i in items if i["name"][0] in "dplc"][:400])


def lists(expdir):
    """The list files of the experiment (vdlist, vclist, ...), each with where it was found.

    A list is searched in (1) the experiment folder itself (old TopSpin saves ``vdlist`` / ``vclist`` there), (2) ``lists/<type>/<name>`` with the name that
    ``acqus`` gives (VDLIST = <name>). Other files of ``lists/<type>/`` are named as candidates and not used. For a loop-counter list (vclist) the time of each
    counter comes from a two-column time file of the experiment folder if there is one, else it is *derived* when the pulse program documents one loop delay
    (``;d31: length of single cpmg loop``): counter x that delay, and says so."""
    a = _read(expdir, "acqus") or {}
    root = Path(expdir)
    out = []
    for name in LIST_NAMES:
        folder, key = _LIST_DIRS[name]
        used = list_path(expdir, name)
        ref = str(a.get(key, "") or "").strip("<> ")
        cand_dir = root / "lists" / folder
        candidates = sorted(f.name for f in cand_dir.iterdir() if f.is_file() and not f.name.startswith("nuslist")) if cand_dir.is_dir() else []
        if not used and not candidates:
            continue
        vals = read_list(used, name) if used else []
        item = dict(unitless=bool(used and list_has_unitless_times(used, name)), name=name, acqus_name=ref, path=(os.path.relpath(used, expdir) if used else None), where=("experiment folder" if used and os.path.dirname(used) == str(root) else
                    (f"lists/{folder}/" if used else "not found")), n=len(vals), values=vals,
                    unit="ms" if name in _TIME_LISTS else ("MHz or Hz" if name.startswith("fq") else ("K" if name == "vtlist" else "counts" if name == "vclist" else "")),
                    candidates=[c for c in candidates if c != (os.path.basename(used) if used else "")], derived=None)
        if name == "vclist" and vals:
            t = counter_times(expdir, vals)
            if t:
                item["derived"] = dict(times_ms=t, how="from a time file in the experiment folder")
            else:
                ld = loop_delay(expdir)
                if ld:
                    item["derived"] = dict(times_ms=[c * ld["ms"] for c in vals], how=f"counter x {ld['name']} ({ld['ms']:g} ms): \"{ld['description']}\"; derived, check against your pulse program")
        out.append(item)
    return out


def saved_results(expdir):
    """What Pheasant NMR saved for this experiment: files with the time written and the shape."""
    import json
    p = paths.index_path(expdir)
    if not os.path.isfile(p):
        return []
    try:
        idx = json.load(open(p))
    except (OSError, ValueError):
        return []
    return [dict(file=s.get("file"), kind=s.get("kind"), shape=s.get("shape"), written=s.get("written"), pheasant=s.get("pheasant")) for s in idx.get("spectra", [])]


def collect(expdir):
    return dict(experiment=experiment(expdir), channels=channels(expdir), dimensions=dimensions(expdir), nus=nus(expdir), delays=delays(expdir), lists=lists(expdir), saved=saved_results(expdir))
