"""What a job's pulse program says about itself (from the job's own ``pulseprogram`` file, no Bruker text shipped).: Bruker states no licence for its pulse-program library, so Pheasant does not ship it. TopSpin keeps a copy of the program in every experiment
(``<expno>/pulseprogram``); its header is the user's own data and is read here with ``pphead.parse``. The name rules (exptype.py, kind_from_pulprog) stay first.

* ``entry(pulprog, expdir)``: the header of the job's own program; else, only when a local library exists (built by the user from their own TopSpin with
  tools/build_pp_library.py: ``PHEASANT_PPLIB=<file>`` or ``~/.pheasant/bruker_pp_library.json``), its entry; else None;
* ``title_kind(pulprog, indirect, expdir)``: the Pheasant kind from the header title when the name rules do not know the program (e.g. ``NOESY-TROSY``);
* ``is_trosy(pulprog, expdir)``: TROSY named in the header title or description (None when the header does not mention TROSY: the name rules decide);
* ``describe(pulprog, expdir)``: one line for the job list hover: title, transfer path, quadrature, flags.
PHEASANT_NO_PPLIB=1 switches all of it off (comparisons)."""
from __future__ import annotations

import json
import os
import re
from typing import List, Optional

_LIB = None
_HEAD = {}                     # path -> (mtime, size, parsed header)


def _off() -> bool:
    return bool(os.environ.get("PHEASANT_NO_PPLIB"))


def _load() -> dict:
    """an optional local library (never shipped): PHEASANT_PPLIB, else ~/.pheasant/bruker_pp_library.json"""
    global _LIB
    if _LIB is None:
        _LIB = {}
        for p in (os.environ.get("PHEASANT_PPLIB") or "", os.path.join(os.path.expanduser("~"), ".pheasant", "bruker_pp_library.json")):
            if p and os.path.isfile(p):
                try:
                    with open(p) as fh:
                        _LIB = json.load(fh)["programs"]
                    break
                except (OSError, ValueError, KeyError):
                    _LIB = {}
    return _LIB


def _name(pulprog) -> str:
    return str(pulprog or "").strip("<> ").strip()


def lookup(pulprog: str) -> Optional[dict]:
    """the entry of a program in the optional local library (a copy with a suffix such as ``.kpw`` falls back to the name without it)"""
    name = _name(pulprog)
    if not name or _off():
        return None
    lib = _load()
    if not lib:
        return None
    if name in lib:
        return lib[name]
    if name.lower() in lib:
        return lib[name.lower()]
    base = re.sub(r"\.[A-Za-z][A-Za-z0-9_]*$", "", name)                # a laboratory copy (hncacbgpwg3d.kpw); a numbered variant (.2) is its own program
    return lib.get(base) if base != name else None


def header(expdir: Optional[str], pulprog: str = "") -> Optional[dict]:
    """the parsed header of the pulse program kept in the experiment (``pulseprogram``, else ``lists/pp/<name>``); None when there is none"""
    if not expdir or _off():
        return None
    cands = [os.path.join(expdir, "pulseprogram")]
    if _name(pulprog):
        cands.append(os.path.join(expdir, "lists", "pp", os.path.basename(_name(pulprog))))
    for p in cands:
        try:
            st = os.stat(p)
        except OSError:
            continue
        hit = _HEAD.get(p)
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            if hit[2] is not None:
                return hit[2]
            continue
        try:
            from .pphead import parse
            e = parse(p)
        except Exception:
            continue
        if not e.get("version") and not e.get("title") and not e.get("description"):
            e = None                                                    # not a Bruker-style header
        if len(_HEAD) > 20000:
            _HEAD.clear()
        _HEAD[p] = (st.st_mtime, st.st_size, e)
        if e is not None:
            return e
    return None


def entry(pulprog: str, expdir: Optional[str] = None) -> Optional[dict]:
    return header(expdir, pulprog) or lookup(pulprog)


def title_kind(pulprog: str, indirect: List[str], expdir: Optional[str] = None) -> Optional[str]:
    e = entry(pulprog, expdir)
    if not e or not e.get("title"):
        return None
    from .autoassign.service import kind_from_pulprog
    t = re.sub(r"[^a-z0-9]", "", e["title"].lower())
    for cand in (t, re.sub(r"^(best|trosy)", "", t), re.sub(r"^(best|trosy)", "", re.sub(r"^(best|trosy)", "", t))):
        k = kind_from_pulprog(cand, indirect)
        if k:
            return k
    return None


def is_trosy(pulprog: str, expdir: Optional[str] = None) -> Optional[bool]:
    """True when the header names TROSY; False when it names TROSY without selecting a component ("no active peak selection"); None otherwise (the name rules
    decide: a laboratory program such as c13trosyhsqc.mt may not say it in its header)"""
    e = entry(pulprog, expdir)
    if not e:
        return None
    if (e.get("flags") or {}).get("trosy"):
        return True
    txt = " ".join([e.get("title") or ""] + list(e.get("description") or [])).lower()
    return False if "trosy" in txt else None


def describe(pulprog: str, expdir: Optional[str] = None) -> str:
    name = _name(pulprog)
    if not name:
        return ""
    e = entry(name, expdir)
    if not e:
        return "pulse program %s: no pulseprogram file in the experiment" % name if expdir and not _off() else ""
    fl = e.get("flags") or {}
    bits = [k.replace("_", " ") + (" " + ",".join(v) if isinstance(v, list) else "") for k, v in fl.items() if v]
    q = ", ".join("%s %s" % kv for kv in sorted((e.get("quadrature") or {}).items()))
    ver = " (avance-version %s)" % e["version"] if e.get("version") else ""
    return "pulse program %s%s%s%s%s%s%s" % (
        name, ver, "; " + e["title"] if e.get("title") else "", "; " + e["transfer"] if e.get("transfer") else "",
        "; quadrature " + q if q else "", "; aqseq " + e["aqseq"] if e.get("aqseq") else "", "; " + ", ".join(bits) if bits else "")
