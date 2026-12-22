"""A small reader and writer of the STAR syntax, enough for NEF and for the loops of NMR-STAR (BMRB).

``parse(text)`` returns ``[block, ...]``; a block is ``dict(name, frames=[frame, ...])``; a frame is ``dict(name, tags={tag: value}, loops=[loop, ...])``
and a loop ``dict(tags=[tag, ...], rows=[[value, ...], ...])``. Tags outside any ``save_`` frame (and a bare ``loop_`` in a block) go into a frame with the
name ``""``. Values are strings; ``.`` and ``?`` are kept as they are (callers decide what a null is). The writer quotes what needs it.
"""
from __future__ import annotations

import re


def _tokens(text: str):
    """Words, quoted strings and ; text fields of a STAR text as (value, quoted) pairs; comments are dropped."""
    i, n = 0, len(text)
    line_start = True
    while i < n:
        c = text[i]
        if c == "\n":
            line_start = True
            i += 1
            continue
        if c in " \t\r":
            i += 1
            continue
        if c == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == ";" and line_start:                       # a text field: from ; at the start of a line to the next ; at the start of a line
            j = text.find("\n;", i + 1)
            if j < 0:
                j = n
            yield text[i + 1:j].strip("\n"), True
            i = j + 2
            line_start = False
            continue
        line_start = False
        if c in "'\"":                                    # the quote closes at a matching quote that is followed by white space
            j = i + 1
            while j < n:
                if text[j] == c and (j + 1 >= n or text[j + 1] in " \t\r\n"):
                    break
                if text[j] == "\n":
                    break
                j += 1
            yield text[i + 1:j], True
            i = j + 1
            continue
        j = i
        while j < n and text[j] not in " \t\r\n":
            j += 1
        yield text[i:j], False
        i = j


def parse(text: str) -> list:
    blocks, block, frame, loop = [], None, None, None

    def need_block():
        nonlocal block
        if block is None:
            block = dict(name="", frames=[])
            blocks.append(block)

    def need_frame():
        nonlocal frame
        need_block()
        if frame is None:
            frame = dict(name="", tags={}, loops=[])
            block["frames"].append(frame)

    toks = list(_tokens(text))
    k = 0
    while k < len(toks):
        v, quoted = toks[k]
        low = v.lower() if not quoted else ""
        if low.startswith("data_"):
            block = dict(name=v[5:], frames=[])
            blocks.append(block)
            frame = loop = None
        elif low.startswith("save_") and len(v) > 5:
            need_block()
            frame = dict(name=v[5:], tags={}, loops=[])
            block["frames"].append(frame)
            loop = None
        elif low == "save_":
            frame = loop = None
        elif low == "loop_":
            need_frame()
            loop = dict(tags=[], rows=[])
            frame["loops"].append(loop)
            k += 1
            while k < len(toks) and not toks[k][1] and toks[k][0].startswith("_"):      # the tags of the loop
                loop["tags"].append(toks[k][0])
                k += 1
            vals = []
            while k < len(toks):
                w, q = toks[k]
                wl = "" if q else w.lower()
                if wl in ("stop_", "loop_", "save_") or wl.startswith("data_") or (not q and w.startswith("_")) or (wl.startswith("save_") and len(w) > 5):
                    break
                vals.append(w)
                k += 1
            nt = len(loop["tags"])
            if nt:
                loop["rows"] = [vals[i:i + nt] for i in range(0, len(vals) - nt + 1, nt)]
            if k < len(toks) and not toks[k][1] and toks[k][0].lower() == "stop_":
                k += 1
            loop = None
            continue
        elif not quoted and v.startswith("_"):
            need_frame()
            if k + 1 < len(toks):
                frame["tags"][v] = toks[k + 1][0]
                k += 1
        k += 1
    return blocks


def frames_of(blocks: list, category: str) -> list:
    """Every frame whose ``sf_category`` (``_xxx.sf_category`` or ``_xxx.Sf_category``) equals ``category``."""
    out = []
    for b in blocks:
        for f in b["frames"]:
            cat = next((v for t, v in f["tags"].items() if t.lower().endswith(".sf_category")), None)
            if cat == category:
                out.append(f)
    return out


def loop_of(frame: dict, prefix: str):
    """The loop of a frame whose tags start with ``prefix`` (for example ``_nef_peak.``); None when there is none."""
    for lp in frame["loops"]:
        if lp["tags"] and lp["tags"][0].lower().startswith(prefix.lower()):
            return lp
    return None


def rows_as_dicts(loop: dict) -> list:
    """The rows of a loop as dicts keyed by the part of the tag after the last dot."""
    keys = [t.rsplit(".", 1)[-1] for t in loop["tags"]]
    return [dict(zip(keys, r)) for r in loop["rows"]]


def null(v) -> bool:
    return v is None or v in (".", "?", "")


def num(v):
    """A STAR value as a float, None for a null or something that is not a number."""
    if null(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- writing
_PLAIN = re.compile(r"^[^\s'\"#;_$][^\s'\"]*$")


def q(v) -> str:
    """One value as STAR text: None is ``.``, anything that needs it is quoted."""
    if v is None:
        return "."
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.6g}" if abs(v) < 1e9 and (abs(v) >= 1e-4 or v == 0) else f"{v:.6e}"
    s = str(v)
    if s == "":
        return "."
    if _PLAIN.match(s) and s.lower() not in ("loop_", "stop_", "global_") and not s.lower().startswith(("data_", "save_")) and s not in (".", "?"):
        return s
    if "'" not in s:
        return f"'{s}'"
    if '"' not in s:
        return f'"{s}"'
    return "\n;\n" + s + "\n;\n"


def tag_lines(prefix: str, tags: dict, indent: str = "   ") -> list:
    w = max((len(prefix) + len(k) for k in tags), default=0) + 2
    return [f"{indent}{(prefix + k).ljust(w)}{q(v)}" for k, v in tags.items()]


def loop_lines(prefix: str, columns: list, rows: list, indent: str = "   ") -> list:
    """``columns`` tag names without the prefix; ``rows`` lists of values. Nothing is written for a loop without rows (an empty loop is not valid)."""
    if not rows:
        return []
    out = [f"{indent}loop_"] + [f"{indent}   {prefix}{c}" for c in columns] + [""]
    for r in rows:
        out.append(f"{indent}   " + "  ".join(q(v) for v in r))
    out += ["", f"{indent}stop_"]
    return out
