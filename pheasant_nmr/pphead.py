"""The header of a Bruker pulse program, read as text (never run). TopSpin keeps a copy of the program in every experiment (``pulseprogram``), so the
description of the experiment comes from the user's own data; Pheasant ships no Bruker text.

``parse(path)`` / ``parse_text(text, name)``: name, avance-version, the experiment title (third line), the description, $CLASS / $DIM, the transfer path with the
nucleus of each evolution period, aqseq, the quadrature scheme of each indirect period (F1PH / F1EA / ...; the older igrad EA / ip / id0 style) and flags from the
description (echo-antiecho, constant / semi-constant time, TROSY, BEST, sensitivity improvement, H-2 decoupling, NUS). Also used by tools/build_pp_library.py."""
import os
import re

NUC = [(r"^(H|1H|H'|H''|HN|Hali\w*|Ha|Hb|Haliph\.?|H\(N\))", "1H"), (r"^(N|15N|N')", "15N"), (r"^(C|13C|Ca|Cb|C'|C=O|CO|Caliph\.?|Cali|Car\w*|Cg|Cd|C\w*)", "13C"),
       (r"^(P|31P)", "31P"), (r"^(F|19F)", "19F"), (r"^(D|2H)", "2H")]


def nucleus(label: str):
    lab = label.strip().split("->")[-1].strip()
    lab = re.sub(r"\s+", "", lab)
    for rx, n in NUC:
        if re.match(rx, lab):
            return n
    return None


def parse(path: str) -> dict:
    with open(path, errors="replace") as fh:
        return parse_text(fh.read(), os.path.basename(path))


def parse_text(txt: str, name: str) -> dict:
    lines = txt.splitlines()
    com = [ln[1:].rstrip() for ln in lines if ln.startswith(";")]
    code = [ln for ln in lines if ln.strip() and not ln.startswith(";") and not ln.startswith("#")]
    out = dict(name=name)
    hdr = [c for c in com[:60]]
    out["version"] = next((re.search(r"\(([^)]*)\)", c).group(1) for c in hdr if c.lower().startswith("avance-version") and "(" in c), "")
    i_av = next((i for i, c in enumerate(hdr) if c.lower().startswith("avance-version")), None)
    title, desc = "", []
    if i_av is not None:
        rest = hdr[i_av + 1:]
        if rest and rest[0].strip() and not rest[0].startswith("$") and len(rest[0].strip()) <= 40 and not re.search(r"sequence|correlation", rest[0], re.I):
            title, rest = rest[0].strip(), rest[1:]
        for c in rest:
            if c.startswith("$") or re.match(r"^\s*[A-Z]\.\s?[A-Z]?\.?\s", c) or re.match(r"^\(?[A-Z][a-z]+ [A-Z]\.", c.strip()):
                break
            if c.strip():
                desc.append(c.strip())
    out["title"] = title
    out["description"] = desc[:16]
    for key in ("CLASS", "DIM", "TYPE", "SUBTYPE"):
        m = next((re.match(r"\$%s=(.*)" % key, c) for c in com if re.match(r"\$%s=" % key, c)), None)
        out[key.lower()] = m.group(1).strip() if m else ""
    path_line = next((c.strip() for c in desc if "->" in c and re.search(r"F\d\(", c)), "")
    out["transfer"] = path_line
    evo = {}
    for m in re.finditer(r"F(\d)\(([^()]*?),\s*t(\d)\)", path_line):
        ch, lab, t = m.group(1), m.group(2), int(m.group(3))
        evo["t%d" % t] = dict(channel="f%s" % ch, label=lab.strip(), nucleus=nucleus(lab))
    out["evolution"] = evo
    m = next((re.search(r"aqseq\s+(\d+)", c) for c in code if re.search(r"^\s*aqseq\s+\d+", c)), None)
    out["aqseq"] = m.group(1) if m else ""
    quad = {}
    for c in code:
        for mm in re.finditer(r"\bF(\d)(PH|EA|QF|I|QSEQ|TPPI)\(", c):
            quad.setdefault("F%s" % mm.group(1), mm.group(2))
    if not quad:                                                        # the older style: igrad EA (echo-antiecho), ip / id0 by hand
        if any(re.search(r"\bigrad\s+EA", c) for c in code):
            quad["F1"] = "EA (igrad, older style)"
        elif any(re.search(r"\bip\d+\b", c) for c in code) and any(re.search(r"\bid\d+\b", c) for c in code):
            quad["F1"] = "PH (ip / id, older style)"
    out["quadrature"] = quad
    d = " ".join(desc).lower()
    ea = re.findall(r"echo/antiecho[^()]*\((t\d)\)", d)
    out["flags"] = dict(
        echo_antiecho=sorted(set(ea)) or (["t1"] if "echo/antiecho" in d else []),
        constant_time=sorted(set(re.findall(r"(?<!semi-)constant time in (t\d)", d))) or (["t1"] if re.search(r"(?<!semi-)constant time version", d) else []),
        semi_constant_time=sorted(set(re.findall(r"semi-constant time in (t\d)", d))),
        trosy=("trosy" in title.lower() or "trosy" in d) and "no active peak selection" not in d,      # hncogphb3d2 uses the TROSY effect without selecting a component
        best=title.lower().startswith("best") or out["name"].lower().startswith("b_") or "best" in d.split(),
        sensitivity_improvement="sensitivity improvement" in d,
        h2_decoupling="h-2 decoupling" in d or "2h decoupling" in d,
        nus="non-uniform" in d or "nus" in d.split())
    ps = next((re.search(r"use parameterset\s+([A-Z0-9_\-\.]+)", c, re.I) for c in desc if "parameterset" in c.lower()), None)
    out["parameterset"] = ps.group(1) if ps else ""
    fn = next((re.search(r"FnMODE:\s*(.*)", c) for c in com if "FnMODE:" in c), None)
    out["fnmode_comment"] = fn.group(1).strip() if fn else ""
    return out
