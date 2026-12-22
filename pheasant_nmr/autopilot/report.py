"""The report of an autoPilot run, as text and as the sections of a PDF.

From the run's own record (setup.json, state.json, log.txt): the inputs, every step with its verdict, time and numbers, the pre-analysis findings, the warnings
(the alternatives tried and the one kept), the hold, the axis check, the HSQC alignment and folds, the picking (tables, calibration), the backbone and side-chain
retries, and the log."""
from __future__ import annotations

import json
import os
from typing import List, Tuple


def _flat(d, prefix="") -> List[str]:
    """the scalar numbers of a step, one "key value" each (nested dicts with a prefix; lists counted)"""
    out = []
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out += _flat(v, prefix + k + ".")
        elif isinstance(v, list):
            if v and all(isinstance(x, dict) for x in v):
                continue                                                # the retry tables: written as tables below
            out.append("%s%s %s" % (prefix, k, ", ".join(str(x) for x in v)))
        elif isinstance(v, float):
            out.append("%s%s %.4g" % (prefix, k, v))
        elif v is not None:
            out.append("%s%s %s" % (prefix, k, v))
    return out


def sections(project: str, run: str) -> Tuple[str, List[dict]]:
    """(title, sections for pdfreport.build)"""
    from .service import _run_dir, _read
    from .. import __version__, __codename__
    d = _run_dir(project, run)
    if not d:
        raise ValueError("no autoPilot run %s" % run)
    st = _read(d, "state.json", {}) or {}
    su = _read(d, "setup.json", {}) or {}
    rid = os.path.basename(d)
    S = []
    S.append(dict(kind="text", title="Run", lines=[
        "%s (project %s), Pheasant NMR %s %s" % (rid, os.path.basename(os.path.normpath(project)), __version__, __codename__),
        "state: %s%s" % (st.get("state"), (" - " + st["message"]) if st.get("message") else ""),
        "level %s; sequence %d residues (first %s, tag %s); template %s; structure route %s" % (
            su.get("level"), len(su.get("sequence") or ""), su.get("first") or 1, su.get("tag") or "-", (su.get("template") or {}).get("name") or "none",
            su.get("structure_method") or "-"),
        "picking %s; created %s, updated %s" % (su.get("picking") or "decoy", st.get("created", "-"), st.get("updated", "-"))]))
    roles, tabs = st.get("roles") or {}, (st.get("picking") or {}).get("tables") or {}
    S.append(dict(kind="table", title="Spectra", head=["job", "kind", "role", "processing", "peaks", "peak table (rows)"],
                  rows=[[s.get("job"), s.get("kind"), roles.get(s.get("job"), "primary"), s.get("process"), s.get("peaks"), tabs.get(s.get("job"), "")]
                        for s in su.get("spectra") or []]))
    steps = st.get("steps") or []
    S.append(dict(kind="table", title="Steps", head=["step", "verdict", "started", "seconds"],
                  rows=[[x.get("title") or x.get("name"), x.get("status"), x.get("started", ""), x.get("seconds", "")] for x in steps]))
    for x in steps:
        nums = _flat(x.get("numbers"))
        if nums:
            S.append(dict(kind="text", title="%s: numbers" % (x.get("title") or x.get("name")), lines=nums))
    if st.get("hold"):
        h = st["hold"]
        S.append(dict(kind="text", title="On hold at %s" % h.get("step"), lines=[h.get("reason", "")] + _flat(h.get("numbers"))))
    fl = [("%s: %s" % (f.get("level"), f.get("text"))) for f in st.get("findings") or []]
    if fl:
        S.append(dict(kind="text", title="Pre-analysis", lines=fl))
    wl = [("%s (%s): %s" % (w.get("step"), w.get("level"), w.get("text"))) for w in st.get("warnings") or []]
    if wl:
        S.append(dict(kind="text", title="Warnings and the alternatives tried", lines=wl))
    br = [r for r in st.get("backbone_retry") or [] if "method" in r]
    if br:
        ch = next((r["chosen"] for r in st["backbone_retry"] if "chosen" in r), "")
        S.append(dict(kind="table", title="Backbone picking fallback (kept: %s)" % ch, head=["picking", "confident", "counted", "%"],
                      rows=[[r["method"], r["confident"], r["counted"], r["pct"]] for r in br]))
    sr = [r for r in st.get("side_retry") or [] if "name" in r]
    if sr:
        ch = next((r["chosen"] for r in st["side_retry"] if "chosen" in r), "")
        S.append(dict(kind="table", title="Side-chain retry (kept: %s)" % ch, head=["step", "confident", "atoms", "%", "found"],
                      rows=[[r["name"], r.get("confident"), r.get("atoms"), r.get("pct"), r.get("found", "")] for r in sr]))
    ax = st.get("axis_check") or {}
    if ax:
        S.append(dict(kind="table", title="Axis check against the HSQC spectra", head=["job", "result"], rows=[[j, (v or {}).get("text", "")] for j, v in ax.items()]))
    al = st.get("hsqc_alignment")
    if al:
        S.append(dict(kind="text", title="HSQC alignment", lines=[json.dumps(al, default=str)[:3000]]))
    cal = (st.get("picking") or {}).get("calibration") or {}
    if cal:
        S.append(dict(kind="table", title="Calibration of the 3D against the HSQC roots", head=["job", "kind", "heavy atom (ppm)", "1H (ppm)", "matched", "against"],
                      rows=[[j, c.get("kind", ""), c.get("d_heavy", ""), c.get("d_h", ""), c.get("n", ""), c.get("against", "")] for j, c in cal.items()]))
    sw = (st.get("spinweave") or {}).get("numbers")
    if sw:
        S.append(dict(kind="text", title="SpinWeave", lines=_flat(sw)))
    lp = os.path.join(d, "log.txt")
    if os.path.isfile(lp):
        S.append(dict(kind="text", title="Log", lines=open(lp, errors="replace").read().splitlines()))
    return "autoPilot report: %s" % rid, S


def text(project: str, run: str) -> Tuple[str, str]:
    """(text, file name): the same sections as plain text"""
    title, S = sections(project, run)
    L = [title, "=" * len(title), ""]
    for s in S:
        L += [s["title"], "-" * len(s["title"])]
        if s["kind"] == "text":
            L += s["lines"]
        elif s["kind"] == "table":
            rows = [[str(c) for c in r] for r in [s["head"]] + s["rows"]]
            w = [max(len(r[i]) if i < len(r) else 0 for r in rows) for i in range(len(s["head"]))]
            L += ["  ".join(r[i].ljust(w[i]) if i < len(r) else "" for i in range(len(w))).rstrip() for r in rows[:1]]
            L += ["  ".join("-" * n for n in w)]
            L += ["  ".join(r[i].ljust(w[i]) if i < len(r) else "" for i in range(len(w))).rstrip() for r in rows[1:]]
        L.append("")
    return "\n".join(L) + "\n", "autopilot-%s-report.txt" % title.split(": ")[-1]
