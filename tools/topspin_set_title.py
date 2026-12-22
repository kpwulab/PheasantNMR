#!/usr/bin/env python3
"""Write the sample information into the TopSpin title of every experiment of a data set (author; the set of 15-20 experiments copied from a template on one machine).

Pheasant shows the title in the hover of the job list (as the notes of the experiment), so the first line says which template (and version) recorded the data.

usage (plain Python 3, no extra package; run on the spectrometer workstation before or after the acquisition):
  python3 topspin_set_title.py DATASET_DIR --template PheasantTemplate_NAME_v1 --protein ICV68 \
      --conc "0.3 mM" --labeling "13C,15N" --buffer "20 mM NaPi pH 6.5, 50 mM NaCl" --temp 298 --d2o 5 \
      [--construct "residues 1-81, GSGS tag"] [--note "free text"] [--expnos 1-20] [--keep] [--dry-run]

Each experiment gets (pdata/1/title):
  line 1 the template and its version PheasantTemplate_NAME_v1
  line 2 expno and pulse program expno 5: hncacbgpwg3d
  then protein, construct, labeling, concentration, buffer, D2O, temperature, note (only the ones given)
  --keep appends the old title below the new lines; the old title is always saved as title.bak (once: an earlier backup is not overwritten)
"""
import argparse
import os
import re
import sys


def expnos(dataset, spec):
    have = sorted(int(x) for x in os.listdir(dataset) if x.isdigit() and os.path.isfile(os.path.join(dataset, x, "acqu")) or
                  x.isdigit() and os.path.isfile(os.path.join(dataset, x, "acqus")))
    if not spec:
        return have
    want = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            want.update(range(int(a), int(b) + 1))
        elif part.strip():
            want.add(int(part))
    return [e for e in have if e in want]


def pulprog(expdir):
    for fn in ("acqu", "acqus"):
        p = os.path.join(expdir, fn)
        if os.path.isfile(p):
            m = re.search(r"##\$PULPROG=\s*<([^>]*)>", open(p, errors="replace").read())
            if m:
                return m.group(1)
    return "?"


def main(argv=None):
    ap = argparse.ArgumentParser(description="write the sample information into the TopSpin titles of a data set")
    ap.add_argument("dataset")
    ap.add_argument("--template", required=True, help="template name and version, e.g. PheasantTemplate_NAME_v1")
    ap.add_argument("--protein", required=True)
    ap.add_argument("--construct", default="")
    ap.add_argument("--labeling", default="", help="e.g. 13C,15N or 2H,13C,15N or ILVY methyl")
    ap.add_argument("--conc", default="", help="e.g. 0.3 mM")
    ap.add_argument("--buffer", default="")
    ap.add_argument("--d2o", default="", help="percent D2O")
    ap.add_argument("--temp", default="", help="K")
    ap.add_argument("--note", default="")
    ap.add_argument("--expnos", default="", help="e.g. 1-20 or 1,3,5-9 (default: every experiment)")
    ap.add_argument("--keep", action="store_true", help="keep the old title below the new lines")
    ap.add_argument("--dry-run", action="store_true", help="show the titles, write nothing")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.dataset):
        sys.exit("no such data set: %s" % a.dataset)
    info = [("protein", a.protein), ("construct", a.construct), ("labeling", a.labeling), ("concentration", a.conc), ("buffer", a.buffer),
            ("D2O", (a.d2o + " %") if a.d2o and not a.d2o.endswith("%") else a.d2o), ("temperature", (a.temp + " K") if a.temp and a.temp.replace(".", "").isdigit() else a.temp),
            ("note", a.note)]
    lines_info = ["%s: %s" % (k, v) for k, v in info if v]
    todo = expnos(a.dataset, a.expnos)
    if not todo:
        sys.exit("no experiment found in %s" % a.dataset)
    for e in todo:
        ed = os.path.join(a.dataset, str(e))
        tdir = os.path.join(ed, "pdata", "1")
        tf = os.path.join(tdir, "title")
        old = open(tf, errors="replace").read().strip() if os.path.isfile(tf) else ""
        new = [a.template, "expno %d: %s" % (e, pulprog(ed))] + lines_info
        if a.keep and old:
            new += ["", "previous title:", old]
        text = "\n".join(new) + "\n"
        if a.dry_run:
            print("---- %s" % tf)
            print(text, end="")
            continue
        os.makedirs(tdir, exist_ok=True)
        if old and not os.path.isfile(tf + ".bak"):
            open(tf + ".bak", "w").write(old + "\n")
        open(tf, "w").write(text)
        back = open(tf).read()
        if back != text:
            sys.exit("could not write %s" % tf)
        print("expno %-3d %-24s title written" % (e, pulprog(ed)))
    if not a.dry_run:
        print("%d titles written in %s (old titles kept as title.bak)" % (len(todo), a.dataset))


if __name__ == "__main__":
    main()
