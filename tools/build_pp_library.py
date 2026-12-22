"""Build the Bruker pulse-program library of Pheasant (author; TopSpin 4.5 and 5.1 libraries in /path/to/software).

usage: python tools/build_pp_library.py PP_DIR_4.5 PP_DIR_5.1 OUT.json

the output holds Bruker header text and is NOT shipped with Pheasant (Bruker states no licence for its pulse-program library). Pheasant reads the
header of the pulseprogram file kept in each experiment instead (pplib.py, pphead.py). A user with TopSpin may build a local copy from their own installation
(OUT = ~/.pheasant/bruker_pp_library.json, or any file named by PHEASANT_PPLIB); it is then used only for jobs without a pulseprogram file.

The pulse programs are read as text (never run). For each program: the header (name, avance-version, the experiment title of the third line, the description),
$CLASS / $DIM, the transfer path (F1(H) -> F3(N) -> F2(Ca -> Cb,t1) -> ...) with the nucleus of each evolution period, aqseq, the quadrature scheme of each
indirect period (macros F1PH / F1EA / F1QF / F2PH / ...; the older igrad EA / ip / id0 style), flags from the description (echo-antiecho per period, constant /
semi-constant time, TROSY, BEST, sensitivity improvement, H-2 decoupling), the parameter set, and the Pheasant experiment name and kind. Programs present in both
libraries take the 5.1 text; the versions they appear in are listed."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pheasant_nmr.pphead import parse  # noqa: E402  (the header parser lives in the package: the job's own pulseprogram file)


def classify(e: dict) -> dict:
    """the Pheasant experiment name and kind of a program (exptype + kind_from_pulprog), the indirect nuclei from the transfer path in Bruker order (acqu2s, acqu3s)"""
    from pheasant_nmr.exptype import program_name
    from pheasant_nmr.autoassign.service import kind_from_pulprog
    ev = e["evolution"]
    ts = sorted(ev, key=lambda t: int(t[1:]))
    direct = ts[-1] if ts and len(ts) == (int(e["dim"][0]) if e["dim"][:1].isdigit() else 0) else None
    ind = [ev[t]["nucleus"] for t in ts if t != direct]
    ind_bruker = ind[::-1]                                               # t1 is acqu3s in a 3D (F1), t2 acqu2s (F2); a 2D: t1 = acqu2s
    nm = program_name(e["name"], ind[0] if ind else "") or ""
    try:
        k = kind_from_pulprog(e["name"], [n or "" for n in ind_bruker])
    except Exception:
        k = None
    if not k and e["title"]:                                            # the title of the header when the name is not known (e.g. NOESY-TROSY of an older Pheasant)
        try:
            k = kind_from_pulprog(re.sub(r"[^a-z0-9]", "", e["title"].lower()), [n or "" for n in ind_bruker])
        except Exception:
            k = None
    return dict(pheasant_name=nm, kind=k, indirect_nuclei=ind_bruker)


def main():
    d45, d51, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    lib = {}
    for ver, d in (("4.5", d45), ("5.1", d51)):
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if fn.startswith(".") or not os.path.isfile(p):
                continue
            try:
                e = parse(p)
            except Exception as ex:
                e = dict(name=fn, error=str(ex))
            prev = lib.get(fn)
            e["topspin"] = (prev["topspin"] if prev else []) + [ver]
            if prev and prev.get("version") != e.get("version"):
                e["changed_from_4.5"] = prev.get("version")
            lib[fn] = e
    for e in lib.values():
        if "error" not in e:
            e.update(classify(e))
    meta = dict(source="Bruker TopSpin 4.5 and 5.1 pulse-program libraries (read as text)", built_by="tools/build_pp_library.py", n=len(lib),
                only_45=sorted(k for k, v in lib.items() if v["topspin"] == ["4.5"]), only_51=sorted(k for k, v in lib.items() if v["topspin"] == ["5.1"]))
    json.dump(dict(meta=meta, programs=lib), open(outp, "w"), indent=0, sort_keys=True)
    print("programs", len(lib), "| only 4.5", len(meta["only_45"]), "| only 5.1", len(meta["only_51"]),
          "| changed", sum(1 for v in lib.values() if "changed_from_4.5" in v), "| with a kind", sum(1 for v in lib.values() if v.get("kind")))


if __name__ == "__main__":
    main()
