"""Compare pheasant_nmr.structure.dssp with mkdssp on real structures (needs mkdssp and the structure files; not a pytest test).

    python tests/check_dssp_vs_mkdssp.py FILE.pdb [FILE2.pdb ...]
"""
import os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr.structure import dssp                                                         # noqa: E402


def mkdssp_ss(path, exe="mkdssp"):
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "x.dssp")
        r = subprocess.run([exe, "--output-format", "dssp", path, out], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("mkdssp failed: " + (r.stderr or r.stdout).strip()[:120])
        res, on = {}, False
        for ln in open(out):
            if ln.startswith("  #  RESIDUE"):
                on = True
                continue
            if on and ln[13] != "!":
                res[(ln[11], int(ln[5:10]))] = ln[16] if ln[16] != " " else "-"
    return res


def main():
    exe = os.environ.get("MKDSSP", "mkdssp")
    tot = agree = tot8 = agree8 = 0
    for f in sys.argv[1:]:
        mine = dssp.assign(f)
        try:
            ref = mkdssp_ss(f, exe)
        except RuntimeError as e:
            print("%-30s skipped (%s)" % (os.path.basename(f), e))
            continue
        to3 = lambda c: "H" if c in "HGI" else ("E" if c in "EB" else "L")
        n = a = a8 = 0
        for num, c8, c3 in zip(mine["nums"], mine["dssp"], mine["ss3"]):
            key = (mine["chain"], num)
            if key in ref:
                n += 1
                a += to3(ref[key]) == c3
                a8 += ref[key] == c8
        print("%-30s %4d residues: 3-state agreement %.1f %%, 8-state %.1f %%" % (os.path.basename(f), n, 100.0 * a / n, 100.0 * a8 / n))
        tot, agree, tot8, agree8 = tot + n, agree + a, tot8 + n, agree8 + a8
    print("all: %d residues, 3-state %.1f %%, 8-state %.1f %%" % (tot, 100.0 * agree / tot, 100.0 * agree8 / tot8))


if __name__ == "__main__":
    main()
