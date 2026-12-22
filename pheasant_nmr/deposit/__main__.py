import sys
from .package import build

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m pheasant_nmr.deposit RUN_DIR [OUT_DIR]")
    r = build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print("written to", r["folder"], ":", ", ".join(r["files"]))
    for c in r["checks"]:
        print("[%s] %s%s" % (c["level"], c["check"], (": " + c["detail"][:200]) if c["detail"] else ""))
