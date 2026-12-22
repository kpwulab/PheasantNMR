"""autoProcess of one job in its own process (autoPilot). The spectra of a run used to be threads of the server process; Python runs one thread at a time
(the GIL), so 8 spectra "at a time" shared about 2 cores of 32 (ICV68: 7 threads at 30-40 % each; disk idle). Each spectrum now runs here, a separate process, so N at a
time use N cores .

python -m pheasant_nmr.autoprocess.worker EXPDIR OUT.json --dims 2|3 [--workers N]
Progress: lines "fraction<TAB>message" appended to OUT.json.progress; the result (headless.run2d / run3d) is written to OUT.json at the end. SIGTERM stops a 3D at its next
cube (the cancel of auto3d)."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("expdir")
    ap.add_argument("out")
    ap.add_argument("--dims", type=int, choices=(2, 3), required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--hn-region", default="", help="HI,LO ppm: the 1H region of an HN-detected spectrum")
    ap.add_argument("--keep-aromatic", action="store_true", help="a 13C-HSQC keeps the aromatic 1H region when it holds signals (autoPilot)")
    a = ap.parse_args(argv)
    from . import headless as H
    cancel = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: cancel.set())
    prog = open(a.out + ".progress", "a", buffering=1)

    def say(m, fr=None):
        prog.write("%s\t%s\n" % ("" if fr is None else "%.4f" % float(fr), str(m).replace("\n", " ")[:120]))
    try:
        reg = tuple(float(x) for x in a.hn_region.split(",")) if a.hn_region else None
        r = H.run2d(a.expdir, progress=say, hn_region=reg, keep_aromatic=a.keep_aromatic) if a.dims == 2 else H.run3d(a.expdir, progress=say, cancel=cancel, workers=a.workers, hn_region=reg)
    except Exception as e:
        r = dict(ok=False, reason="%s: %s" % (type(e).__name__, e))
    if cancel.is_set() and not r.get("ok"):
        r = dict(ok=False, reason="stopped")
    tmp = a.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(r, fh, default=str)
    os.replace(tmp, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
