"""Compare the window functions of Pheasant NMR (GM, GMB, TM, TRI, EM, SP) with NMRPipe's, point by point, on the FID of one Bruker 1D experiment.

    python tests/check_windows_vs_nmrpipe.py /path/to/a/1D/experiment

Needs NMRPipe (``bruk2pipe``, ``nmrPipe``: the ``nmrbin`` folder of NMRPipe in the PATH, ``NMRBASE`` set). Not part of the test run. Result of on a 600 MHz 1H FID
(16315 points): relative differences GM 1e-4 .. 1e-3 (the Gaussian constant of NMRPipe is 1/(2 sqrt(ln 2)); the larger values are at the end of a window that
grows by e^16), GMB 8e-6, TM 1e-7, TRI 4e-7 (1e-4 for the default apex), EM 2e-7, SP 2e-6; the window is the ratio of the NMRPipe output to its input.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr import funcs as f                      # noqa: E402
from pheasant_nmr.bruker import read_jcamp               # noqa: E402
from pheasant_nmr.core import Axis, Spectrum             # noqa: E402


def rd(path):
    b = np.fromfile(path, dtype="<f4")
    n = int(b[99])
    return b[:512], b[512:][:n], b[512:][n:2 * n]


def main(job):
    a = read_jcamp(os.path.join(job, "acqus"))
    td, sw, sfo = int(a["TD"]), float(a["SW_h"]), float(a["SFO1"])
    with tempfile.TemporaryDirectory() as d:
        base = os.path.join(d, "base.fid")
        cmd = ["bruk2pipe", "-in", os.path.join(job, "fid"), "-bad", "0.0", "-noaswap", "-DMX", "-decim", str(a.get("DECIM", 2080)), "-dspfvs", str(a.get("DSPFVS", 20)),
               "-grpdly", str(a.get("GRPDLY", 67.98)), "-xN", str(td), "-xT", str(td // 2), "-xMODE", "DQD", "-xSW", str(sw), "-xOBS", str(sfo), "-xCAR", "4.7", "-xLAB", "1H",
               "-ndim", "1", "-out", base, "-verb", "-ov"]
        subprocess.run(cmd, check=True, capture_output=True)
        h, r, i = rd(base)
        n = len(r)
        ok = np.abs(r) > 1e-3 * np.abs(r).max()
        ax = Axis(label="1H", n=n, td=n, sw_hz=sw, obs_mhz=sfo, car_ppm=4.7, domain="time")
        cases = [("gm", ["GM", "-g1", "2", "-g2", "1", "-g3", "0.1"], dict(g1=2, g2=1, g3=0.1)),
                 ("gm", ["GM", "-g1", "3", "-g2", "2", "-g3", "0.3", "-c", "0.7"], dict(g1=3, g2=2, g3=0.3, c=0.7)),
                 ("gmb", ["GMB", "-lb", "-5", "-gb", "0.2"], dict(lb=-5, gb=0.2)), ("gmb", ["GMB", "-lb", "3", "-gb", "0"], dict(lb=3, gb=0)),
                 ("tm", ["TM", "-t1", "100", "-t2", "200"], dict(t1=100, t2=200)), ("tri", ["TRI", "-loc", "5000", "-lHi", "0.2", "-rHi", "0.1"], dict(loc=5000, lhi=0.2, rhi=0.1)),
                 ("em", ["EM", "-lb", "3", "-c", "0.5"], dict(lb=3, c=0.5)), ("sp", ["SP", "-off", "0.5", "-end", "0.98", "-pow", "2", "-c", "0.5"], dict(off=0.5, end=0.98, pow=2, c=0.5))]
        for typ, args, kw in cases:
            out = os.path.join(d, "x.fid")
            subprocess.run(["nmrPipe", "-in", base, "-fn"] + args + ["-out", out, "-ov"], check=True, capture_output=True)
            ro = rd(out)[1]
            ref = np.where(ok, ro / np.where(r == 0, 1, r), np.nan)
            mine = f.apod(Spectrum((r + 1j * i).astype(complex), [ax]), type=typ, **kw).data.real
            mine = np.where(ok, mine / np.where(r == 0, 1, r), np.nan)
            m = ok & np.isfinite(ref) & (np.abs(ref) > 1e-9)
            print(f"{typ:4s} {kw}: max relative difference {np.max(np.abs(mine[m] / ref[m] - 1)):.1e}")


if __name__ == "__main__":
    main(sys.argv[1])
