"""Regenerate data/reference/exp11 with the real NMRPipe.

Pheasant NMR's time-domain data are written in NMRPipe format (bruk2pipe cannot read
this console's float64 ser), NMRPipe's own functions process them, and
pipe2ucsf converts the result.  Needs nmrglue and the lab NMRPipe install.
"""
import os, subprocess, sys
import numpy as np
import nmrglue as ng

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pheasant_nmr as w

EXP = os.path.join(ROOT, "data", "dataset-A1", "11")
REF = os.path.join(ROOT, "data", "reference", "exp11")
PARAMS = dict(p0=-44.5, p1=0.0, p0_2=0.0, p1_2=0.0)   # phases found on this data set
INIT = "/opt/software/nmrpipe/com/nmrInit.linux235_64.com"
os.makedirs(REF, exist_ok=True)

s = w.read_bruker(EXP)
n1, _, n2 = s.data.shape
rows = s.data.reshape(n1 * 2, n2).astype(np.complex64)      # cos,sin,cos,sin,...
ax = s.axes
udic = {"ndim": 2,
        0: dict(sw=ax[0].sw_hz, obs=ax[0].obs_mhz, car=ax[0].car_ppm * ax[0].obs_mhz, size=n1 * 2,
                label=ax[0].label, encoding="states", time=True, complex=True),
        1: dict(sw=ax[1].sw_hz, obs=ax[1].obs_mhz, car=ax[1].car_ppm * ax[1].obs_mhz, size=n2,
                label=ax[1].label, encoding="direct", time=True, complex=True)}
ng.pipe.write(os.path.join(REF, "test.fid"), ng.pipe.create_dic(udic), rows, overwrite=True)

com = f"""#!/bin/csh
source {INIT}
nmrPipe -in test.fid \\
| nmrPipe -fn SP -off 0.5 -end 1.00 -pow 1 -c 1.0 \\
| nmrPipe -fn ZF -auto \\
| nmrPipe -fn FT -auto \\
| nmrPipe -fn PS -p0 {PARAMS['p0']} -p1 {PARAMS['p1']} -di \\
| nmrPipe -fn EXT -x1 12ppm -xn 5.5ppm -sw \\
| nmrPipe -fn TP \\
| nmrPipe -fn SP -off 0.5 -end 1.00 -pow 1 -c 1.0 \\
| nmrPipe -fn ZF -auto \\
| nmrPipe -fn FT -auto \\
| nmrPipe -fn PS -p0 {PARAMS['p0_2']} -p1 {PARAMS['p1_2']} -di \\
   -ov -out ref.ft2
/opt/bin/pipe2ucsf ref.ft2 ref.ucsf
"""
open(os.path.join(REF, "nmrpipe_proc.com"), "w").write(com)
subprocess.run(["tcsh", "nmrpipe_proc.com"], cwd=REF, check=True, stdout=subprocess.DEVNULL)
# same recipe with POLY -auto after the direct and the indirect phasing (as in nmrproc.com)
poly = com.replace("| nmrPipe -fn TP", "| nmrPipe -fn POLY -auto \\\n| nmrPipe -fn TP")
poly = poly.replace("-di \\\n   -ov -out ref.ft2", "-di \\\n| nmrPipe -fn POLY -auto \\\n   -ov -out ref_poly.ft2")
poly = poly.replace("/opt/bin/pipe2ucsf ref.ft2 ref.ucsf", "")
open(os.path.join(REF, "nmrpipe_proc_poly.com"), "w").write(poly)
subprocess.run(["tcsh", "nmrpipe_proc_poly.com"], cwd=REF, check=True, stdout=subprocess.DEVNULL)
print("reference regenerated in", REF)
