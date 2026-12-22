"""Make OpenMM's GPU work on this computer, or say clearly that it does not (``pheasant repair-gpu``; also the last step of the installer).

OpenMM compiles its GPU kernels with NVRTC. ``pip install openmm[cuda12]`` brings the newest NVRTC (12.9), and the kernels of a newer NVRTC cannot be loaded by an older
driver (CUDA_ERROR_UNSUPPORTED_PTX_VERSION, 222; driver 550 = CUDA 12.4). The repair holds NVRTC and nvcc at the CUDA version of the driver, then one version lower; when no
CUDA kernel compiles, OpenCL or the CPU is what the structures use (the answer says which)."""
from __future__ import annotations

import re
import subprocess
import sys
from typing import List, Optional, Tuple


def driver_cuda() -> Optional[Tuple[int, int]]:
    """the CUDA version the NVIDIA driver supports (``nvidia-smi``), None without an NVIDIA GPU"""
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
        m = re.search(r"CUDA Version: (\d+)\.(\d+)", r.stdout)
        return (int(m.group(1)), int(m.group(2))) if m else None
    except Exception:
        return None


def probe(py: Optional[str] = None) -> Optional[dict]:
    """OpenMM of ``py`` (default: this Python) in a fresh process: platforms, gpu_platforms (a context with a custom-force kernel was made), gpu_errors"""
    from .structure.calc3d import service
    return service._can_openmm(py or sys.executable)


def _pip(*pk: str) -> bool:
    return subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *pk], capture_output=True, text=True).returncode == 0


def _pin(minor: int) -> bool:
    return _pip("nvidia-cuda-nvrtc-cu12<12.%d" % (minor + 1), "nvidia-cuda-nvcc-cu12<12.%d" % (minor + 1))


def repair(apply: bool = True, say=print) -> int:
    """0: a GPU works (or none is there: CPU), 1: an NVIDIA GPU is there but only the CPU / OpenCL works, 2: OpenMM is not installed"""
    info = probe()
    if not info:
        say("OpenMM is not installed in this Python: structures are off (pip install openmm pdbfixer)")
        return 2
    drv = driver_cuda()
    plats = info.get("platforms") or []
    good = info.get("gpu_platforms") or []
    if "CUDA" in good:
        say("OpenMM %s: the GPU works (CUDA%s)" % (info.get("openmm"), ", OpenCL" if "OpenCL" in good else ""))
        return 0
    if drv is None or "CUDA" not in plats:
        say("OpenMM %s: %s" % (info.get("openmm"), ("works on the GPU through " + ", ".join(good)) if good else "no NVIDIA GPU / CUDA build: the structures run on the CPU (quick size; 5b needs a GPU)"))
        return 0
    err = (info.get("gpu_errors") or {}).get("CUDA", "")
    say("OpenMM %s lists CUDA but it does not work (%s); the driver supports CUDA %d.%d" % (info.get("openmm"), err or "no reason given", drv[0], drv[1]))
    if not apply:
        say("run `pheasant repair-gpu` to hold NVRTC at the CUDA version of the driver")
        return 1
    if drv[0] == 12 and drv[1] < 9:
        tried: List[int] = []
        for minor in (drv[1], drv[1] - 1):
            if minor < 0 or minor in tried:
                continue
            tried.append(minor)
            say("NVRTC and nvcc held at CUDA 12.%d ..." % minor)
            if _pin(minor):
                info = probe()
                if info and "CUDA" in (info.get("gpu_platforms") or []):
                    say("done: the GPU works (CUDA) with NVRTC 12.%d" % minor)
                    return 0
        info = probe() or info
    good = (info or {}).get("gpu_platforms") or []
    if good:
        say("CUDA does not work here; OpenMM uses %s for the structures (slower than CUDA)" % ", ".join(good))
    else:
        say("no GPU platform works: the structures run on the CPU (quick size; 5b needs a GPU). Update the NVIDIA driver to use the GPU.")
    return 1
