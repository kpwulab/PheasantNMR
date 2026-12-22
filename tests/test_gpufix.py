"""repair-gpu: the decision steps of pheasant_nmr.gpufix with the probes replaced"""
from pheasant_nmr import gpufix as G


def _run(monkeypatch, probes, drv, pin_ok=True):
    seq = iter(probes)
    pins = []
    monkeypatch.setattr(G, "probe", lambda py=None: next(seq))
    monkeypatch.setattr(G, "driver_cuda", lambda: drv)
    monkeypatch.setattr(G, "_pin", lambda m: (pins.append(m), pin_ok)[1])
    msgs = []
    return G.repair(say=msgs.append), pins, msgs


BAD = dict(openmm="8.6.1", platforms=["Reference", "CPU", "CUDA"], gpu_platforms=[], gpu_errors={"CUDA": "CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222)"})
GOOD = dict(openmm="8.6.1", platforms=["Reference", "CPU", "CUDA"], gpu_platforms=["CUDA"], gpu_errors={})


def test_works_nothing_changes(monkeypatch):
    rc, pins, _ = _run(monkeypatch, [GOOD], (12, 4))
    assert rc == 0 and pins == []


def test_pin_to_the_driver_fixes(monkeypatch):
    rc, pins, _ = _run(monkeypatch, [BAD, GOOD], (12, 4))
    assert rc == 0 and pins == [4]


def test_one_version_lower_then_cpu(monkeypatch):
    rc, pins, msgs = _run(monkeypatch, [BAD, BAD, BAD, BAD], (12, 4))
    assert rc == 1 and pins == [4, 3] and "CPU" in msgs[-1]


def test_no_nvidia_gpu_is_cpu(monkeypatch):
    rc, pins, _ = _run(monkeypatch, [dict(openmm="8.6.1", platforms=["Reference", "CPU"], gpu_platforms=[], gpu_errors={})], None)
    assert rc == 0 and pins == []


def test_no_openmm(monkeypatch):
    rc, _, _ = _run(monkeypatch, [None], (12, 4))
    assert rc == 2


def test_check_only_changes_nothing(monkeypatch):
    monkeypatch.setattr(G, "probe", lambda py=None: BAD)
    monkeypatch.setattr(G, "driver_cuda", lambda: (12, 4))
    monkeypatch.setattr(G, "_pin", lambda m: (_ for _ in ()).throw(AssertionError("pip called")))
    assert G.repair(apply=False, say=lambda m: None) == 1
