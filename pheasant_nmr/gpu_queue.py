"""GPU jobs are queued: one job per GPU at a time, first in first out; with several GPUs a job can ask for one card or take the first free one.

Used by the structure calculation and by the 4D reconstruction. The jobs are separate processes (with several users, separate servers on one computer),
so the state lives in a folder: ``~/.pheasant/gpu-queue`` (``PHEASANT_GPU_QUEUE_DIR``).

* one lock file per GPU (``gpu<k>.lock``); the job that runs on GPU k holds an exclusive lock on it for as long as it runs. The lock belongs to the process: when the job
  ends or dies, the operating system releases it, so a crashed job cannot block a card.
* one ticket per job (``tickets/*.json``: kind, label, user, pid, the card asked for, time). A ticket is waiting or running; a waiting ticket whose process is gone is removed.
* the order: a waiting job takes a free card only when no older waiting job could use that card too.
* ``device``: ``"auto"`` (any card, the first free one), an integer or a numeral string (that card only: the job waits for it even when another card is free), ``"cpu"`` (no queue at all).

Which cards exist: ``PHEASANT_GPUS`` ("0,1"; also hides cards), else ``nvidia-smi``, else ``torch.cuda``; none -> no GPU jobs can be queued.
The module does not start or stop anything and does not look at what a job does on its card.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Callable, Dict, List, Optional, Tuple

try:                                                     # Linux, macOS
    import fcntl
except ImportError:                                      # Windows: msvcrt (not tested there)
    fcntl = None                                         # type: ignore
    import msvcrt                                        # type: ignore


def queue_dir() -> str:
    d = os.environ.get("PHEASANT_GPU_QUEUE_DIR") or os.path.join(os.path.expanduser("~"), ".pheasant", "gpu-queue")
    os.makedirs(os.path.join(d, "tickets"), exist_ok=True)
    return d


# ------------------------------------------------------------------------------------------------------------------------------ the cards
def list_gpus() -> List[Dict]:
    """[{index, name, memory_mb, memory_used_mb}] of the cards that can be used (see the module text)."""
    env = os.environ.get("PHEASANT_GPUS")
    if env is not None:
        return [dict(index=int(x), name="GPU %s (PHEASANT_GPUS)" % x.strip(), memory_mb=None, memory_used_mb=None) for x in env.split(",") if x.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            res = []
            for ln in out.stdout.splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 4:
                    res.append(dict(index=int(p[0]), name=p[1], memory_mb=int(float(p[2])), memory_used_mb=int(float(p[3]))))
            if res:
                return res
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return [dict(index=i, name=torch.cuda.get_device_name(i), memory_mb=int(torch.cuda.get_device_properties(i).total_memory / 2 ** 20), memory_used_mb=None)
                    for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return []


# ------------------------------------------------------------------------------------------------------------------------------ files and locks
def _alive(pid: int) -> bool:
    from .procutil import alive
    return alive(pid)


def _trylock(fd: int) -> bool:
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:                                                                    # pragma: no cover
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        return True
    except OSError:
        return False


def _unlock(fd: int) -> None:
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        else:                                                                    # pragma: no cover
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


def _tickets() -> List[Dict]:
    """all live tickets, oldest first; the tickets of dead processes are removed."""
    d = os.path.join(queue_dir(), "tickets")
    out = []
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        try:
            t = json.load(open(p))
        except (OSError, ValueError):
            continue
        if not _alive(int(t.get("pid") or 0)):
            try:
                os.remove(p)
            except OSError:
                pass
            continue
        t["_file"] = p
        out.append(t)
    return out


def _parse_device(device) -> Optional[int] | str:
    if device is None or str(device).lower() in ("auto", "gpu", "cuda", ""):
        return "auto"
    if str(device).lower() == "cpu":
        return "cpu"
    try:
        return int(str(device).lower().replace("gpu", "").replace("cuda:", "").strip())
    except ValueError:
        raise ValueError("device must be auto, cpu or the number of a GPU, not %r" % (device,))


def _wants(t: Dict, gpus: List[int]) -> List[int]:
    r = t.get("device", "auto")
    return list(gpus) if r == "auto" else [r]


class Slot:
    """What ``acquire`` returns: ``index`` is the card (None for the CPU); use it as a context manager or call ``release``."""

    def __init__(self, index: Optional[int], ticket: Optional[str] = None, fd: Optional[int] = None):
        self.index, self._ticket, self._fd = index, ticket, fd

    def release(self) -> None:
        if self._fd is not None:
            _unlock(self._fd)
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._ticket:
            try:
                os.remove(self._ticket)
            except OSError:
                pass
            self._ticket = None

    def __enter__(self) -> "Slot":
        return self

    def __exit__(self, *a) -> None:
        self.release()

    def env(self) -> Dict[str, str]:
        """the environment that makes a process see only this card (``CUDA_VISIBLE_DEVICES``)."""
        return {} if self.index is None else {"CUDA_VISIBLE_DEVICES": str(self.index)}


def acquire(kind: str, label: str = "", device="auto", poll: float = 1.0, on_wait: Optional[Callable[[Dict], None]] = None, timeout: Optional[float] = None,
            cancel: Optional[Callable[[], bool]] = None) -> Slot:
    """Wait for a card and take it. ``on_wait(info)`` is called at every poll while waiting: ``info`` = dict(position, ahead, holders, gpu). ``cancel()`` returning True ends the wait with
    ``InterruptedError``; ``timeout`` (seconds) with ``TimeoutError``. ``device``: see the module text."""
    dev = _parse_device(device)
    if dev == "cpu":
        return Slot(None)
    gpus = [g["index"] for g in list_gpus()]
    if not gpus:
        raise RuntimeError("no GPU found (nvidia-smi and torch see none; PHEASANT_GPUS is not set)")
    if dev != "auto" and dev not in gpus:
        raise ValueError("GPU %s does not exist here (cards: %s)" % (dev, ", ".join(map(str, gpus))))
    q = queue_dir()
    now = time.time_ns()
    tf = os.path.join(q, "tickets", "%020d-%d.json" % (now, os.getpid()))
    ticket = dict(kind=kind, label=label, user=os.environ.get("USER") or os.environ.get("USERNAME") or "", pid=os.getpid(), device=dev, created=time.time(), state="waiting", gpu=None)
    json.dump(ticket, open(tf, "w"))
    t0 = time.time()
    try:
        while True:
            live = _tickets()
            mine = next((t for t in live if t["_file"] == tf), None)
            if mine is None:                                                       # removed by hand
                json.dump(ticket, open(tf, "w"))
                mine = dict(ticket, _file=tf)
                live = _tickets()
            want = _wants(mine, gpus)
            older = [t for t in live if t["state"] == "waiting" and t["_file"] < tf]
            for g in want:
                if any(g in _wants(t, gpus) for t in older):
                    continue                                                         # an older job could use this card: it goes first
                fd = os.open(os.path.join(q, "gpu%d.lock" % g), os.O_RDWR | os.O_CREAT, 0o666)
                if _trylock(fd):
                    ticket.update(state="running", gpu=g)
                    json.dump(ticket, open(tf, "w"))
                    return Slot(g, tf, fd)
                os.close(fd)
            if on_wait:
                holders = [dict(kind=t["kind"], label=t["label"], gpu=t.get("gpu")) for t in live if t["state"] == "running"]
                on_wait(dict(position=len(older) + 1, ahead=len(older), holders=holders, gpu=want))
            if cancel and cancel():
                raise InterruptedError("stopped while waiting for a GPU")
            if timeout is not None and time.time() - t0 > timeout:
                raise TimeoutError("no GPU free after %.0f s" % timeout)
            time.sleep(poll)
    except BaseException:
        try:
            os.remove(tf)
        except OSError:
            pass
        raise


def status() -> Dict:
    """for the page: the cards with what runs on them, and the waiting jobs in order."""
    gpus = list_gpus()
    live = _tickets()
    running = {t.get("gpu"): t for t in live if t["state"] == "running"}
    cards = []
    for g in gpus:
        t = running.get(g["index"])
        cards.append(dict(g, state="busy" if t else "free", job=(dict(kind=t["kind"], label=t["label"], user=t["user"], since=t["created"]) if t else None)))
    waiting = [dict(position=i + 1, kind=t["kind"], label=t["label"], user=t["user"], device=t["device"], since=t["created"]) for i, t in enumerate([t for t in live if t["state"] == "waiting"])]
    return dict(gpus=cards, waiting=waiting, queue_dir=queue_dir())
