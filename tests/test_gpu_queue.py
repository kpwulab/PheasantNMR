"""pheasant_nmr.gpu_queue: one job per GPU, first in first out, a job can ask for a card or take the first free one; the cards are simulated (PHEASANT_GPUS)."""
import os
import subprocess
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pheasant_nmr import gpu_queue as Q                       # noqa: E402


@pytest.fixture(autouse=True)
def cards(tmp_path, monkeypatch):
    monkeypatch.setenv("PHEASANT_GPU_QUEUE_DIR", str(tmp_path / "q"))
    monkeypatch.setenv("PHEASANT_GPUS", "0,1")


def test_cards_and_a_single_job():
    assert [g["index"] for g in Q.list_gpus()] == [0, 1]
    with Q.acquire("structure", "run A") as s:
        assert s.index == 0 and s.env() == {"CUDA_VISIBLE_DEVICES": "0"}
        st = Q.status()
        assert st["gpus"][0]["state"] == "busy" and st["gpus"][0]["job"]["label"] == "run A" and st["gpus"][1]["state"] == "free" and st["waiting"] == []
    assert Q.status()["gpus"][0]["state"] == "free"


def test_the_second_job_takes_the_other_card_and_the_third_waits_for_the_first_to_end():
    a = Q.acquire("structure", "A")
    b = Q.acquire("4d", "B")
    assert (a.index, b.index) == (0, 1)
    got = {}

    def third():
        got["slot"] = Q.acquire("structure", "C", poll=0.05, timeout=10)
    th = threading.Thread(target=third)
    th.start()
    time.sleep(0.4)
    assert "slot" not in got and Q.status()["waiting"][0]["label"] == "C" and Q.status()["waiting"][0]["position"] == 1
    b.release()
    th.join(5)
    assert got["slot"].index == 1                                              # the card that became free
    a.release()
    got["slot"].release()
    assert all(g["state"] == "free" for g in Q.status()["gpus"])


def test_a_job_that_asks_for_a_card_waits_for_that_card_even_when_the_other_is_free():
    a = Q.acquire("structure", "A", device=1)
    assert a.index == 1
    with pytest.raises(TimeoutError):
        Q.acquire("4d", "B", device=1, poll=0.05, timeout=0.4)                 # asked for GPU 1, which is busy; GPU 0 is free and is NOT taken
    assert Q.status()["gpus"][0]["state"] == "free" and Q.status()["waiting"] == []        # the failed wait left no ticket
    c = Q.acquire("4d", "C", device="auto")
    assert c.index == 0
    a.release()
    c.release()


def test_first_in_first_out_and_an_older_job_for_a_card_goes_first():
    a = Q.acquire("x", "A", device=0)
    order = []

    def job(label, device):
        s = Q.acquire("x", label, device=device, poll=0.05, timeout=15)
        order.append((label, s.index))
        time.sleep(0.15)
        s.release()
    t1 = threading.Thread(target=job, args=("older, card 0", 0))
    t1.start()
    time.sleep(0.3)
    t2 = threading.Thread(target=job, args=("younger, any", "auto"))     # a free card (1) exists, so it runs at once on card 1 ...
    t2.start()
    t2.join(5)
    assert order[0] == ("younger, any", 1)
    a.release()                                                         # ... and the older one gets card 0 when it is released
    t1.join(5)
    assert order[1] == ("older, card 0", 0)


def test_cpu_is_not_queued_and_wrong_devices_are_refused():
    s = Q.acquire("x", "cpu job", device="cpu")
    assert s.index is None and s.env() == {}
    with pytest.raises(ValueError):
        Q.acquire("x", "bad", device=7)
    with pytest.raises(ValueError):
        Q.acquire("x", "bad", device="two")
    a, b = Q.acquire("x", "A"), Q.acquire("x", "B")
    stop = {"v": False}
    th = threading.Timer(0.3, lambda: stop.update(v=True))
    th.start()
    with pytest.raises(InterruptedError):
        Q.acquire("x", "C", poll=0.05, cancel=lambda: stop["v"])
    a.release()
    b.release()


def test_a_job_that_dies_releases_its_card_and_a_dead_waiting_ticket_is_dropped(tmp_path):
    code = ("import os, sys, time\nsys.path.insert(0, %r)\nfrom pheasant_nmr import gpu_queue as Q\ns = Q.acquire('x', 'victim', device=0)\nprint('got', s.index, flush=True)\ntime.sleep(60)\n"
            % os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env=dict(os.environ))
    assert p.stdout.readline().strip() == "got 0"
    assert Q.status()["gpus"][0]["state"] == "busy"
    with pytest.raises(TimeoutError):
        Q.acquire("x", "blocked", device=0, poll=0.05, timeout=0.3)
    p.kill()
    p.wait()
    s = Q.acquire("x", "after the crash", device=0, poll=0.05, timeout=5)        # the operating system released the lock
    assert s.index == 0
    s.release()
    # a waiting ticket of a process that is gone is removed
    d = os.path.join(Q.queue_dir(), "tickets")
    open(os.path.join(d, "00000000000000000001-999999.json"), "w").write('{"kind": "x", "label": "ghost", "user": "", "pid": 999999, "device": "auto", "created": 0, "state": "waiting", "gpu": null}')
    assert Q.status()["waiting"] == []
    with Q.acquire("x", "not behind the ghost", poll=0.05, timeout=3) as s2:
        assert s2.index == 0


# ------------------------------------------------------------------------------------------------ the structure run reserves a card
def _run(tmp_path, **opts):
    import json
    d = tmp_path / "run-x"
    d.mkdir()
    (d / "setup.json").write_text(json.dumps(dict(options=opts)))
    from pheasant_nmr.structure.calc3d import runner
    return runner, runner.Run(str(d))


def test_a_structure_run_takes_a_card_waits_for_one_and_a_cpu_run_does_not_queue(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    runner, r = _run(tmp_path, device="gpu", gpu_index="auto")
    s0 = runner.reserve_gpu(r)
    assert s0.index == 0 and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert "GPU 0 reserved" in open(os.path.join(r.dir, "log.txt")).read()
    other = Q.acquire("4d", "other job")                                      # takes card 1
    assert other.index == 1
    got = {}
    def waiting_run():
        try:
            got["slot"] = runner.reserve_gpu(runner.Run(r.dir))
        except runner.Cancelled:
            got["cancelled"] = True
    th = threading.Thread(target=waiting_run)
    th.start()
    time.sleep(2.6)                                                            # the run polls every 2 s and writes why it waits
    import json
    st = json.load(open(os.path.join(r.dir, "status.json")))
    assert "slot" not in got and st["state"] == "running" and "waiting for a GPU" in st["message"] and "ahead" in st["message"]
    open(os.path.join(r.dir, "cancel.flag"), "w").write("1")                  # stopping a waiting run
    th.join(8)
    assert not th.is_alive() and "slot" not in got and got.get("cancelled")    # the waiting run ended with Cancelled and left no ticket
    assert Q.status()["waiting"] == []
    os.remove(os.path.join(r.dir, "cancel.flag"))
    s0.release()
    other.release()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    runner2, rc = _run(tmp_path / "cpu" if (tmp_path / "cpu").mkdir() is None else tmp_path, device="cpu")
    assert runner2.reserve_gpu(rc) is None and "CUDA_VISIBLE_DEVICES" not in os.environ
    assert all(g["state"] == "free" for g in Q.status()["gpus"]) and Q.status()["waiting"] == []


def test_without_an_nvidia_gpu_the_run_starts_as_before(tmp_path, monkeypatch):
    monkeypatch.setenv("PHEASANT_GPUS", "")                                    # no card is known
    runner, r = _run(tmp_path, device="gpu")
    assert runner.reserve_gpu(r) is None
