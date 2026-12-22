"""Stop in the 1D stack (Save): a cancelled batch finishes the experiment that is running and does not start the next ones."""
import time

from pheasant_nmr import batch


def test_cancel_batch_stops_before_the_next_experiment(monkeypatch):
    monkeypatch.setattr(batch, "process_experiment", lambda d, p, o: (time.sleep(0.2) or dict(exp=d, ok=True, skipped=False, files=[], note="", kind="x")))
    jid = batch.start_batch("/tmp", list("abcdef"), {})
    time.sleep(0.3)
    assert batch.cancel_batch(jid)["cancelled"] is True
    for _ in range(50):
        if batch.batch_status(jid)["finished"]:
            break
        time.sleep(0.1)
    st = batch.batch_status(jid)
    assert st["finished"] and st["cancelled"] and 1 <= st["done"] < 6
