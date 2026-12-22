import threading
import numpy as np
import pytest
from test_nus_echo_antiecho import write_exp
from pheasant_nmr.parallel import ProcessingCancelled
from pheasant_nmr.threed import process_3d, read_bruker_3d
from pheasant_nmr.nus import process_nus_3d

@pytest.mark.parametrize('nus',[False,True])
def test_cancel_during_processing(tmp_path,nus):
    cancel=threading.Event()
    pts=[(0,0),(1,1),(2,2)] if nus else None
    rows=np.ones((12 if nus else 192,128),complex)
    p=tmp_path/'exp';write_exp(p,rows,(4,5),pts)
    def progress(msg,frac=None):
        if msg==('reconstruction (IST)' if nus else 'direct dimension (1H)'):
            cancel.set()
    opts=dict(workers=1,cancel=cancel,progress=progress)
    with pytest.raises(ProcessingCancelled):
        if nus:process_nus_3d(str(p),**opts)
        else:process_3d(read_bruker_3d(str(p)),**opts)
    # A new run uses a new event; cancellation must not poison later processing.
    opts.update(cancel=threading.Event(),progress=None)
    if nus:out=process_nus_3d(str(p),ist=dict(itr=2),**opts)
    else:out=process_3d(read_bruker_3d(str(p)),**opts)
    assert np.isfinite(out.data).all()
