import json
import numpy as np
import pytest
from test_nus_echo_antiecho import write_exp
from pheasant_nmr import calibration
from pheasant_nmr.phaser import State
from pheasant_nmr.threed import read_bruker_3d,process_3d
from pheasant_nmr.nus import process_nus_3d
from pheasant_nmr.ucsf import write_ucsf,read_ucsf


def test_notes_and_confirmation_survive_reload(tmp_path):
    p=tmp_path/'exp';write_exp(p,np.ones((12,128),complex),(6,5),[(0,0),(1,1),(2,2)])
    (p/'pulseprogram').write_text(';Processing\n;SR(F1): 1/4 SWH(F1)\n;SR(F2): unknown expression\n')
    notes=calibration.suggestions(str(p))
    assert notes[0]['hz']==-1500 and notes[0]['sr_hz']==1500
    assert notes[0]['ppm']==-1.875 and notes[0]['line']==2 and notes[1]['ppm'] is None
    s=State(str(p));assert s.calibration3d['offsets']['f1']==0
    s.set_plane('f1f3'); original=s.spec.axes[0].car_ppm
    s.calibration3d=calibration.normalize(dict(offsets={'f1':1.875},decisions={'f1':'applied'}))
    s.set_plane('f1f3');assert s.spec.axes[0].car_ppm==original+1.875
    s.set_plane('f2f3');s.set_plane('f1f3');assert s.spec.axes[0].car_ppm==original+1.875
    s.save_params3d(); restored=State(str(p));assert restored.calibration3d==s.calibration3d
    assert restored.spec.axes[0].car_ppm==original+1.875
    s.calibration3d=calibration.normalize(dict(decisions={'f1':'dismissed'}));s.save_params3d()
    assert State(str(p)).calibration3d['decisions']['f1']=='dismissed'


@pytest.mark.parametrize('nus',[False,True])
def test_offsets_reach_cube_and_ucsf_without_changing_samples(tmp_path,nus):
    rng=np.random.default_rng(9);pts=[(0,0),(1,1),(2,2)] if nus else None
    rows=rng.normal(size=(12 if nus else 192,128))+1j*rng.normal(size=(12 if nus else 192,128))
    p=tmp_path/'exp';write_exp(p,rows,(4,5),pts)
    params=dict(sol=dict(on=False),f3=dict(ext=None),f2=dict(rev=False))
    def run(params):
        if nus:return process_nus_3d(str(p),params,workers=1,ist=dict(itr=3))
        return process_3d(read_bruker_3d(str(p)),params,workers=1)
    a=run(params);b=run(dict(params,calibration=dict(f1=1.875,f2=-0.25,f3=0.1)))
    np.testing.assert_array_equal(a.data,b.data)
    np.testing.assert_allclose([y.hi_ppm-x.hi_ppm for x,y in zip(a.axes,b.axes)],[1.875,-0.25,0.1])
    fn=tmp_path/'out.ucsf';write_ucsf(str(fn),b,order=[0,1,2]);c=read_ucsf(str(fn))
    np.testing.assert_allclose([x.hi_ppm for x in c.axes],[x.hi_ppm for x in b.axes],atol=2e-5)


def test_nonfinite_offsets_rejected():
    with pytest.raises(ValueError):calibration.normalize(dict(offsets={'f1':float('nan')}))
