"""The water / temperature referencing is part of the 3D processing too (it was ignored there: only the confirmed axis offsets were applied)."""
import numpy as np

from pheasant_nmr import threed
from pheasant_nmr.core import Axis, Spectrum
from pheasant_nmr.reference import apply_ref_dict, new_carriers


def _spec():
    ax = [Axis(label="13C", n=8, td=8, sw_hz=6000.0, obs_mhz=150.9, car_ppm=176.0, domain="time"),
          Axis(label="15N", n=8, td=8, sw_hz=2000.0, obs_mhz=60.8, car_ppm=116.0, domain="time"),
          Axis(label="1H", n=8, td=8, sw_hz=12000.0, obs_mhz=600.1, car_ppm=4.7, domain="time")]
    return Spectrum(np.zeros((8, 8, 8), np.float32), ax, dict(te=300.0))


def test_off_changes_nothing_and_on_moves_every_axis_by_the_iupac_ratios():
    s = _spec()
    assert apply_ref_dict(s, dict(on=False)) is s and apply_ref_dict(s, None) is s
    r = apply_ref_dict(s, dict(on=True))
    new = {l: n for l, _, n in new_carriers(s, dict(on=True))}
    assert [a.car_ppm for a in r.axes] == [new["13C"], new["15N"], new["1H"]]
    assert r.data is s.data and s.axes[2].car_ppm == 4.7                         # the data are shared, the input is not changed
    assert abs(r.axes[2].car_ppm - 4.7) < 0.1 and r.axes[0].car_ppm != 176.0     # 1H moves by hundredths of a ppm, the nominal 13C axis by ppm


def test_the_3d_defaults_carry_the_setting():
    assert threed.merged3d(dict(ref=dict(on=True)))["ref"]["on"] is True and threed.merged3d(None)["ref"]["on"] is False


def test_the_nus_3d_axes_follow_the_referencing_too():
    from pheasant_nmr.core import Spectrum
    ref = apply_ref_dict(Spectrum(None, _spec().axes, dict(te=300.0)), dict(on=True))      # the form used by nus.process_nus_3d: no data
    assert ref.axes[0].car_ppm != 176.0 and ref.data is None


def test_the_page_route_carries_the_setting_to_the_3d_parameters():
    """process3d builds the 3D parameters with params_from_planes (which has no ref) and adds p['ref'] from the plane parameters: the dict that process_3d reads."""
    import inspect
    from pheasant_nmr import phaser
    src = inspect.getsource(phaser.State.process3d)
    assert 'p["ref"]' in src and "merged(self.params)" in src


def test_a_second_1h_axis_moves_like_the_direct_one_even_when_its_carrier_is_elsewhere():
    """HBHA(CO)NH / HCCH: the indirect 1H axis has its carrier at 3.5 ppm and the SFO1 of the direct dimension in its acquisition file: its carrier must move by 0.036 ppm, not jump to the water."""
    ax = [Axis(label="1H", n=8, td=8, sw_hz=4000.0, obs_mhz=850.333995, car_ppm=3.5, domain="time"),
          Axis(label="15N", n=8, td=8, sw_hz=2000.0, obs_mhz=86.173186, car_ppm=116.0, domain="time"),
          Axis(label="1H", n=8, td=8, sw_hz=12000.0, obs_mhz=850.333995, car_ppm=4.698, domain="time")]
    nc = {i: (o, n) for i, (_, o, n) in enumerate(new_carriers(Spectrum(np.zeros((8, 8, 8), np.float32), ax, dict(te=300.0)), dict(on=True)))}
    d1, d3 = nc[0][1] - nc[0][0], nc[2][1] - nc[2][0]
    assert abs(d1 - d3) < 1e-9 and 0.02 < d3 < 0.06 and abs(nc[0][1] - 3.5) < 0.1
