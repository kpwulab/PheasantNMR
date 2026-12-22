"""NUS quadrature conversion must match uniform Bruker 3D conversion."""
import numpy as np
import pytest

from pheasant_nmr.nus import read_sparse_cube, read_nus, process_nus_3d
from pheasant_nmr.threed import read_bruker_3d


def write_exp(path, rows, modes, points=None, grid=(6, 8)):
    path.mkdir()
    g2, g3 = grid
    for filename, nuc, td, mode, sw, sf, carrier, grid_td in (
        ('acqus', '1H', 256, 0, 8000, 800, 4.7, 0),
        ('acqu2s', '15N', 2*g2 if points is None else 4*len(points), modes[0], 2000, 80, 116, 2*g2),
        ('acqu3s', '1H', 2*g3 if points is None else 1, modes[1], 6000, 800, 3.5, 2*g3),
    ):
        text = (f'##$TD= {td}\n##$FnMODE= {mode}\n##$SW_h= {sw}\n'
                f'##$SFO1= {sf}\n##$O1= {carrier*sf}\n##$NUC1= <{nuc}>\n'
                f'##$NusTD= {grid_td}\n')
        if filename == 'acqus':
            text += '##$DTYPA= 2\n##$BYTORDA= 0\n##$GRPDLY= 0\n'
        (path/filename).write_text(text)
    raw = np.empty((len(rows), 256), dtype='<f8')
    raw[:, 0::2], raw[:, 1::2] = rows.real, rows.imag
    raw.tofile(path/'ser')
    if points is not None:
        (path/'nuslist').write_text(''.join(f'{a} {b}\n' for a, b in points))


@pytest.mark.parametrize('modes', [(4, 4), (4, 5), (5, 4), (5, 5), (6, 4), (6, 5)])
def test_sparse_samples_match_uniform_quadrature(tmp_path, modes):
    rng = np.random.default_rng(21)
    raw = rng.normal(size=(16, 12, 128)) + 1j*rng.normal(size=(16, 12, 128))
    # Nonsequential points test TPPI parity by grid coordinate, not row order.
    points = [(5, 7), (0, 0), (2, 3), (1, 6), (4, 2)]
    sampled = np.concatenate([raw[2*b:2*b+2, 2*a:2*a+2].reshape(4, 128) for a,b in points])
    write_exp(tmp_path/'uniform', raw.reshape(-1, 128), modes)
    write_exp(tmp_path/'nus', sampled, modes, points)
    full = read_bruker_3d(str(tmp_path/'uniform')).data
    sparse = read_sparse_cube(str(tmp_path/'nus')).data
    expected = np.zeros_like(full)
    for a,b in points:
        expected[b,:,a] = full[b,:,a]
    np.testing.assert_allclose(sparse, expected, rtol=0, atol=0)


def test_echo_antiecho_reconstruction_matches_equivalent_states(tmp_path):
    rng = np.random.default_rng(29)
    points = [(a,b) for b in range(8) for a in range(6) if (a+b)%3 != 0]
    components = rng.normal(size=(len(points), 2, 2, 128)) + 1j*rng.normal(size=(len(points), 2, 2, 128))
    ea = np.empty_like(components)
    # Independently encode the same cos/sin signals as echo/antiecho pairs.
    ea[:,:,0] = (components[:,:,0] - 1j*components[:,:,1])/2
    ea[:,:,1] = (components[:,:,0] + 1j*components[:,:,1])/2
    for i, (_,b) in enumerate(points):
        components[i] *= (-1)**b
        ea[i] *= (-1)**b
    write_exp(tmp_path/'states', components.reshape(-1,128), (4,5), points)
    write_exp(tmp_path/'ea', ea.reshape(-1,128), (6,5), points)
    from pheasant_nmr.phaser import State
    state = State(str(tmp_path/'ea'))
    assert state.is3d and state._is_nus()
    state.set_plane('f1f3')
    assert state.plane == 'f1f3'
    params = dict(sol=dict(on=False), f3=dict(ext=None), f2=dict(rev=False))
    opts = dict(params=params, workers=1, ist=dict(itr=30, gamma=0.9))
    a = process_nus_3d(str(tmp_path/'states'), **opts)
    b = process_nus_3d(str(tmp_path/'ea'), **opts)
    assert np.isfinite(b.data).all()
    np.testing.assert_allclose(b.data, a.data, rtol=2e-5, atol=2e-5)


def test_outer_echo_antiecho_remains_unsupported(tmp_path):
    write_exp(tmp_path/'unsupported', np.zeros((4,128), complex), (5,6), [(0,0)])
    with pytest.raises(NotImplementedError, match='acqu2s'):
        read_nus(str(tmp_path/'unsupported'))
