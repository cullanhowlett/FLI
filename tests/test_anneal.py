import jax
import numpy as np
import pytest
from jax import random as jr
from jax import tree

from flbench.anneal import anneal_init
from flbench.model import FieldLevelModel, default_config

COND = {'Omega_m': 0.3111, 'sigma8': 0.8102, 'b1': 1.0, 'b2': 0.0, 'bs2': 0.0, 'bn2': 0.0}  # fiducial values


@pytest.fixture
def x64():
    enabled = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    yield
    jax.config.update('jax_enable_x64', enabled)


def build(mesh, box=None):
    """1LPT model with default a=0.5, n=1e-3, RSD and 10 Mpc/h cells, and a self-specified dataset (seed 0)."""
    box = tuple(10.0 * m for m in mesh) if box is None else box
    model = FieldLevelModel(**default_config | {'mesh_shape': mesh, 'box_shape': box, 'lpt_order': 1})
    return model, model.predict(0, samples=COND, hide_base=False, hide_det=False, hide_samp=False, frombase=True)


def kaiser_draws(model, obs, n_chains=2):
    draws = jax.vmap(lambda key: model.kaiser_post(key, obs - 1))(jr.split(jr.key(1), n_chains))
    return {'init_mesh_': draws['init_mesh_']}


def direct_chi2(model, data, x):
    """chi^2 per cell from a plain forward prediction."""
    mesh = model.predict(0, samples=model.reparam(COND, inv=True) | x, hide_det=False)['gxy_mesh']
    return float(np.sum((np.asarray(data['obs'], float) - np.asarray(mesh, float)) ** 2) * model.gxy_count / mesh.size)


def test_smoothed_logpdf_exact_at_zero_radius(x64):
    model, _ = build(3 * (16,))
    draw = model.predict(0, hide_base=True, hide_det=True, hide_samp=False)
    assert draw['init_mesh_'].dtype == 'float64'
    np.testing.assert_allclose(model.smoothed_logpdf(draw, 0.0)[0], model.logpdf(draw), rtol=1e-10)


def test_smoothed_logpdf_chi2_at_truth(x64):
    model, data = build(3 * (16,))
    model.condition({'obs': data['obs']})
    chi2 = model.smoothed_logpdf({k: v for k, v in data.items() if k.endswith('_')}, 20.0)[1]  # exact at any radius
    res = np.asarray(data['obs'] - data['gxy_mesh'])
    np.testing.assert_allclose(chi2, np.sum(res**2) * model.gxy_count / res.size, rtol=1e-10)
    assert abs(chi2 - 1) <= 3 * (2 / res.size) ** 0.5


def test_smoothed_logpdf_smoothing(x64):
    mesh, box, r = (12, 16, 20), (120.0, 200.0, 180.0), 15.0
    model, data = build(mesh, box)
    res = np.asarray(data['obs'] - data['gxy_mesh'])
    kvec = np.meshgrid(*[2 * np.pi * np.fft.fftfreq(m, b / m) for m, b in zip(mesh, box)], indexing='ij')
    power = np.abs(np.fft.fftn(res)) ** 2 / res.size  # sums to sum(res^2)
    removed = np.sum(power * (1 - np.exp(-(r**2) * sum(k**2 for k in kvec))))
    draw = {k: v for k, v in data.items() if k.endswith('_') or k == 'obs'}
    diff = model.smoothed_logpdf(draw, r)[0] - model.logpdf(draw)
    np.testing.assert_allclose(diff, model.gxy_count / 2 * removed, rtol=1e-8)


def test_anneal_stops_at_noise_level():
    model, data = build(3 * (32,))
    out, hist = anneal_init(model, data['obs'], COND, kaiser_draws(model, data['obs']), return_hist=True)
    for i, chi2 in enumerate(hist):
        stop = np.argmax(chi2 <= 1)
        assert 0 < stop < len(chi2) - 1  # the stop triggered, not the step budget
        assert (chi2[:stop] > 1).all() and (chi2[stop:] == chi2[stop]).all()
        assert 0.99 <= chi2[stop] <= 1
        x = {k: v[i] for k, v in out.items()}
        np.testing.assert_allclose(direct_chi2(model, data, x), chi2[stop], rtol=1e-4)  # returned position is the one tested


class LinearModel:
    """Stand-in for which the gradient is 1 and the reported chi^2 is the smoothing radius."""

    cell_shape, model = np.array([10.0, 12.0, 15.0]), None

    def reset(self):
        pass

    def condition(self, data, frombase):
        pass

    def smoothed_logpdf(self, x, r):
        return x['a'].sum(), r


def test_anneal_schedule():
    init = {'a': np.zeros((2, 3), 'float32')}
    out, hist = anneal_init(LinearModel(), None, {}, init, n_anneal=3, n_ramp=4, n_final=2, chi2_stop=-1.0, return_hist=True)
    radii = np.array([8.0, 3.2**0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0]) * 10  # in cells of the finest axis
    np.testing.assert_allclose(hist, [radii, radii], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out['a'], 7 * 0.05 + 2 * 0.005, rtol=1e-5)  # Adam moves by the step size for a constant gradient


def test_anneal_full_budget(capsys):
    model, data = build(3 * (16,))
    init = kaiser_draws(model, data['obs'])
    out, hist = anneal_init(model, data['obs'], COND, init, n_anneal=8, n_ramp=4, n_final=4, chi2_stop=0.0, return_hist=True)
    assert hist.shape == (2, 16)
    assert (np.diff(hist) != 0).all()  # still moving at every step
    assert capsys.readouterr().out.count('NOT stopped after 16 steps') == 2
    assert not np.allclose(out['init_mesh_'], init['init_mesh_'])


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_anneal_preserves_structure_and_model(x64, dtype):
    model, data = build(3 * (16,))
    init = tree.map(lambda x: x.astype(dtype), kaiser_draws(model, data['obs']))
    model.condition({'obs': data['obs']} | COND, frombase=True)
    model.block()
    model_fn = model.model
    out = anneal_init(model, data['obs'], COND, init, n_anneal=2, n_ramp=1, n_final=1)
    assert tree.structure(out) == tree.structure(init)
    assert tree.map(lambda v: (v.shape, v.dtype), out) == tree.map(lambda v: (v.shape, v.dtype), init)
    assert model.model is model_fn  # caller's conditioning and blocking are restored
