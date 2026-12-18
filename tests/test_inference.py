import jax
import numpy as np
import pytest
from jax import random as jr

from flbench.inference import load_samples, sample_field
from flbench.model import FieldLevelModel, default_config
from flbench.utils import pload

COND = {'Omega_m': 0.3111, 'sigma8': 0.8102, 'b1': 1.0, 'b2': 0.0, 'bs2': 0.0, 'bn2': 0.0}  # fiducial values
MESH = 3 * (16,)
KWARGS = {'n_warmup': 16, 'n_samples': 32, 'thinning': 2, 'chunk': 16}
# XLA passes that take minutes on the nested MCLMC loops (docs/KNOWLEDGE.md); results do not depend on them
FAST_COMPILE = {'xla_disable_hlo_passes': 'constant_folding,simplify-while-loops'}


def files(path):
    return {p.name: p.read_bytes() for p in path.iterdir()}


@pytest.fixture(scope='module')
def setup():
    box = tuple(10.0 * m for m in MESH)
    model = FieldLevelModel(**default_config | {'mesh_shape': MESH, 'box_shape': box, 'lpt_order': 1})
    data = model.predict(0, samples=COND, hide_base=False, hide_det=False, hide_samp=False, frombase=True)
    draws = jax.vmap(lambda key: model.kaiser_post(key, data['obs'] - 1))(jr.split(jr.key(1), 2))
    return model, data['obs'], {'init_mesh_': draws['init_mesh_']}


@pytest.fixture(scope='module')
def runs(setup, tmp_path_factory):
    """A first call and a resumed one, with the files after each."""
    (model, obs, init), out = setup, tmp_path_factory.mktemp('runs')
    compile_, model_fn = jax.stages.Lowered.compile, model.model
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(jax.stages.Lowered, 'compile', lambda self: compile_(self, FAST_COMPILE))
        n_first = sample_field(model, obs, COND, init, out, **KWARGS)
        first = files(out)
        state_first = pload(out / 'last_state.p')
        mp.setattr('flbench.inference.get_mclmc_warmup', None)  # a warmup would fail
        n_second = sample_field(model, obs, COND, init, out, resume=True, n_runs=1, **KWARGS)
    assert model.model == model_fn  # caller's conditioning and blocking are restored
    return out, (n_first, n_second), first, state_first


def test_first_run(runs):
    out, (n_first, _), first, _ = runs
    assert n_first == 1 and set(first) == {'warmup.npz', 'run_1.npz', 'last_state.p'}
    run, warmup = np.load(out / 'run_1.npz'), np.load(out / 'warmup.npz')
    assert run['init_field'].shape == (2, 32, *MESH) and run['init_field'].dtype == 'float32'
    assert run['logdensity'].shape == run['mse_per_dim'].shape == (2, 32)
    assert all(np.isfinite(run[k]).all() for k in run.files) and all(np.isfinite(warmup[k]).all() for k in warmup.files)
    assert warmup['init_field'].shape == (2, *MESH)
    np.testing.assert_allclose(warmup['L'], 0.4 * 1e3 / 2 * np.median(warmup['step_size']), rtol=1e-5)
    steps = np.concatenate([warmup['init_field'][:, None], run['init_field']], 1)
    assert (np.abs(np.diff(steps, axis=1)).max((2, 3, 4)) > 0).all()  # every sample moved
    assert np.abs(run['init_field'][0] - run['init_field'][1]).max() > 0  # chains differ


def test_resume_appends(runs):
    out, (_, n_second), first, state_first = runs
    assert n_second == 2
    after = files(out)
    assert set(after) == set(first) | {'run_2.npz'}
    assert all(after[k] == first[k] for k in ('warmup.npz', 'run_1.npz'))  # untouched
    assert state_first[2] == 1 and pload(out / 'last_state.p')[2] == 2
    f1, f2 = (np.load(out / f'run_{i}.npz')['init_field'] for i in (1, 2))
    within, across = np.diff(f1, axis=1).std((1, 2, 3, 4)), (f2[:, 0] - f1[:, -1]).std((1, 2, 3))
    np.testing.assert_allclose(across, within, rtol=0.2)  # continues from the last sample, as an ordinary step
    assert not np.allclose(f1, f2)


def test_load_samples(runs):
    samples = load_samples(runs[0], n_burn=8)
    assert samples.shape == (2, 56, *MESH)
    f1, f2 = (np.load(runs[0] / f'run_{i}.npz')['init_field'] for i in (1, 2))
    np.testing.assert_array_equal(samples, np.concatenate([f1[:, 8:], f2], 1))


def test_load_samples_run_order(tmp_path):
    for i in (1, 2, 10):
        np.savez(tmp_path / f'run_{i}.npz', init_field=np.full((1, 2, 1, 1, 1), i))
    assert load_samples(tmp_path).ravel().tolist() == [1, 1, 2, 2, 10, 10]


def test_last_sample_is_last_state(runs, setup):
    model = setup[0]
    for i, state in ((1, runs[3][0]), (2, pload(runs[0] / 'last_state.p')[0])):
        mesh = model.reparam(model.reparam(COND, inv=True) | {'init_mesh_': state.position['init_mesh_'][0]})['init_mesh']
        field, saved = np.fft.irfftn(np.asarray(mesh), s=MESH, axes=(0, 1, 2)), np.load(runs[0] / f'run_{i}.npz')['init_field']
        assert np.abs(saved[0, -1] - field).max() <= 1e-6 * np.abs(field).max()


def test_refuses_bad_calls(runs, setup, tmp_path):
    before = files(runs[0])
    with pytest.raises(FileExistsError):
        sample_field(*setup[:2], COND, setup[2], runs[0], **KWARGS)
    assert files(runs[0]) == before
    with pytest.raises(ValueError):
        sample_field(*setup[:2], COND, setup[2], tmp_path, **KWARGS | {'n_samples': 24})
    with pytest.raises(FileNotFoundError):
        sample_field(*setup[:2], COND, setup[2], tmp_path / 'none', resume=True, **KWARGS)
    with pytest.raises(FileNotFoundError):
        load_samples(tmp_path)


def test_divergence_keeps_last_completed_run(runs, setup, monkeypatch):
    def diverging(logdf, n_samples, **kwargs):
        def run(key, state, conf):
            nan = jax.numpy.full(n_samples, jax.numpy.nan)
            pos = jax.numpy.stack(n_samples * [state.position['init_mesh_']])
            return state, {'init_mesh_': pos, 'logdensity': nan, 'mse_per_dim': nan}

        return run

    before, (model, obs, init) = files(runs[0]), setup
    monkeypatch.setattr('flbench.inference.get_mclmc_run', diverging)
    model_fn = model.model
    with pytest.raises(FloatingPointError):
        sample_field(model, obs, COND, init, runs[0], resume=True, **KWARGS)
    assert files(runs[0]) == before
    assert model.model == model_fn  # restored after an error too
