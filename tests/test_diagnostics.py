import json

import numpy as np
import pytest

from flbench.diagnostics import autocorr_time, bin_stats, check_criteria, kbins, mode_ess, residual_power, split_rhat

MESH, BOX, THIN = 3 * (32,), 3 * (320.0,), 4
KF = 2 * np.pi / BOX[0]
CRITERIA = ('C-T', 'C-r', 'C-R', 'C-ESS')


def kgrid(mesh=MESH, box=BOX):
    freqs = (np.fft.fftfreq, np.fft.fftfreq, np.fft.rfftfreq)
    return sum(np.meshgrid(*[(2 * np.pi * f(m, b / m)) ** 2 for f, m, b in zip(freqs, mesh, box)], indexing='ij')) ** 0.5


def filt(field, kernel):
    return np.fft.irfftn(np.fft.rfftn(field, axes=(-3, -2, -1)) * kernel, s=MESH, axes=(-3, -2, -1))


def wiener(k):
    return 1 / (1 + (k / (12 * KF)) ** 2)  # 0.99 at k_f, 0.36 at k_Nyq


def posterior(width=1.0):
    """Truth, and exact posterior draws (4 chains x 100) of a Gaussian field observed with unit white noise."""
    rng, w = np.random.default_rng(0), wiener(kgrid())
    pow = np.where(kgrid() > 0, w / np.maximum(1 - w, 1e-12), 0)
    truth = filt(rng.standard_normal(MESH), pow**0.5)
    mean = filt(truth + rng.standard_normal(MESH), w)
    return truth, mean + width * filt(rng.standard_normal((4, 100, *MESH)), w**0.5)


@pytest.fixture(scope='module')
def ideal():
    return posterior()


def rescale_bins(samples, scales):
    """Multiply the modes of bin i by scales[i]."""
    ibin = kbins(MESH, BOX)[1]
    return filt(samples, np.where(ibin >= 0, np.append(scales, 1.0)[ibin], 1.0))


def failed(samples, truth, **kwargs):
    return {name for name in CRITERIA if not check_criteria(samples, truth, BOX, THIN, **kwargs)[name]['passed']}


def ar1(rho, shape, seed=0):
    eps = np.random.default_rng(seed).standard_normal(shape)
    x = eps / (1 - rho**2) ** 0.5
    for i in range(1, shape[1]):
        x[:, i] = rho * x[:, i - 1] + eps[:, i]
    return x


def test_autocorr_time():
    assert abs(autocorr_time(ar1(0.9, (4, 4000))) / 19 - 1) < 0.15
    assert abs(autocorr_time(np.random.default_rng(0).standard_normal((4, 4000))) - 1) < 0.2
    moving = np.random.default_rng(0).standard_normal((2, 50))
    assert np.isinf(autocorr_time(np.stack([np.ones((2, 50)), moving], -1))).tolist() == [True, False]


def test_split_rhat():
    x = np.random.default_rng(0).standard_normal((4, 2000))
    assert split_rhat(x) < 1.01
    shifted = split_rhat(x + np.array([1, 0, 0, 0])[:, None])
    assert abs(shifted - (1 + 1.5 / 7) ** 0.5) < 0.02  # expected 1.102 +- 0.005: 8 half-chains, 2 of them shifted by 1
    assert split_rhat(x + np.linspace(-1, 1, 2000)) > 1.1  # same drift in all chains


def test_kbins():
    kedges, ibin = kbins(MESH, BOX)
    np.testing.assert_allclose(kedges, (np.arange(16) + 0.5) * KF)
    assert ibin[0, 0, 0] == -1 and ibin[1, 0, 0] == 0 and ibin[0, 0, 15] == 14 and ibin[0, 0, 16] == -1


def test_bin_stats_wiener(ideal):
    truth, samples = ideal
    stats, ibin = bin_stats(samples, truth, BOX), kbins(MESH, BOX)[1]
    w, pow = wiener(kgrid()), np.abs(np.fft.rfftn(truth)) ** 2
    w_bin = np.array([np.average(w[ibin == i], weights=pow[ibin == i]) for i in range(len(stats['k']))])
    sel = stats['n_modes'] >= 50
    assert sel.sum() >= 14
    assert np.abs(stats['r_mean'] - w_bin**0.5)[sel].max() < 0.03
    assert np.abs(stats['r'].mean((0, 1)) - w_bin)[sel].max() < 0.03


@pytest.mark.parametrize('mesh, box', [(MESH, BOX), ((16, 24, 32), (160.0, 210.0, 330.0)), ((15, 16, 17), (150.0, 160.0, 170.0))])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_bin_stats_matches_full_fft(mesh, box, dtype):
    x, y = np.random.default_rng(0).standard_normal((2, *mesh)).astype(dtype)
    y = x / 2 - y
    stats, kedges = bin_stats(y, x, box), kbins(mesh, box)[0]
    kvec = [2 * np.pi * np.fft.fftfreq(m, b / m) for m, b in zip(mesh, box)]
    ibin = np.digitize(sum(ki**2 for ki in np.meshgrid(*kvec, indexing='ij')) ** 0.5, kedges) - 1
    xk, yk = np.fft.fftn(x.astype(float)), np.fft.fftn(y.astype(float))
    xx, yy, xy, n = (
        np.array([q[ibin == i].sum() for i in range(len(kedges) - 1)])
        for q in (np.abs(xk) ** 2, np.abs(yk) ** 2, (xk * yk.conj()).real, np.ones(mesh))
    )
    for name, ref in {'T': (yy / xx) ** 0.5, 'r': xy / (xx * yy) ** 0.5, 'n_modes': n}.items():
        np.testing.assert_allclose(stats[name], ref, rtol=1e-10)
    np.testing.assert_allclose(bin_stats(-x, x, box)['r'], -1)


def test_mode_ess():
    samples = ar1(0.9, (4, 1000, 8, 8, 8))
    tau, ess = mode_ess(samples, 3 * (80.0,), thinning=10)
    np.testing.assert_allclose(tau, 190, rtol=0.2)
    np.testing.assert_allclose(ess, 4 * 1000 * 10 / tau)
    tau, ess = mode_ess(np.random.default_rng(0).standard_normal((4, 500, 8, 8, 8)), 3 * (80.0,), thinning=10)
    assert (tau >= 10).all() and (ess <= 2000).all() and (ess > 1500).all()


def test_criteria_ideal(ideal):
    truth, samples = ideal
    out = check_criteria(samples, truth, BOX, THIN)
    assert out['passed'] and all(out[name]['passed'] for name in CRITERIA)
    np.testing.assert_allclose(out['k'], np.arange(1, 8) * KF)  # k_Nyq / 2 = 8 k_f is excluded
    trans = bin_stats(samples, truth, BOX)['T'][..., :7]
    np.testing.assert_allclose(out['C-T']['threshold'], 3 * trans.std((0, 1)))
    np.testing.assert_allclose(out['C-T']['value'], np.abs(trans.mean((0, 1)) - 1))
    assert json.loads(json.dumps(out, allow_nan=False)) == out


def test_criteria_range(ideal):
    truth, samples = ideal
    scales = np.ones(15)
    scales[7:] = 2
    assert failed(rescale_bins(samples, scales), truth) == set()
    scales = np.ones(15)
    scales[6] = 2
    out = check_criteria(rescale_bins(samples, scales), truth, BOX, THIN)
    assert not out['C-T']['passed'] and out['C-T']['pass_bins'] == 6 * [True] + [False]


def test_criteria_common_bias(ideal):
    truth, samples = ideal
    stats = check_criteria(samples, truth, BOX, THIN)['C-T']
    scales = np.ones(15)
    scales[:7] = (1 + 2 * np.array(stats['sigma_T'])) / stats['T']  # every bin 2 sigma high: only the average fails
    out = check_criteria(rescale_bins(samples, scales), truth, BOX, THIN)['C-T']
    assert all(out['pass_bins']) and out['z_avg'] > 3 and not out['passed']


def test_criteria_each_fails(ideal):
    truth, samples = ideal
    for bias in (0.2, 1.8):  # large-scale collapse, overshoot
        out = check_criteria(rescale_bins(samples, np.append(bias, np.ones(14))), truth, BOX, THIN)['C-T']
        assert out['pass_bins'][0] is False and not out['passed']
    assert 'C-r' in failed(posterior(width=0.5)[1], truth)  # overconfident
    shifted = samples.copy()
    shifted[0] = rescale_bins(samples[0], np.full(15, 1.1))
    assert 'C-R' in failed(shifted, truth)
    assert failed(np.repeat(samples[:, :10], 10, 1), truth) >= {'C-ESS'}  # 40 distinct samples
    assert 'C-r' in failed(samples, truth, r_min=1.0)  # no bin tested


def test_criteria_undefined_values_fail(ideal):
    truth, samples = ideal
    for bad in (
        np.broadcast_to(samples[:1, :1], samples.shape),
        np.where(np.arange(100)[:, None, None, None] == 50, np.nan, samples),
    ):
        out = check_criteria(bad, truth, BOX, THIN)
        assert not any(out[name]['passed'] for name in ('C-T', 'C-R', 'C-ESS'))
        assert json.loads(json.dumps(out, allow_nan=False)) == out


@pytest.fixture(scope='module')
def linear_fit():
    """Data, posterior mean and exact posterior samples of a Gaussian field observed with white noise of variance 0.25."""
    rng, w = np.random.default_rng(1), wiener(kgrid())
    pow = np.where(kgrid() > 0, w / np.maximum(1 - w, 1e-12), 0)
    truth = filt(rng.standard_normal(MESH), pow**0.5) / 2
    obs = truth + rng.standard_normal(MESH) / 2
    mean = filt(obs, w)
    return truth, obs, mean, mean + filt(rng.standard_normal((4, 100, *MESH)), w**0.5) / 2


def c_chi(fit, preds):
    truth, obs, _, samples = fit
    return check_criteria(samples, truth, BOX, THIN, obs=obs, preds=preds, noise_var=0.25)


@pytest.mark.parametrize('mesh, box', [(MESH, BOX), ((16, 24, 32), (160.0, 210.0, 330.0)), ((15, 16, 17), (150.0, 160.0, 170.0))])
def test_residual_power_matches_full_fft(mesh, box):
    obs, pred = np.random.default_rng(0).standard_normal((2, *mesh))
    out, kedges = residual_power(obs, pred.astype('float32')[None, None], 0.5, box), kbins(mesh, box)[0]
    kvec = [2 * np.pi * np.fft.fftfreq(m, b / m) for m, b in zip(mesh, box)]
    k = sum(ki**2 for ki in np.meshgrid(*kvec, indexing='ij')) ** 0.5
    power = np.abs(np.fft.fftn(obs - pred.astype('float32'))) ** 2 / obs.size / 0.5
    ibin = np.digitize(k, kedges) - 1
    np.testing.assert_allclose(out['q'][0, 0], [power[ibin == i].mean() for i in range(len(kedges) - 1)], rtol=1e-10)
    k_max = np.pi * min(m / b for m, b in zip(mesh, box)) / 2
    radii = [1 / k_max, 10, 15, 20, 30, 40]
    np.testing.assert_allclose(out['radii'], radii)
    low = (k > 0) & (k < k_max * (1 - 1e-9))
    ref = [np.average(power[low], weights=np.exp(-((k[low] * r) ** 2))) for r in radii]
    np.testing.assert_allclose(out['q_smooth'][0, 0], ref, rtol=1e-10)
    kernels = [np.exp(-((k[low] * r) ** 2)) for r in radii]
    np.testing.assert_allclose(out['n_eff'], [w.sum() ** 2 / (w**2).sum() for w in kernels], rtol=1e-10)


def test_c_chi(linear_fit):
    _, obs, mean, samples = linear_fit
    out = c_chi(linear_fit, samples)
    assert out['passed'] and out['C-chi']['passed'] and all(out['C-chi']['pass_bins'] + out['C-chi']['pass_radii'])
    np.testing.assert_allclose(out['C-chi']['threshold'], 1.5 * (2 / np.array(out['n_modes'])) ** 0.5)
    n_eff = residual_power(obs, samples[:1, :1], 0.25, BOX)['n_eff']
    np.testing.assert_allclose(out['C-chi']['smooth_threshold'], 1.5 * (2 / n_eff) ** 0.5)
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    best_fit = c_chi(linear_fit, np.broadcast_to(mean, samples.shape))
    assert not best_fit['passed'] and not any(best_fit['C-chi']['pass_bins'] + best_fit['C-chi']['pass_radii'])


def test_c_chi_bins_and_smoothing(linear_fit):
    _, obs, _, samples = linear_fit
    ideal = c_chi(linear_fit, samples)['C-chi']
    q, threshold = np.array(ideal['q']), np.array(ideal['threshold'])

    def with_power(q_new):  # rescale the residual so that the bins below k_max have q = q_new
        return c_chi(linear_fit, obs - rescale_bins(obs - samples, np.append((q_new / q) ** 0.5, np.ones(8))))['C-chi']

    out = with_power(np.where(np.arange(7) == 3, 1 + 1.2 * threshold, 1))
    assert not out['passed'] and out['pass_bins'] == 3 * [True] + [False] + 3 * [True]
    out = with_power(1 + 0.9 * threshold)  # every bin within its tolerance: only the smoothed average fails
    assert all(out['pass_bins']) and not all(out['pass_radii']) and not out['passed']


def test_criteria_without_data_unchanged(linear_fit):
    truth, _, _, samples = linear_fit
    out, full = check_criteria(samples, truth, BOX, THIN), c_chi(linear_fit, samples)
    assert 'C-chi' not in out and out == {name: v for name, v in full.items() if name != 'C-chi'}


def test_c_chi_undefined_fails(linear_fit):
    samples = linear_fit[3]
    out = c_chi(linear_fit, np.where(np.arange(100)[:, None, None, None] == 50, np.nan, samples))
    assert not out['C-chi']['passed'] and json.loads(json.dumps(out, allow_nan=False)) == out
