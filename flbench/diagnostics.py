"""
Validation diagnostics of posterior field samples (NumPy only). Criteria and default thresholds: docs/plans/roadmap.md.
Samples are real fields of shape (chains, samples, *mesh), in a periodic box of shape box_shape.
"""

import numpy as np


def _kmesh(mesh_shape, box_shape):
    """Wavenumber and Hermitian weight (number of full-FFT modes represented) of each rfftn mode."""
    freqs = 2 * [np.fft.fftfreq] + [np.fft.rfftfreq]
    kvec = [2 * np.pi * f(m, b / m) for f, m, b in zip(freqs, mesh_shape, box_shape)]
    k = sum(ki**2 for ki in np.meshgrid(*kvec, indexing='ij')) ** 0.5
    wts = np.full(k.shape, 2.0)
    wts[..., 0] = 1
    if mesh_shape[-1] % 2 == 0:
        wts[..., -1] = 1
    return k, wts


def _knyq(mesh_shape, box_shape):
    return np.pi * np.min(np.divide(mesh_shape, box_shape))


def kbins(mesh_shape, box_shape):
    """
    Edges (i + 1/2) k_f of the k_f-wide bins up to k_Nyq, and bin index of each rfftn mode (-1 outside the bins).
    """
    kf = 2 * np.pi / np.min(box_shape)
    kedges = np.arange(0.5, _knyq(mesh_shape, box_shape) / kf * (1 + 1e-9)) * kf
    ibin = np.digitize(_kmesh(mesh_shape, box_shape)[0], kedges) - 1
    return kedges, np.where(ibin < len(kedges) - 1, ibin, -1)


def bin_stats(samples, truth, box_shape):
    """
    Per-bin transfer T = (P_s / P_t)^.5 and correlation r = P_st / (P_s P_t)^.5 with the truth, as a dict:
    T, r of each field, shape (*batch, bins), T_mean, r_mean of the field averaged over the batch axes;
    k, n_modes are the bin centers and mode counts.
    """
    truth = np.asarray(truth, dtype=float)
    mesh_shape = truth.shape
    kedges, ibin = kbins(mesh_shape, box_shape)
    use, n_bins = ibin >= 0, len(kedges) - 1
    ibin, wts = ibin[use], _kmesh(mesh_shape, box_shape)[1][use]

    def binsum(x):
        return np.bincount(ibin, wts * x, n_bins)

    def stats(delta):
        pow, cross = binsum(np.abs(delta) ** 2), binsum((delta * delta_t.conj()).real)
        with np.errstate(divide='ignore', invalid='ignore'):
            return (pow / pow_t) ** 0.5, cross / (pow * pow_t) ** 0.5

    delta_t = np.fft.rfftn(truth)[use]
    pow_t = binsum(np.abs(delta_t) ** 2)
    batch, samples = np.shape(samples)[:-3], np.reshape(samples, (-1, *mesh_shape))
    trans, coh, mean = [], [], 0.0
    for field in samples:  # one at a time, to limit memory
        delta = np.fft.rfftn(np.asarray(field, dtype=float))[use]
        mean = mean + delta / len(samples)
        for out, x in zip((trans, coh), stats(delta)):
            out.append(x)
    trans_mean, coh_mean = stats(mean)
    return {
        'k': (kedges[1:] + kedges[:-1]) / 2,
        'n_modes': binsum(1.0),
        'T': np.reshape(trans, (*batch, n_bins)),
        'r': np.reshape(coh, (*batch, n_bins)),
        'T_mean': trans_mean,
        'r_mean': coh_mean,
    }


def residual_power(obs, preds, noise_var, box_shape, radii=(10.0, 15.0, 20.0, 30.0, 40.0)):
    """
    Power of obs - preds over the power of the white noise in obs (variance noise_var per cell), as a dict: q of each
    prediction, (*batch, bins); q_smooth, (*batch, radii), the mean of q over the modes with k < k_max = k_Nyq / 2 weighted
    by exp(-k^2 R^2), i.e. q after Gaussian smoothing, for R = 1 / k_max and the radii above it; n_eff, the effective number
    of modes (sum w)^2 / sum w^2 of these averages; k, n_modes as in bin_stats.
    Averaged over exact posterior samples, all expected values are 1.
    """
    obs = np.asarray(obs, dtype=float)
    (kedges, ibin), (k, wts) = kbins(obs.shape, box_shape), _kmesh(obs.shape, box_shape)
    k_max, n_bins = _knyq(obs.shape, box_shape) / 2, len(kedges) - 1
    radii = np.array([1 / k_max] + [r for r in radii if r > 1 / k_max * (1 + 1e-9)])
    use, low = ibin >= 0, (k > 0) & (k < k_max * (1 - 1e-9))
    kernels = wts[low] * np.exp(-((radii[:, None] * k[low]) ** 2))
    n_modes = np.bincount(ibin[use], wts[use], n_bins)
    batch, q, q_smooth = np.shape(preds)[:-3], [], []
    for pred in np.reshape(preds, (-1, *obs.shape)):  # one at a time, to limit memory
        ratio = np.abs(np.fft.rfftn(obs - pred)) ** 2 / obs.size / noise_var
        q.append(np.bincount(ibin[use], (wts * ratio)[use], n_bins) / n_modes)
        q_smooth.append(kernels @ ratio[low] / kernels.sum(1))
    return {
        'k': (kedges[1:] + kedges[:-1]) / 2,
        'n_modes': n_modes,
        'q': np.reshape(q, (*batch, n_bins)),
        'radii': radii,
        'q_smooth': np.reshape(q_smooth, (*batch, len(radii))),
        'n_eff': kernels.sum(1) ** 2 / (kernels**2 / wts[low]).sum(1),
    }


def autocorr_time(x, c=5.0):
    """
    Integrated autocorrelation time, in samples, of x of shape (chains, samples, ...), from the chain-averaged
    autocorrelation with Sokal's window: tau(M) at the smallest M >= c tau(M), or at M = samples / 2 if there is none.
    A series that never moves has infinite tau.
    """
    x = np.asarray(x, dtype=float)
    n, shape = x.shape[1], x.shape[2:]
    x = x.reshape(*x.shape[:2], -1)
    still = (x == x[:, :1]).all((0, 1))
    xk = np.fft.rfft(x - x.mean(1, keepdims=True), n=2 * n, axis=1)
    acf = np.fft.irfft(np.abs(xk) ** 2, n=2 * n, axis=1)[:, :n].mean(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        taus = 1 + 2 * np.cumsum(acf[1:] / acf[0], 0)  # tau(M), M = 1..n-1
    ok = np.arange(1, n)[:, None] >= c * taus
    window = np.where(ok.any(0), ok.argmax(0), n // 2 - 1)
    return np.where(still, np.inf, taus[window, np.arange(x.shape[2])]).reshape(shape)


def mode_ess(samples, box_shape, thinning, n_modes=128, seed=0):
    """
    Per-bin autocorrelation time in sampler steps, and effective sample size over all chains. tau is the median over the
    real and imaginary parts of up to n_modes random modes, each floored at the thinning interval.
    """
    n_chains, n_samples, *mesh_shape = np.shape(samples)
    kedges, ibin = kbins(mesh_shape, box_shape)
    ibin, rng = ibin.ravel(), np.random.default_rng(seed)
    sel = [rng.permutation(np.flatnonzero(ibin == i))[:n_modes] for i in range(len(kedges) - 1)]
    idx = np.concatenate(sel)
    modes = np.array([[np.fft.rfftn(np.asarray(f, dtype=float)).ravel()[idx] for f in chain] for chain in samples])
    # no purely real (self-conjugate) modes here: they all lie at k = 0 or k >= k_Nyq, outside the bins
    taus = np.maximum(autocorr_time(np.stack([modes.real, modes.imag], -1)), 1.0) * thinning
    tau = np.array([np.median(t) for t in np.split(taus, np.cumsum([len(s) for s in sel])[:-1])])
    return tau, n_chains * n_samples * thinning / tau


def split_rhat(x):
    """
    Split-Rhat of x of shape (chains, samples, ...): each chain is halved, so that drifts within a chain count too.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[1] // 2
    x = np.concatenate([x[:, :n], x[:, -n:]])
    within, between = x.var(1, ddof=1).mean(0), x.mean(1).var(0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return ((n - 1) / n + between / within) ** 0.5


def _jsonable(x):
    """Convert arrays to lists and non-finite numbers to None, recursively."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, np.generic)):
        x = x.tolist()
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def check_criteria(
    samples,
    truth,
    box_shape,
    thinning,
    z_max=3.0,
    dr_max=0.015,
    r_min=0.3,
    rhat_max=1.05,
    ess_min=100.0,
    n_modes=128,
    seed=0,
    obs=None,
    preds=None,
    noise_var=None,
    chi_max=1.5,
):
    """
    Evaluate the field criteria C-T, C-r, C-R, C-ESS on post-burn-in samples, in the bins centered at k < k_Nyq / 2.

    Return a JSON-serialisable dict with, per criterion, the value, threshold and pass of each bin (lists over k, None
    where not finite or not tested) and the overall pass. Undefined values and criteria with no tested bin fail.

    C-chi is added when the data obs, the predictions preds of the samples and the noise variance per cell are given. Its
    thresholds are chi_max (2 / n_modes)^.5 per bin and chi_max (2 / n_eff)^.5 per smoothing radius.
    """
    stats = bin_stats(samples, truth, box_shape)
    tau, ess = mode_ess(samples, box_shape, thinning, n_modes=n_modes, seed=seed)
    sel = stats['k'] < _knyq(np.shape(truth), box_shape) / 2 * (1 - 1e-9)
    trans, r_mean, tau, ess = stats['T'][..., sel], stats['r_mean'][sel], tau[sel], ess[sel]

    trans_avg, trans_std = trans.mean((0, 1)), trans.std((0, 1))
    with np.errstate(divide='ignore', invalid='ignore'):
        z = (trans_avg - 1) / trans_std
    z_avg = np.abs(z.mean()) * len(z) ** 0.5  # ~ |N(0, 1)| for an ideal sampler: sensitive to a bias common to all bins
    r_avg = stats['r'][..., sel].mean((0, 1))
    dr, tested = np.abs(r_avg - r_mean**2), ~(r_mean <= r_min)
    rhat = split_rhat(trans)

    def criterion(value, threshold, ok, tested=None, extra_ok=True, **extra):
        tested = np.ones(len(ok), bool) if tested is None else tested
        passed = bool(tested.any() and ok[tested].all() and extra_ok)
        pass_bins = [bool(o) if t else None for o, t in zip(ok, tested)]
        return {'passed': passed, 'value': value, 'threshold': threshold, 'pass_bins': pass_bins, **extra}

    out = {
        'C-T': criterion(
            np.abs(trans_avg - 1),
            z_max * trans_std,
            np.abs(z) <= z_max,
            extra_ok=z_avg <= z_max,
            T=trans_avg,
            sigma_T=trans_std,
            z=z,
            z_avg=z_avg,
            z_avg_threshold=z_max,
        ),
        'C-r': criterion(dr, dr_max, dr <= dr_max, tested, r=r_avg, r_mean=r_mean, r_min=r_min),
        'C-R': criterion(rhat, rhat_max, rhat < rhat_max),
        'C-ESS': criterion(ess, ess_min, ess >= ess_min, tau=tau),
    }
    if preds is not None:
        res = residual_power(obs, preds, noise_var, box_shape)
        q, q_smooth = (res[name].reshape(-1, res[name].shape[-1]).mean(0) for name in ('q', 'q_smooth'))
        threshold, smooth_threshold = (chi_max * (2 / n) ** 0.5 for n in (res['n_modes'][sel], res['n_eff']))
        dq, ok_smooth = np.abs(q[sel] - 1), np.abs(q_smooth - 1) <= smooth_threshold
        out['C-chi'] = criterion(
            dq,
            threshold,
            dq <= threshold,
            extra_ok=ok_smooth.all(),
            q=q[sel],
            radii=res['radii'],
            q_smooth=q_smooth,
            smooth_threshold=smooth_threshold,
            pass_radii=ok_smooth,
        )
    out = {'passed': all(v['passed'] for v in out.values()), 'k': stats['k'][sel], 'n_modes': stats['n_modes'][sel], **out}
    return _jsonable(out)
