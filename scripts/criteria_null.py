"""Ideal-sampler null distribution of the T1 field criteria (C-T, C-r).

Exact posterior draws of the linear Kaiser model (Gaussian, per-mode Wiener filter as in `kaiser_posterior`) at the T1
configuration, over many truth + noise realizations. Reports per k_f bin (k < k_Nyq/2) the spread of <T> - 1 and
r_sample - r_mean^2, pass rates of candidate thresholds, and the power to detect a uniform bias in T.

Usage: python scripts/criteria_null.py [n_realizations=500] [n_samples=100]  (~0.3 s per realization at 64^3, CPU)
"""
import os
import sys
import time

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np

from flbench.bricks import get_cosmology, kaiser_boost, lin_power_mesh
from flbench.model import default_config

N_MESH, BOX, A_OBS, N_GXY, B_E, LOS = 64, 640., .5, 1e-3, 2., (0., 0., 1.)  # T1: b1 = 1 Lagrangian -> bE = 2
C_T, C_R, BIASES = 3., .015, (.01, .02, .05)


def setup():
    mesh, cosmo = 3 * (N_MESH,), get_cosmology(**{k: default_config['latents'][k]['loc'] for k in ('Omega_m', 'sigma8')})
    pow_ = np.asarray(lin_power_mesh(cosmo, mesh, np.full(3, BOX)))
    boost = np.asarray(kaiser_boost(cosmo, A_OBS, B_E, mesh, LOS))
    gxy = N_GXY * (BOX / N_MESH)**3
    kf = 2 * np.pi / N_MESH
    kvec = np.meshgrid(*2 * [np.fft.fftfreq(N_MESH) * 2 * np.pi], np.fft.rfftfreq(N_MESH) * 2 * np.pi, indexing='ij')
    k = sum(ki**2 for ki in kvec)**.5
    bins = np.digitize(k, np.arange(0, np.pi, kf) + kf / 2) - 1  # as flbench.metrics: bin i = [(i+1/2) kf, (i+3/2) kf)
    use = (bins >= 0) & (k < np.pi / 2)
    plane = np.arange(k.shape[2])
    wts = np.broadcast_to(np.where((plane == 0) | (plane == N_MESH // 2), 1., 2.), k.shape)  # rfft Hermitian weights
    var = pow_[use] / (1 + gxy * boost[use]**2 * pow_[use])
    return dict(use=use, bins=bins[use], wts=wts[use], pow=pow_[use], boost=boost[use], gxy=gxy, var=var,
                gain=var * gxy * boost[use], kc=(np.arange(bins[use].max() + 1) + 1) * kf * N_MESH / BOX)


def realization(s, rng, n_samples):
    nb = len(s['kc'])
    white = lambda n: np.fft.rfftn(rng.standard_normal((n,) + 3 * (N_MESH,)), axes=(1, 2, 3))[:, s['use']] / N_MESH**1.5
    binsum = lambda x: np.stack([np.bincount(s['bins'], s['wts'] * xi, nb) for xi in np.atleast_2d(x)])
    truth = s['pow']**.5 * white(1)[0]
    data = s['boost'] * truth + white(1)[0] / s['gxy']**.5
    samples = s['gain'] * data + s['var']**.5 * white(n_samples)
    tt, ss, st = binsum(abs(truth)**2)[0], binsum(abs(samples)**2), binsum((samples * truth.conj()).real)
    tsamp, mean = (ss / tt)**.5, samples.mean(0)
    r_mean = binsum((mean * truth.conj()).real)[0] / (binsum(abs(mean)**2)[0] * tt)**.5
    return tsamp.mean(0), tsamp.std(0), (st / (ss * tt)**.5).mean(0) - r_mean**2, r_mean


def main(n_real=500, n_samples=100):
    s, rng, t0 = setup(), np.random.default_rng(0), time.time()
    t_mean, t_sd, dr, r_mean = (np.array(x) for x in zip(*(realization(s, rng, n_samples) for _ in range(n_real))))
    dt = t_mean - 1
    z = dt / t_sd
    modes = np.bincount(s['bins'], s['wts'])
    print(f'{n_real} realizations x {n_samples} exact posterior samples ({time.time() - t0:.0f} s)')
    print(f' k[h/Mpc]  modes  sd(<T>-1)  P(|dT|>.02)  P(|dT|>.03)  sd(z)  sd(dr)  P(|dr|>{C_R})')
    for i, kc in enumerate(s['kc']):
        print(f'{kc:8.4f} {modes[i]:6.0f}   {dt[:, i].std():7.4f}     {(abs(dt[:, i]) > .02).mean():5.2f}        '
              f'{(abs(dt[:, i]) > .03).mean():5.2f}     {z[:, i].std():5.2f}  {dr[:, i].std():6.4f}  '
              f'{(abs(dr[:, i]) > C_R).mean():5.3f}')
    nb = len(s['kc'])
    fixed = np.where(np.arange(nb) < 2, .03, .02)
    mean_z = lambda b: ((dt + b) / t_sd).mean(1) * nb**.5  # ~N(0,1) if bins independent
    rules = {'fixed .02/.03': lambda b: (abs(dt + b) <= fixed).all(1),
             f'per-bin |z| <= {C_T:g}': lambda b: (abs((dt + b) / t_sd) <= C_T).all(1),
             f'per-bin + |mean z| sqrt(nb) <= {C_T:g}':
                 lambda b: (abs((dt + b) / t_sd) <= C_T).all(1) & (abs(mean_z(b)) <= C_T)}
    print(f'\nsd of sqrt(nb) * mean z over bins: {mean_z(0).std():.2f} (1 if bins independent)')
    print('rule: P(ideal sampler passes) | P(flagged) for uniform T bias ' + ' '.join(f'{b:.2f}' for b in BIASES))
    for name, ok in rules.items():
        print(f'  {name:34s} {ok(0).mean():.3f} | ' + ' '.join(f'{1 - ok(b).mean():.2f}' for b in BIASES))
    print(f'C-r |dr| <= {C_R} where r_mean > 0.3: P(pass all bins) {((abs(dr) <= C_R) | (r_mean <= .3)).all(1).mean():.3f}')


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:3]))
