import jax
import numpy as np
import pytest
from jaxpm.painting import cic_read

from flbench.nbody import lattice_read_kernel, lattice_shift_kernel, rfftk

jax.config.update('jax_enable_x64', True)
MESH = (16, 16, 16)


def nyquist_planes(shape):
    kvec = rfftk(shape)
    return np.broadcast_to(sum(np.isclose(np.abs(k), np.pi) for k in kvec) > 0, (*shape[:2], shape[2] // 2 + 1))


@pytest.fixture(scope='module')
def band_limited():
    """Random real field with its Nyquist planes zeroed, and its rfft."""
    field_k = np.fft.rfftn(np.random.default_rng(0).standard_normal(MESH))
    field_k[nyquist_planes(MESH)] = 0
    return np.fft.irfftn(field_k, s=MESH), field_k


def fourier_series_at(field, offset):
    """Exact Fourier series of a band-limited field on the nodes, evaluated at nodes + offset (cells), by direct sums."""
    n = field.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(n)
    phase = np.exp(1j * np.outer(k, np.arange(n) + offset)) / n  # (k, x)
    return np.einsum('abc,ai,bj,cl->ijl', np.fft.fftn(field), phase, phase, phase).real


def centres(shape):
    return np.indices(shape, dtype=float).reshape(3, -1).T + 0.5


def test_cic_read_at_centres_is_read_kernel(band_limited):
    field, field_k = band_limited
    kvec = rfftk(MESH)
    read = np.asarray(cic_read(field, centres(MESH))).reshape(MESH)
    expect = np.fft.irfftn(field_k * lattice_read_kernel(kvec) * lattice_shift_kernel(kvec), s=MESH)
    np.testing.assert_allclose(read, expect, atol=1e-10 * np.abs(field).max())
    filtered = np.fft.irfftn(field_k * lattice_read_kernel(kvec), s=MESH)  # the read is this filtered field at the centres
    np.testing.assert_allclose(read, fourier_series_at(filtered, 0.5), atol=1e-10 * np.abs(field).max())


def test_shift_gives_exact_values_at_centres(band_limited):
    field, field_k = band_limited
    shifted = np.fft.irfftn(field_k * lattice_shift_kernel(rfftk(MESH)), s=MESH)
    np.testing.assert_allclose(shifted, fourier_series_at(field, 0.5), atol=1e-10 * np.abs(field).max())
    np.testing.assert_allclose(fourier_series_at(field, 0.0), field, atol=1e-10 * np.abs(field).max())  # check of the reference


def test_kernels_vanish_on_nyquist_planes():
    kvec, shape = rfftk(MESH), (*MESH[:2], MESH[2] // 2 + 1)
    read, shift = lattice_read_kernel(kvec), lattice_shift_kernel(kvec)
    assert read.shape == shift.shape == shape
    nyq = nyquist_planes(MESH)
    assert np.all(read[nyq] == 0) and np.all(shift[nyq] == 0)
    assert np.all(read[~nyq] > 0) and np.allclose(np.abs(shift[~nyq]), 1)
