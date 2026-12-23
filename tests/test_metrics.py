import numpy as np
import pytest

from flbench.metrics import coherence, powtranscoh, spectrum

BOX = 3 * (160.0,)


@pytest.fixture(scope='module')
def field():
    return np.random.default_rng(0).standard_normal((16,) * 3)


def test_cross_spectrum_of_field_with_itself_is_auto(field):
    _, auto = spectrum(field, box_shape=BOX)
    _, cross = spectrum(field, field, box_shape=BOX)
    np.testing.assert_allclose(cross, auto, rtol=1e-10)


def test_coherence_keeps_sign(field):
    np.testing.assert_allclose(coherence(field, field, BOX)[1], 1, rtol=1e-10)
    np.testing.assert_allclose(coherence(field, -field, BOX)[1], -1, rtol=1e-10)


def test_powtranscoh_of_negated_field(field):
    _, pow1, trans, coh = powtranscoh(field, -field, BOX)
    np.testing.assert_allclose(pow1, spectrum(field, box_shape=BOX)[1], rtol=1e-10)
    np.testing.assert_allclose(trans, 1, rtol=1e-10)
    np.testing.assert_allclose(coh, -1, rtol=1e-10)


def test_independent_fields_have_small_coherence_of_both_signs():
    rng = np.random.default_rng(1)
    _, coh = coherence(*rng.standard_normal((2, 32, 32, 32)), BOX, kedges=8)
    assert np.all(np.abs(coh) < 0.2) and coh.min() < 0 < coh.max()
