import jax.numpy as jnp

from flbench.model import FieldLevelModel, default_config


def test_logpdf_finite_at_prior_draw():
    model = FieldLevelModel(**default_config | {'mesh_shape': 3 * (16,), 'evolution': 'lpt', 'lpt_order': 1})
    draw = model.predict(0, hide_base=True, hide_det=True, hide_samp=False)  # sample sites (latents + obs), seed 0
    assert jnp.isfinite(model.logpdf(draw))
