"""Sampler pilot (Dec 2026): Laplace metric and initial draws for NUTS / HMC."""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import HMC, MCMC, NUTS, init_to_value

from jaxsedfit.fitting.core import _callback_potential, _nuts_laplace_metric, _use_callback_gradient

jax.config.update("jax_enable_x64", True)
COV = np.array([[1.0, 0.95], [0.95, 1.0]]) * 0.04


def model():
    x = numpyro.sample("x", dist.MultivariateNormal(jnp.zeros(2), jnp.asarray(COV)))
    numpyro.sample("s", dist.Uniform(0.0, 1.0))
    return x


def test_laplace_metric_matches_gaussian_and_draws_inits():
    init = {"x": np.zeros(2), "s": 0.5}
    out = _nuts_laplace_metric(model, init, seed=1, num_chains=3, draw_inits=True)
    imm = np.asarray(out["inverse_mass_matrix"])
    # flattening order: s (logit coordinate: Hessian 0.5 at the centre, floored to 1), then x
    assert imm.shape == (3, 3)
    np.testing.assert_allclose(imm[1:, 1:], COV, rtol=1e-4)
    np.testing.assert_allclose(imm[0, 0], 1.0, rtol=1e-4)
    assert out["init_params"]["x"].shape == (3, 2)
    assert out["init_params"]["s"].shape == (3,)


def _run(kernel_cls, **kw):
    init = {"x": np.zeros(2), "s": 0.5}
    out = _nuts_laplace_metric(model, init, seed=1, num_chains=2, draw_inits=True)
    kernel = kernel_cls(model, init_strategy=init_to_value(values=init), dense_mass=True,
                        inverse_mass_matrix=out["inverse_mass_matrix"], adapt_mass_matrix=False, **kw)
    _use_callback_gradient(kernel, jax.random.PRNGKey(0), init_to_value(values=init))
    mcmc = MCMC(kernel, num_warmup=200, num_samples=400, num_chains=2, chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(2), init_params=out["init_params"])
    x = np.asarray(mcmc.get_samples()["x"])
    np.testing.assert_allclose(np.cov(x.T), COV, rtol=0.35, atol=0.01)
    # the fixed metric is kept
    imm = mcmc.last_state.adapt_state.inverse_mass_matrix
    final = np.asarray(list(imm.values())[0] if isinstance(imm, dict) else imm)
    np.testing.assert_allclose(final.reshape((-1, 3, 3))[-1], np.asarray(out["inverse_mass_matrix"]), rtol=1e-12)


def test_nuts_with_laplace_metric_samples_target():
    _run(NUTS)


def test_hmc_with_laplace_metric_samples_target():
    _run(HMC, trajectory_length=1.5)
