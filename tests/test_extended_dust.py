import jax
import numpy as np

from jaxsedfit.config import GalaxyConfig
from jaxsedfit.model.dustlaw import ExtendedLogEBV


def test_extended_dust():
    assert GalaxyConfig().extended_dust_max == 1.0
    prior = ExtendedLogEBV()
    x = np.linspace(-40, np.log(10), 100001)
    mass = np.exp(prior.log_prob((x[:-1] + x[1:]) / 2)).sum() * np.diff(x)[0]
    np.testing.assert_allclose(mass, 1, atol=1e-5)
    assert np.isneginf(prior.log_prob(3.0))
    draws = np.asarray(prior.sample(jax.random.PRNGKey(42), (50000,)))
    assert np.isfinite(draws).all() and draws.max() < np.log(10)
    assert abs((draws < np.log(.01)).mean() - 1 / (1 + np.log(1000))) < .008


def test_host_upper_limit_is_normalized():
    x = np.linspace(-40.0, 0.0, 120001)
    prior = ExtendedLogEBV(1.0)
    mass = np.exp(prior.log_prob((x[:-1] + x[1:]) / 2)).sum() * (x[1] - x[0])
    np.testing.assert_allclose(mass, 1, atol=1e-6)
    assert np.isneginf(prior.log_prob(0.01))
    assert prior.sample(jax.random.PRNGKey(8), (5000,)).max() < 0


def test_half_t_log_ebv_matches_independent_density_and_cdf():
    import jax.numpy as jnp
    from scipy.stats import t
    from jaxsedfit.model.dustlaw import LogHalfStudentT4

    scale = 0.03
    prior = LogHalfStudentT4(scale)
    x = np.log(np.geomspace(1e-12, 2.999, 257))
    mass = t.cdf(3 / scale, 4) - 0.5
    target = t.logpdf(np.exp(x), 4, scale=scale) - np.log(mass) + x
    np.testing.assert_allclose(jax.jit(prior.log_prob)(x), target, atol=2e-6, rtol=1e-6)
    assert np.isneginf(prior.log_prob(np.log(3.1)))
    grad = jax.vmap(jax.grad(prior.log_prob))(jnp.asarray(x))
    np.testing.assert_allclose(grad, 1 - 5 / (1 + 4 * scale**2 * np.exp(-2*x)), atol=2e-6)
    draws = np.exp(prior.sample(jax.random.PRNGKey(3), (100000,)))
    assert np.all((draws > 0) & (draws < 3))
    for e in (0.01, 0.03, 0.1, 0.2):
        p = (t.cdf(e / scale, 4) - 0.5) / mass
        assert abs(np.mean(draws < e) - p) < 5 * np.sqrt(p * (1 - p) / len(draws))


def test_quantile_cancels_prior_cusp_and_preserves_density():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxsedfit.model.dustlaw import ExtendedLogEBV
    prior = ExtendedLogEBV()
    tr = prior.laplace_transform()

    def density(x):
        y = tr(x)
        return prior.log_prob(y) + tr.log_abs_det_jacobian(x, y)

    for x in jnp.linspace(-4., 3., 15):
        np.testing.assert_allclose(tr.inv(tr(x)), x, atol=3e-5)
        np.testing.assert_allclose(density(x), -.5*(x*x+np.log(2*np.pi)), atol=1e-5)
        np.testing.assert_allclose(jax.grad(density)(x), -x, atol=1e-5)
        np.testing.assert_allclose(jax.hessian(density)(x), -1., atol=1e-5)


def test_laplace_refinement_reaches_dust_prior_mode_from_both_sides():
    import numpyro
    import numpy as np
    from jaxsedfit.fitting.refinement import LaplaceRefiner
    from jaxsedfit.model.dustlaw import ExtendedLogEBV

    prior = ExtendedLogEBV(max_ebv=1.)
    def model():
        numpyro.sample("log_ebv_gal", prior)

    refiner = LaplaceRefiner(model)
    for seed in (.001, .005, .03, .2):
        point, _, report, (_, h) = refiner.refine({"log_ebv_gal": np.log(seed)})
        assert report["certified"]
        np.testing.assert_allclose(point["log_ebv_gal"], prior.laplace_transform()(0.), atol=1e-5)
        np.testing.assert_allclose(h, [[1.]], atol=1e-5)
