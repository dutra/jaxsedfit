import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from jaxsedfit.fitting.refinement import LaplaceRefiner, _scaled_gradient


def test_scaled_gradient_is_offset_in_posterior_widths():
    # A gradient of 3 is 3e-5 widths for curvature 1e10, but 1.5 widths for curvature 4.
    scaled = _scaled_gradient(np.array([3., 3.]), np.array([4., 1e10]), np.eye(2))
    np.testing.assert_allclose(scaled, [1.5, 3e-5])


def _stiff(curvature=1e12):
    x = numpyro.sample("x", dist.Normal(0., 1.))
    y = numpyro.sample("y", dist.Normal(0., 1.))
    numpyro.factor("stiff", -.5 * curvature * (y - jnp.sin(x) - .3) ** 2)


def test_stiff_curved_valley_is_certified():
    point, value, report, (_, h) = LaplaceRefiner(_stiff).refine({"x": 1.5, "y": -1.})
    assert report["certified"], report
    x = float(point["x"])
    assert float(point["y"]) == pytest.approx(np.sin(x) + .3, abs=1e-5)
    # The mode solves x + (sin x + .3) cos x = 0.
    assert x == pytest.approx(-.149436, abs=1e-5)
    assert np.linalg.eigvalsh(h)[-1] > 1e11


def _double_well():
    x = numpyro.sample("x", dist.Normal(0., 10.))
    numpyro.sample("y", dist.Normal(0., 1.))
    numpyro.factor("wells", -(x**2 - 4.) ** 2)


def _evaluators(refiner):
    vg, hess = refiner.vg, refiner.hessian
    return (lambda x: (float(vg(jnp.asarray(x))[0]), np.asarray(vg(jnp.asarray(x))[1], dtype=float)),
            lambda x: np.asarray(hess(jnp.asarray(x)), dtype=float))


def test_newton_leaves_a_stationary_saddle():
    refiner = LaplaceRefiner(_double_well)
    refiner.refine({"x": 1., "y": .5})
    x, count = refiner._newton(np.zeros(2), *_evaluators(refiner))
    assert abs(x[0]) == pytest.approx(2., abs=1e-2)
    assert x[1] == pytest.approx(0., abs=1e-4)
    assert count < 30


def test_saddle_start_is_not_certified_as_a_mode():
    point, _, report, _ = LaplaceRefiner(_double_well).refine({"x": 0., "y": 0.})
    assert report["certified"] and abs(float(point["x"])) == pytest.approx(2., abs=1e-2)


def test_newton_stops_when_no_step_helps():
    calls = []

    def evaluate(x):
        calls.append(1)
        return (0. if len(calls) == 1 else 1.), np.ones(1)

    x, count = LaplaceRefiner._newton(np.zeros(1), evaluate, lambda x: np.eye(1))
    assert x[0] == 0. and count < 30


def test_wall_of_a_curved_valley_is_not_certified():
    # Off the valley floor the large gradient inflates the curvature along it and
    # hides the slope: one local check would accept this point, 1.5 above the mode.
    refiner = LaplaceRefiner(lambda: _stiff(1e12))
    refiner.refine({"x": 0., "y": .3})
    evaluate, curvature = _evaluators(refiner)
    x = np.array([1.236, np.sin(1.236) + .3 + 7e-9])
    w, u = np.linalg.eigh(curvature(x))
    assert w[0] > 1e3
    assert 0.5 * np.sum(_scaled_gradient(evaluate(x)[1], w, u) ** 2) < .001
    assert not refiner._check(x, evaluate, curvature)[3]["certified"]
    x, _ = refiner._newton(x, evaluate, curvature)
    assert refiner._check(x, evaluate, curvature)[3]["certified"]
    assert x[0] == pytest.approx(-.149436, abs=1e-5)


def test_capture_lookup_has_no_slope_jump_at_grid_points():
    from jaxsedfit.context.spectral_data import (
        SPEC_CAPTURE_LOG_R_GRID as grid, smooth_table_lookup, spectral_aperture_capture_tables,
    )

    row = jnp.asarray(spectral_aperture_capture_tables([2.], [1.5], ["psf"])[0][0])
    lookup = jax.vmap(lambda x: smooth_table_lookup(x, grid, row))
    slope = jax.vmap(jax.grad(lambda x: smooth_table_lookup(x, grid, row)))
    nodes = jnp.asarray(grid[60:200])
    np.testing.assert_allclose(lookup(nodes), row[60:200], atol=1e-12)
    np.testing.assert_allclose(slope(nodes - 1e-9), slope(nodes + 1e-9), atol=1e-7)
    middle = nodes[:-1] + .5 * (grid[1] - grid[0])
    np.testing.assert_allclose(lookup(middle), np.interp(middle, grid, row), atol=3e-4)
    np.testing.assert_allclose(lookup(jnp.array([-50., 50.])), [row[0], row[-1]], atol=1e-12)


def test_host_kernel_has_no_cusp_where_the_template_resolution_is_reached():
    from jaxsedfit.spectral.model import host_kernel_sigma_kms

    slope = jax.vmap(jax.grad(lambda s: host_kernel_sigma_kms(s, 60., 2.5, 3500.)))
    dispersion = jnp.arange(5., 200., .05)
    assert np.max(np.abs(np.diff(slope(dispersion)))) < .02
    assert np.max(slope(dispersion)) < 3.
