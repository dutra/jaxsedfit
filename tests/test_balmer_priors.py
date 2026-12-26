"""Optional Balmer continuum priors: soft strength limit and upper velocity width."""

import numpy as np
import numpyro.distributions as dist
import pytest

from jaxsedfit.config import AGNConfig
from test_narrow_line_spatial import _cfg, _latent, _trace, _value, fake_ssp  # noqa: F401


def _model(**options):
    cfg = _cfg(fit_lines=True)
    cfg.agn.fit_balmer_continuum = True
    for name, value in options.items():
        setattr(cfg.agn, name, value)
    return cfg


def test_defaults_are_off_and_values_are_checked():
    cfg = AGNConfig()
    assert cfg.balmer_velocity_sigma_high is None and cfg.balmer_continuum_ratio_limit is None
    for name in ("balmer_velocity_sigma_high", "balmer_continuum_ratio_limit", "balmer_continuum_ratio_sigma"):
        with pytest.raises(ValueError, match=name):
            AGNConfig(**{name: 0.0}).validate()


def test_strength_penalty_is_soft_and_leaves_the_model_unchanged(fake_ssp):  # noqa: F811
    base = _trace(_model(), {})
    draw = _latent(base)
    assert "balmer_continuum_ratio_penalty" not in base
    penalties = []
    for norm in (1.0e-9, 1.0e3, 2.0e3):
        data = {**draw, "spectral_balmer_norm": np.asarray(norm)}
        limited = _trace(_model(balmer_continuum_ratio_limit=0.3), data)
        np.testing.assert_array_equal(_value(limited, "pred_fluxes"), _value(_trace(_model(), data), "pred_fluxes"))
        penalties.append(float(limited["balmer_continuum_ratio_penalty"]["fn"].log_factor))
    assert penalties[0] == 0.0 and penalties[2] < penalties[1] < 0.0
    # Doubling a strong continuum moves ln(ratio) by ln 2.
    step = np.sqrt(-2.0 * penalties[2]) - np.sqrt(-2.0 * penalties[1])
    assert step * 0.35 == pytest.approx(np.log(2.0), rel=1e-3)


def test_velocity_prior_narrows_only_the_upper_side(fake_ssp):  # noqa: F811
    draw = _latent(_trace(_model(), {}))
    center = float(_trace(_model(balmer_velocity_sigma_high=0.3), draw)["spectral_balmer_vel"]["fn"].loc)

    def log_prior(offset):
        data = {**draw, "spectral_balmer_vel": np.asarray(np.exp(center + offset))}
        site = _trace(_model(balmer_velocity_sigma_high=0.3), data)
        assert isinstance(site["spectral_balmer_vel"]["fn"], dist.LogNormal)
        normal = float(site["spectral_balmer_vel"]["fn"].log_prob(data["spectral_balmer_vel"])) + center + offset
        return normal + float(site["spectral_balmer_vel_upper_side"]["fn"].log_factor)

    assert log_prior(0.0) - log_prior(-0.8) == pytest.approx(2.0)
    assert log_prior(0.0) - log_prior(0.6) == pytest.approx(2.0)
    assert np.isfinite(log_prior(1.5))
