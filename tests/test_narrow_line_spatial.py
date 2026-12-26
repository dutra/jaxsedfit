"""Spatial extent of the AGN narrow lines: ``agn.narrow_line_spatial``.

"extended" (default) captures narrow-line flux like the host, with the host
capture fraction of each band and spectrum. "point_like" captures it like the
nucleus: fraction 1 in the photometry and the point-source capture in the
spectra. Narrow lines stay in the constant (non-variable) AGN flux either way.
"""

import jax
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, substitute, trace

from jaxsedfit.config import (
    AGNConfig,
    EmissionLineTemplate,
    FeIITemplate,
    FilterCurve,
    FilterSet,
    FitConfig,
    GalaxyConfig,
    InferenceConfig,
    LikelihoodConfig,
    NebularConfig,
    Observation,
    PhotometryData,
    PriorConfig,
    SpectroscopyData,
)
from jaxsedfit.context.build import build_model_context
from jaxsedfit.model.sed import grahsp_photometric_model

jax.config.update("jax_enable_x64", True)

REDSHIFT = 0.3
METHODS = ["psf", "psf", "psf", "aperture", "model"]
PSF_FWHM = [1.5, 1.3, 1.2, 1.3, 1.3]
APERTURE = [np.nan, np.nan, np.nan, 3.0, np.nan]
# Observed-frame bands at z 0.3: H-beta + [O III], H-alpha, a band without strong lines, then the first band again as
# an aperture band and as a total-flux band.
BAND_EDGES = [(6100.0, 6700.0), (8300.0, 8800.0), (4500.0, 5500.0), (6100.0, 6700.0), (6100.0, 6700.0)]
PSF_BANDS = np.array([True, True, True, False, False])


@pytest.fixture
def fake_ssp(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.0, -0.3, 0.0])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, 0.0])
        ssp_wave = np.array([100.0, 500.0, 900.0, 2000.0, 5000.0, 10000.0, 30000.0])
        ssp_flux = np.full((4, 4, 7), 1.0e-16)

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr("jaxsedfit.context.ssp._SSP_DATA_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.ssp._HOST_BASIS_CACHE", {})


def _cfg(spatial=None, fit_lines=False, flux_calibration=None):
    # Without spectral lines the native SED narrow lines are used; they enter the photometry only
    # without a spectrum, so that case has no spectrum.
    wave = np.geomspace(3800.0, 9000.0, 600)
    agn = AGNConfig(
        fit_lines=fit_lines,
        use_smart_line_priors=False,
        line_flux_scale_mjy=0.1,
        feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0, 3000.0], lumin=[0.0, 1.0, 0.0], wavelength_unit="angstrom"),
        emission_line_template=EmissionLineTemplate(
            wave=[486.1, 500.7, 656.3], lumin_blagn=[1.0, 0.0, 0.5], lumin_sy2=[0.2, 1.0, 0.1],
            lumin_liner=[0.1, 0.3, 0.05], wavelength_unit="nm",
        ),
    )
    if spatial is not None:
        agn.narrow_line_spatial = spatial
    names = [f"f{i}" for i in range(len(METHODS))]
    spec_kwargs = {} if flux_calibration is None else {"flux_calibration": flux_calibration}
    return FitConfig(
        observation=Observation(object_id="narrow-line-spatial", redshift=REDSHIFT),
        photometry=PhotometryData(
            filter_names=names,
            fluxes=np.ones(len(names)),
            errors=np.full(len(names), 0.1),
            psf_fwhm_arcsec=PSF_FWHM,
            aperture_diameter_arcsec=APERTURE,
            photometry_method=METHODS,
        ),
        filters=FilterSet(
            curves=[
                FilterCurve(name=n, wave=[lo - 50.0, lo, hi, hi + 50.0], transmission=[0.0, 1.0, 1.0, 0.0])
                for n, (lo, hi) in zip(names, BAND_EDGES)
            ]
        ),
        galaxy=GalaxyConfig(
            fit_host=True, dsps_ssp_fn="fake.h5", rest_wave_min=100.0, rest_wave_max=3.0e6, n_wave=512,
            sfh_n_steps=16, use_energy_balance=True, dust_alpha=2.0, psf_host_response="gaussian_fit",
        ),
        agn=agn,
        likelihood=LikelihoodConfig(variability_uncertainty=False, use_host_capture_model=True),
        spectroscopy=SpectroscopyData(
            wave_obs=wave, fluxes=np.ones_like(wave), errors=np.full_like(wave, 0.1),
            aperture_diameter_arcsec=2.0, psf_fwhm_arcsec=1.4, **spec_kwargs,
        ) if fit_lines else None,
        nebular=NebularConfig(enabled=True, f_esc=0.0, f_dust=0.2, zgas=0.02, lines_width=300.0),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(stellar_mass=dist.Normal(8.0, 1.0e-6)),
    )


def _trace(cfg, data):
    context = build_model_context(cfg)
    model = substitute(lambda: grahsp_photometric_model(context, include_components=True), data=data)
    return trace(seed(model, 0)).get_trace()


def _latent(tr):
    return {k: np.asarray(v["value"]) for k, v in tr.items() if v["type"] == "sample" and not v.get("is_observed", False)}


def _value(tr, site):
    return np.asarray(tr[site]["value"])


def _log_factor(tr, site):
    return float(tr[site]["fn"].log_factor)


def test_config_default_and_validation():
    assert AGNConfig().narrow_line_spatial == "extended"
    cfg = AGNConfig(narrow_line_spatial=" Point_Like ")
    cfg.validate()
    assert cfg.narrow_line_spatial == "point_like"
    with pytest.raises(ValueError, match="narrow_line_spatial"):
        AGNConfig(narrow_line_spatial="resolved").validate()


SITES = (
    "pred_fluxes",
    "host_fluxes",
    "variable_agn_fluxes",
    "constant_agn_fluxes",
    "agn_fluxes",
    "captured_agn_narrow_line_fluxes",
    "extended_capture_source_fluxes",
    "host_capture_fraction_fluxes",
)
SPEC_SITES = ("spectrum_host_capture_fraction", "spec_host_model_fluxes", "spectral_line_model_narrow_aperture", "spectral_line_photometry")


@pytest.mark.parametrize("fit_lines", [False, True])
@pytest.mark.parametrize("host_scale", [0.4, 2.0])
def test_point_like_adds_exactly_the_uncaptured_narrow_line_flux(fake_ssp, fit_lines, host_scale):
    fixed = {"log_host_capture_scale_arcsec": np.log(host_scale), "log_ebv_gal": np.log(0.1)}
    base = _trace(_cfg(fit_lines=fit_lines), fixed)
    draw = {**_latent(base), **fixed}
    default_again = _trace(_cfg(fit_lines=fit_lines), draw)
    extended = _trace(_cfg("extended", fit_lines=fit_lines), draw)
    point = _trace(_cfg("point_like", fit_lines=fit_lines), draw)

    # Switch off (default or explicit "extended"): the base model, bit for bit.
    sites = SITES + (SPEC_SITES if fit_lines else ())
    for site in sites:
        np.testing.assert_array_equal(_value(extended, site), _value(default_again, site), err_msg=site)
        np.testing.assert_array_equal(_value(default_again, site), _value(base, site), err_msg=site)
    for site in ("photometry_loglike", "spectroscopy_loglike_factor")[: 2 if fit_lines else 1]:
        assert _log_factor(extended, site) == _log_factor(base, site), site

    cap = _value(extended, "host_capture_fraction_fluxes")
    assert np.all(cap[PSF_BANDS] < 1.0)
    # Point-like: the constant (narrow-line) AGN flux is the full narrow-line flux; extended captures cap of it.
    narrow_full = _value(point, "constant_agn_fluxes")
    assert np.all(narrow_full[:2] > 0.0)
    np.testing.assert_allclose(_value(extended, "constant_agn_fluxes"), cap * narrow_full, rtol=1e-12, atol=0.0)
    # Predicted PSF flux rises by exactly the narrow-line flux the extended model did not capture.
    dpred = _value(point, "pred_fluxes") - _value(extended, "pred_fluxes")
    np.testing.assert_allclose(dpred, (1.0 - cap) * narrow_full, rtol=1e-9, atol=1e-14 * np.abs(_value(point, "pred_fluxes")).max())
    assert np.all(dpred[:2] > 0.0)
    # Total-flux band: capture 1, nothing changes.
    assert cap[4] == 1.0 and dpred[4] == pytest.approx(0.0, abs=1e-14)
    # The variable AGN flux and the host are unchanged: narrow lines stay out of f_AGN_psf's numerator.
    np.testing.assert_allclose(_value(point, "variable_agn_fluxes"), _value(extended, "variable_agn_fluxes"), rtol=1e-12, atol=1e-16)
    np.testing.assert_array_equal(_value(point, "host_fluxes"), _value(extended, "host_fluxes"))
    assert _log_factor(point, "photometry_loglike") != _log_factor(extended, "photometry_loglike")

    if fit_lines:
        # Spectrum (point-source calibrated): narrow lines enter at capture 1 instead of the host capture.
        spec_cap = _value(extended, "spectrum_host_capture_fraction")[0]
        assert 0.0 < spec_cap < 1.0
        np.testing.assert_array_equal(_value(point, "spec_host_model_fluxes"), _value(extended, "spec_host_model_fluxes"))
        narrow_pt = _value(point, "spectral_line_model_narrow_aperture")
        assert np.max(narrow_pt) > 0.0
        np.testing.assert_allclose(_value(extended, "spectral_line_model_narrow_aperture"), spec_cap * narrow_pt, rtol=1e-12)
        assert _log_factor(point, "spectroscopy_loglike_factor") != _log_factor(extended, "spectroscopy_loglike_factor")


def test_point_like_uses_point_source_capture_for_aperture_calibrated_spectra(fake_ssp):
    fixed = {"log_host_capture_scale_arcsec": np.log(1.0), "log_ebv_gal": np.log(0.1)}
    base = _trace(_cfg(fit_lines=True, flux_calibration="aperture"), fixed)
    draw = {**_latent(base), **fixed}
    context = build_model_context(_cfg("point_like", fit_lines=True, flux_calibration="aperture"))
    point_source = float(np.asarray(context.spec_agn_capture_fraction)[0])
    assert 0.0 < point_source < 1.0
    extended = _trace(_cfg("extended", fit_lines=True, flux_calibration="aperture"), draw)
    point = _trace(_cfg("point_like", fit_lines=True, flux_calibration="aperture"), draw)
    spec_cap = _value(extended, "spectrum_host_capture_fraction")[0]
    ext = _value(extended, "spectral_line_model_narrow_aperture")
    pt = _value(point, "spectral_line_model_narrow_aperture")
    np.testing.assert_allclose(pt * spec_cap, ext * point_source, rtol=1e-12, atol=1e-30)
