"""Rest-frame exclusion of photometric bands (likelihood.exclude_photometry_below_rest_wavelength)."""

from types import SimpleNamespace

import jax
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, substitute, trace

from jaxsedfit.config import (
    AGNConfig,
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
    fit_config_from_mapping,
)
from jaxsedfit.filters import filter_fraction_below, load_filter_curve, rest_excluded_photometry
from jaxsedfit.model import grahsp_photometric_model
from jaxsedfit.preload import build_model_context, rest_frame_photometry_exclusion

LYMAN_LIMIT = 912.0
# Observed cut at 3000 A: filter "blue" lies wholly below it, "edge" straddles it,
# "red" lies wholly above it.
Z_EDGE = 3000.0 / LYMAN_LIMIT - 1.0


def _triangle(name, lo, hi, n=201):
    wave = np.linspace(lo, hi, n)
    return FilterCurve(name=name, wave=wave, transmission=1.0 - np.abs(2.0 * (wave - lo) / (hi - lo) - 1.0))


CURVES = [_triangle("blue", 1500.0, 2500.0), _triangle("edge", 2500.0, 3500.0), _triangle("red", 4000.0, 6000.0)]
CHI2_SITES = (
    "sed_chi2",
    "sed_n_eff",
    "sed_reduced_chi2",
    "sed_chi2_ref",
    "sed_reduced_chi2_ref",
    "joint_chi2",
    "joint_n_eff",
    "joint_reduced_chi2",
    "joint_chi2_ref",
    "joint_n_ref",
    "joint_reduced_chi2_ref",
    "photometry_loglike",
)


def _cfg(fluxes=(1.0, 1.2, 1.5), errors=(0.1, 0.1, 0.1), upper=None, redshift=Z_EDGE, **likelihood_kwargs):
    return FitConfig(
        observation=Observation(object_id="obj", redshift=redshift),
        photometry=PhotometryData(
            filter_names=[c.name for c in CURVES],
            fluxes=list(fluxes),
            errors=list(errors),
            is_upper_limit=None if upper is None else list(upper),
        ),
        filters=FilterSet(curves=list(CURVES)),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake_restexcl.h5", n_wave=16, fit_host=True, fit_host_kinematics=True),
        agn=AGNConfig(fit_agn=False, fit_lines=False),
        nebular=NebularConfig(enabled=False),
        likelihood=LikelihoodConfig(variability_uncertainty=False, fit_spectrum_scale=False, **likelihood_kwargs),
        spectroscopy=SpectroscopyData(
            wave_obs=[5000.0, 5001.0, 5002.0, 5003.0],
            fluxes=[2.0, 4.0, 5.0, 3.0],
            errors=[0.1, 0.2, 0.1, 0.3],
            instrument="sdss",
            resolving_power=2000.0,
        ),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(stellar_mass=dist.Normal(8.0, 1.0e-6)),
    )


@pytest.fixture
def _fake_ssp(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.0, -0.3, 0.0])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, 0.0])
        ssp_wave = np.array([100.0, 500.0, 900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((4, 4, 6))

    monkeypatch.setattr("jaxsedfit.preload._SSP_DATA_CACHE", {})
    monkeypatch.setattr("jaxsedfit.preload._HOST_BASIS_CACHE", {})
    monkeypatch.setattr("jaxsedfit.preload._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr(
        "jaxsedfit.model._shift_and_broaden_single_spectrum_lnlam",
        lambda lnwave, spectrum, v_kms, sigma_kms: spectrum,
    )


DATA = {
    "gal_v_kms": np.array(0.0),
    "gal_sigma_kms": np.array(120.0),
    "log_ebv_gal": np.array(np.log(1.0e-12)),
    "dust_alpha": np.array(2.0),
    "log_systematics_width": np.array(np.log(0.12)),
    "frac_jitter": np.array(0.03),
}


def _sites(context):
    tr = trace(substitute(seed(grahsp_photometric_model, jax.random.PRNGKey(3)), data=DATA)).get_trace(
        context, include_components=False
    )
    out = {name: float(np.asarray(tr[name]["value"])) for name in CHI2_SITES if name != "photometry_loglike"}
    # numpyro.factor stores the log factor on its Unit distribution.
    out["photometry_loglike"] = float(np.asarray(tr["photometry_loglike"]["fn"].log_factor))
    return out


def _edge_fraction():
    curve = CURVES[1]
    return filter_fraction_below(curve.wave, curve.transmission, LYMAN_LIMIT * (1.0 + Z_EDGE))


# --------------------------------------------------------------------- fraction


def test_fraction_below_is_the_flat_fnu_share_of_the_model_band_flux(_fake_ssp):
    """Compare with the fitter's own band projection of a truncated flat-f_nu source."""
    from jaxsedfit.model import _project_fnu_mjy_filter_curves

    names = ["FUV_galex", "NUV_galex", "u_sdss", "g_sdss"]
    redshift = 2.6
    cfg = _cfg(redshift=redshift)
    cfg.photometry = PhotometryData(filter_names=names, fluxes=[1.0] * 4, errors=[0.1] * 4)
    # The real curves resampled finely, so the stepped source below is resolved.
    curves = []
    for name in names:
        native = load_filter_curve(name)
        fine = np.linspace(native.wave[0], native.wave[-1], 20001)
        curves.append(FilterCurve(name=name, wave=fine, transmission=np.interp(fine, native.wave, native.transmission)))
    cfg.filters = FilterSet(curves=curves)
    context = build_model_context(cfg)
    wave = np.asarray(context.packed_filter_curves_jax.wave)
    total = np.asarray(_project_fnu_mjy_filter_curves(context, wave, np.ones_like(wave)))
    # A flat f_nu source projects to itself: the band flux is the f_nu value.
    np.testing.assert_allclose(total, 1.0, rtol=1e-6)
    for rest_cut in (400.0, 500.0, 700.0, 912.0, 1000.0):
        cut = rest_cut * (1.0 + redshift)
        below = np.asarray(
            _project_fnu_mjy_filter_curves(context, wave, (wave < cut).astype(float))
        ) / total
        fraction = [filter_fraction_below(f.wave, f.native_transmission, cut) for f in context.filters]
        np.testing.assert_allclose(fraction, below, atol=2e-4)
    assert filter_fraction_below(wave[0], np.ones_like(wave[0]), 1.0) == 0.0
    assert filter_fraction_below(wave[0], np.ones_like(wave[0]), 1.0e6) == 1.0
    assert np.isnan(filter_fraction_below(wave[0], np.zeros_like(wave[0]), 2500.0))


def test_fraction_below_flat_response_closed_form():
    wave = np.linspace(2000.0, 4000.0, 20001)
    # Weight 1/lambda**2 on a flat response: (1/a - 1/cut) / (1/a - 1/b).
    expected = (1 / 2000.0 - 1 / 2500.0) / (1 / 2000.0 - 1 / 4000.0)
    assert filter_fraction_below(wave, np.ones_like(wave), 2500.0) == pytest.approx(expected, rel=1e-6)


def test_straddling_triangle_band_weights_its_blue_half_more():
    # Symmetric triangle centred on the cut: the 1/lambda weight favours the blue half.
    fraction = _edge_fraction()
    assert 0.5 < fraction < 0.56


# --------------------------------------------------------------- default off


def test_default_is_off_and_unchanged(_fake_ssp):
    assert LikelihoodConfig().exclude_photometry_below_rest_wavelength is None
    off = build_model_context(_cfg())
    assert off.data_mask.tolist() == [True, True, True]
    assert off.photometry_rest_excluded.tolist() == [False, False, False]
    assert np.all(np.isnan(off.photometry_rest_fraction_below))
    # A cut below every band changes nothing, bit for bit.
    harmless = build_model_context(_cfg(exclude_photometry_below_rest_wavelength=10.0))
    assert harmless.photometry_rest_excluded.tolist() == [False, False, False]
    np.testing.assert_array_equal(harmless.data_mask, off.data_mask)
    np.testing.assert_array_equal(harmless.upper_limits, off.upper_limits)
    np.testing.assert_array_equal(harmless.positive_detected_mask, off.positive_detected_mask)
    assert _sites(harmless) == _sites(off)


# ------------------------------------------------------------------- option on


@pytest.mark.parametrize(
    ("max_fraction", "expected"),
    [
        (0.5, [True, True, False]),  # edge band has slightly more than half below
        (0.6, [True, False, False]),  # a laxer threshold keeps the straddling band
        (0.0, [True, True, False]),  # any response below the cut
    ],
)
def test_excluded_bands_and_threshold(_fake_ssp, max_fraction, expected):
    context = build_model_context(
        _cfg(exclude_photometry_below_rest_wavelength=LYMAN_LIMIT, exclude_photometry_max_fraction_below=max_fraction)
    )
    assert context.photometry_rest_excluded.tolist() == expected
    np.testing.assert_allclose(context.photometry_rest_fraction_below, [1.0, _edge_fraction(), 0.0])
    assert context.data_mask.tolist() == [not flag for flag in expected]
    assert not np.any(context.upper_limits[context.photometry_rest_excluded])
    assert not np.any(context.positive_detected_mask[context.photometry_rest_excluded])


def test_statistics_equal_a_fit_without_the_excluded_bands(_fake_ssp):
    on = build_model_context(_cfg(exclude_photometry_below_rest_wavelength=LYMAN_LIMIT))
    off = build_model_context(_cfg())
    # The same photometry with the two excluded bands made unusable (NaN flux):
    # they are inactive in the likelihood, so the statistics must agree exactly.
    reference = build_model_context(_cfg(fluxes=(np.nan, np.nan, 1.5)))
    s_on, s_off, s_ref = _sites(on), _sites(off), _sites(reference)
    for name in CHI2_SITES:
        assert s_on[name] == pytest.approx(s_ref[name], rel=1e-12, abs=1e-12), name
    assert s_off["sed_n_eff"] == 3.0
    assert s_on["sed_n_eff"] == 1.0
    assert s_on["joint_n_eff"] == s_off["joint_n_eff"] - 2.0
    assert s_on["joint_n_ref"] == s_off["joint_n_ref"] - 2.0
    assert s_on["sed_reduced_chi2"] == pytest.approx(s_on["sed_chi2"] / 1.0)


def test_excluded_upper_limit_leaves_the_likelihood(_fake_ssp):
    with_limit = build_model_context(
        _cfg(upper=(True, False, False), exclude_photometry_below_rest_wavelength=LYMAN_LIMIT)
    )
    assert with_limit.upper_limits.tolist() == [False, False, False]
    detection = build_model_context(_cfg(exclude_photometry_below_rest_wavelength=LYMAN_LIMIT))
    assert _sites(with_limit) == _sites(detection)


def test_rest_excluded_photometry_helper(_fake_ssp):
    on = build_model_context(_cfg(exclude_photometry_below_rest_wavelength=LYMAN_LIMIT))
    assert rest_excluded_photometry(on, (3,)).tolist() == [True, True, False]
    assert rest_excluded_photometry(SimpleNamespace(), (3,)).tolist() == [False, False, False]


# ------------------------------------------------------- real filters, redshifts


def _real(names):
    curves = [load_filter_curve(name) for name in names]
    return [SimpleNamespace(wave=np.asarray(c.wave), native_transmission=np.asarray(c.transmission)) for c in curves]


@pytest.mark.parametrize(
    ("redshift", "max_fraction", "expected"),
    [
        (0.5, 0.5, [False, False, False, False]),
        (1.0, 0.5, [True, False, False, False]),  # FUV below the limit, NUV mostly above
        (1.7, 0.5, [True, True, False, False]),  # NUV pivot below the limit
        (2.2, 0.5, [True, True, False, False]),
        (2.8, 0.5, [True, True, False, False]),  # u straddles, about a third below
        (2.8, 0.25, [True, True, True, False]),  # stricter threshold drops it
        (3.0, 0.5, [True, True, True, False]),  # u mostly below
        (3.5, 0.5, [True, True, True, False]),  # g still mostly above
    ],
)
def test_galex_and_sdss_bands_by_redshift(redshift, max_fraction, expected):
    filters = _real(["FUV_galex", "NUV_galex", "u_sdss", "g_sdss"])
    fraction, excluded = rest_frame_photometry_exclusion(
        filters, redshift=redshift, rest_wavelength=LYMAN_LIMIT, max_fraction_below=max_fraction
    )
    assert excluded.tolist() == expected
    assert np.all((fraction >= 0.0) & (fraction <= 1.0))


def test_disabled_exclusion_helper():
    fraction, excluded = rest_frame_photometry_exclusion(
        _real(["NUV_galex"]), redshift=3.0, rest_wavelength=None, max_fraction_below=0.5
    )
    assert excluded.tolist() == [False]
    assert np.isnan(fraction).all()


# ------------------------------------------------------------ validation, I/O


def test_validation():
    with pytest.raises(ValueError, match="fixed"):
        cfg = _cfg(exclude_photometry_below_rest_wavelength=LYMAN_LIMIT)
        cfg.observation.redshift_mode = "fit"
        cfg.validate()
    for bad in (0.0, -912.0, np.inf):
        with pytest.raises(ValueError, match="positive finite"):
            _cfg(exclude_photometry_below_rest_wavelength=bad).validate()
    for bad in (-0.1, 1.0, np.nan):
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            _cfg(exclude_photometry_max_fraction_below=bad).validate()
    # Off with a fitted redshift stays valid.
    cfg = _cfg()
    cfg.observation.redshift_mode = "fit"
    cfg.validate()


def test_config_round_trip_and_old_mappings():
    cfg = _cfg(exclude_photometry_below_rest_wavelength=LYMAN_LIMIT, exclude_photometry_max_fraction_below=0.3)
    restored = fit_config_from_mapping(cfg.to_dict())
    assert restored.likelihood.exclude_photometry_below_rest_wavelength == LYMAN_LIMIT
    assert restored.likelihood.exclude_photometry_max_fraction_below == 0.3
    old = cfg.to_dict()
    del old["likelihood"]["exclude_photometry_below_rest_wavelength"]
    del old["likelihood"]["exclude_photometry_max_fraction_below"]
    restored_old = fit_config_from_mapping(old)
    assert restored_old.likelihood.exclude_photometry_below_rest_wavelength is None
    assert restored_old.likelihood.exclude_photometry_max_fraction_below == 0.5


# ------------------------------------------------------------ spectrum figure


def test_spectrum_figure_keeps_excluded_psf_band_marked_as_not_fitted():
    from jaxsedfit import JAXSEDFit
    from jaxsedfit.spectral_plotting import observed_photometry_for_plot

    fitter = JAXSEDFit.__new__(JAXSEDFit)
    names = [f"{band}_sdss" for band in "ugriz"]
    fitter.config = SimpleNamespace(
        photometry=SimpleNamespace(filter_names=names, photometry_method=["psf"] * 5)
    )
    excluded = np.array([True, False, False, False, False])
    fitter.context = SimpleNamespace(
        fluxes=np.full(5, 0.05),
        errors=np.full(5, 0.005),
        # The exclusion clears data_mask; the band must still be shown.
        data_mask=~excluded,
        photometry_rest_excluded=excluded,
    )
    bands, mags, _ = fitter._sdss_psf_photometry_for_spectral_plot()
    assert bands == list("ugriz")
    assert fitter._sdss_psf_excluded_bands(bands) == ["u"]
    # Without the exclusion nothing changes: a band absent from data_mask is not shown.
    fitter.context = SimpleNamespace(
        fluxes=np.full(5, 0.05), errors=np.full(5, 0.005), data_mask=~excluded
    )
    assert fitter._sdss_psf_photometry_for_spectral_plot()[0] == list("griz")
    assert fitter._sdss_psf_excluded_bands(list("griz")) == []

    plotter = SimpleNamespace(
        use_psf_phot=True, psf_bands=list("ugriz"), psf_mags=mags, psf_mag_errs=np.full(5, 0.1), z=2.5
    )
    points = observed_photometry_for_plot(plotter, return_bands=True)
    assert points[-1] == list("ugriz")
    assert len(observed_photometry_for_plot(plotter)) == 4
