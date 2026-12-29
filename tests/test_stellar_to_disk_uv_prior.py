"""Native HMsoft ratio prior, paired with the existing escaping stellar UV factor."""
import copy
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, substitute, trace

from jaxsedfit import JAXSEDFit
from jaxsedfit.config import GalaxyConfig, fit_config_from_mapping
from jaxsedfit.context.build import build_model_context
from jaxsedfit.model.agn import _powerlaw_jax
from jaxsedfit.model.constants import GRAHSP_BIATTENUATION_BREAK_A
from jaxsedfit.model.dust import _attenuation_curve
from jaxsedfit.model.sed import grahsp_photometric_model
from jaxsedfit.model.stellar import _build_host_state
from test_model_assembly import _cfg, _patch_ssp, _fixed_component_data

FIELD = "stellar_to_nuclear_disk_uv_ratio_scale"
SITE = "stellar_to_nuclear_disk_uv_ratio_prior"
LOG_RATIO = "stellar_to_nuclear_disk_uv_log_ratio"
FRACTION = "stellar_uv_fraction_of_stellar_and_disk"
ESCAPE = "stellar_escaping_uv_specific_rate_prior"


def test_ratio_config_validation_and_bundle_mapping(tmp_path):
    old = _cfg().to_dict()
    old["galaxy"].pop(FIELD)
    assert getattr(fit_config_from_mapping(old).galaxy, FIELD) is None
    for value in (0., -1., np.inf, np.nan):
        with pytest.raises(ValueError, match=FIELD):
            GalaxyConfig(**{FIELD: value}).validate()
    with pytest.raises(ValueError, match="2800 Angstrom"):
        GalaxyConfig(rest_wave_max=2700, **{FIELD: .25}).validate()
    cfg = _cfg()
    setattr(cfg.galaxy, FIELD, .25)
    cfg.galaxy.stellar_escaping_uv_specific_rate_scale_gyr_inv = .30
    cfg.prior_config.stellar_mass = dist.Normal(10.8, .5)
    p = tmp_path / "ratio_config.h5"
    for mapping, expected in ((old, None), (cfg.to_dict(), .25)):
        with h5py.File(p, "w") as f:
            JAXSEDFit._write_hdf5_node(f, "config", mapping)
        with h5py.File(p, "r") as f:
            recovered = fit_config_from_mapping(JAXSEDFit._read_hdf5_node(f, "config"))
        assert getattr(recovered.galaxy, FIELD) == expected
        if expected is not None:
            assert recovered.galaxy.stellar_escaping_uv_specific_rate_scale_gyr_inv == .30
            mass = recovered.prior_config.to_mapping()["log_stellar_mass"]
            np.testing.assert_allclose([mass.loc, mass.scale], [10.8, .5])


def _trace(context, data, components=False):
    fn = lambda: grahsp_photometric_model(context, include_components=components)
    return trace(seed(substitute(fn, data=data), 13)).get_trace()


def _independent_ratio(context, data, disk_parameters):
    """SSP-only luminosity and independently traced native bent disk at 2800 A."""
    cfg = context.fit_config
    work = seed(substitute(_build_host_state, data=data), 13)
    state = work(context, cfg.prior_config.to_mapping(), full_output=True,
                 redshift=context.fixed_redshift_jax)
    wave = context.rest_wave_jax
    k = _attenuation_curve(wave, -1.2, -3., 1.2, GRAHSP_BIATTENUATION_BREAK_A)
    stellar = state["host_rest"] * 10**(-.4 * jnp.exp(data["log_ebv_gal"]) * k)
    disk = _powerlaw_jax(wave, jnp.exp(data["log_agn_amp"])/5100.,
                         disk_parameters["uv_slope"], data["pl_slope"], 5100.,
                         disk_parameters["pl_bend_loc"], disk_parameters["pl_bend_width"],
                         disk_parameters["pl_cutoff"])
    disk = disk * 10**(-.4 * jnp.exp(data["log_ebv_agn"]) * k)
    # The W/A -> W/Hz scale cancels, so only native interpolation is needed.
    return jnp.interp(2800., wave, stellar) / jnp.interp(2800., wave, disk)


@pytest.mark.parametrize("spectroscopy", [False, True])
def test_hmsoft_ratio_once_no_prediction_changes(spectroscopy, monkeypatch):
    _patch_ssp(monkeypatch)
    from jaxsedfit.context import ssp
    loader = ssp._load_ssp_templates
    def scaled_loader(path):
        data = loader(path)
        data.ssp_flux = data.ssp_flux * 1e-15
        return data
    monkeypatch.setattr(ssp, "_load_ssp_templates", scaled_loader)
    cfg = _cfg(spectroscopy_enabled=spectroscopy, n_wave=256)
    cfg.agn.host_screen_on_agn = False
    cfg.galaxy.stellar_escaping_uv_specific_rate_scale_gyr_inv = .30
    cfg.prior_config.stellar_mass = dist.Normal(10.8, .5)
    old = build_model_context(copy.deepcopy(cfg))
    setattr(cfg.galaxy, FIELD, .25)
    active = build_model_context(cfg)
    b = _trace(old, _fixed_component_data(), True)
    fixed = {k: v["value"] for k,v in b.items() if v["type"] == "sample" and not v["is_observed"]}
    disk = {k:b[k]["value"] for k in ("uv_slope", "pl_bend_loc", "pl_bend_width", "pl_cutoff")}
    # Set a readable reference mass and tune only the test disk amplitude so
    # the independent expected ratio is exactly 0.25 at 10.8 solar dex.
    fixed["log_stellar_mass"] = jnp.asarray(10.8)
    rr = _independent_ratio(old, fixed, disk)
    fixed["log_agn_amp"] += jnp.log(rr/.25)
    b = _trace(old, fixed, True)
    a = _trace(active, fixed, True)
    assert set(a)-set(b) == {SITE, LOG_RATIO, FRACTION}
    for k in b:
        np.testing.assert_array_equal(a[k]["value"], b[k]["value"], err_msg=k)
        if b[k]["type"] == "sample":
            np.testing.assert_array_equal(a[k]["fn"].log_prob(a[k]["value"]), b[k]["fn"].log_prob(b[k]["value"]), err_msg=k)
    expected = _independent_ratio(active, fixed, disk)
    np.testing.assert_allclose(expected, .25, rtol=1e-11)
    np.testing.assert_allclose(a[LOG_RATIO]["value"], np.log(.25), rtol=1e-11)
    np.testing.assert_allclose(a[FRACTION]["value"], .2, rtol=1e-11)
    np.testing.assert_allclose(a[SITE]["fn"].log_factor, -np.log(2.), rtol=1e-11)
    np.testing.assert_array_equal(a[ESCAPE]["fn"].log_factor,b[ESCAPE]["fn"].log_factor)
    # The same one factor appears in the lean fitting trace as in catalog prediction.
    light = _trace(active, fixed, False)
    np.testing.assert_array_equal(light[SITE]["fn"].log_factor, a[SITE]["fn"].log_factor)
    for mass in (10., 10.8, 11.3):
        values = dict(fixed, log_stellar_mass=jnp.asarray(mass))
        factor = _trace(active, values)[SITE]["fn"].log_factor
        np.testing.assert_allclose(factor, -np.log1p(10**(2*(mass-10.8))), rtol=2e-9)
    if spectroscopy:
        def coordinates(v):
            return dict(fixed, log_ebv_gal=v[0], log_ebv_agn=v[1], log_stellar_mass=v[2], log_agn_amp=v[3])
        q = jnp.asarray([fixed[k] for k in ("log_ebv_gal", "log_ebv_agn", "log_stellar_mass", "log_agn_amp")])
        actual = jax.grad(lambda v: _trace(active, coordinates(v))[SITE]["fn"].log_factor)(q)
        expected_grad = jax.grad(lambda v: -jnp.log1p((_independent_ratio(active, coordinates(v),disk)/.25)**2))(q)
        np.testing.assert_allclose(actual,expected_grad,rtol=1e-7,atol=1e-10)
        assert actual[0]>0 and actual[1]<0 and actual[2]<0 and actual[3]>0


@pytest.mark.parametrize("fit_host,fit_agn", [(False,True),(True,False)])
def test_ratio_inactive_without_either_component(fit_host, fit_agn, monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_host=fit_host,fit_agn=fit_agn,spectroscopy_enabled=True,n_wave=256)
    cfg.galaxy.stellar_escaping_uv_specific_rate_scale_gyr_inv=.30
    setattr(cfg.galaxy,FIELD,.25)
    tr = _trace(build_model_context(cfg),_fixed_component_data())
    assert SITE not in tr and LOG_RATIO not in tr and FRACTION not in tr
    assert (ESCAPE in tr)==fit_host


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_ratio_floor_is_finite_at_zero_and_extreme_values(dtype):
    from jaxsedfit.model.sed import _stellar_to_disk_uv_log_weight
    zero = jnp.asarray(0., dtype=dtype)
    one = jnp.asarray(1., dtype=dtype)
    for star, disk in ((zero,zero),(zero,one),(one,zero),(one,one)):
        logratio, weight = _stellar_to_disk_uv_log_weight(star,disk,.25)
        assert np.isfinite([logratio,weight]).all() and weight<=0
        gradient = jax.grad(lambda x: _stellar_to_disk_uv_log_weight(x,disk,.25)[1])(star)
        assert np.isfinite(gradient)
    logratio, weight = _stellar_to_disk_uv_log_weight(zero,one,.25)
    expected = np.log(max(np.finfo(np.dtype(dtype)).tiny,1.e-100))
    np.testing.assert_allclose(logratio,expected,rtol=2e-7)
