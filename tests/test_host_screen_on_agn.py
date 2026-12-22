"""AGNConfig.host_screen_on_agn: whether the host-galaxy dust screen also attenuates the AGN light."""

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxsedfit.config import AGNConfig, EmissionLineTemplate, FeIITemplate, FilterCurve, FilterSet, GalaxyConfig
from jaxsedfit.model.constants import GRAHSP_BIATTENUATION_BREAK_A
from jaxsedfit.model.dust import _apply_biattenuation, _attenuation_curve, _noll2009_attenuation_curve
from jaxsedfit.simulation import simulate, simulation_config

jax.config.update("jax_enable_x64", True)
FILTERS = ["f1", "f2", "f3"]


def _grahsp(wave):
    return np.asarray(_attenuation_curve(wave, -1.2, -3.0, 1.2, GRAHSP_BIATTENUATION_BREAK_A))


def test_default_is_single_screen():
    assert AGNConfig().host_screen_on_agn is False


def test_biattenuation_explicit_true_equals_default_and_false_drops_host_screen_on_agn():
    wave = np.geomspace(912.0, 5.0e4, 300)
    gal, agn = np.ones_like(wave), 2.0 * np.ones_like(wave)
    args = (wave, gal, agn, 0.3, 0.5, -1.2, -3.0, 1.2, GRAHSP_BIATTENUATION_BREAK_A)
    default = _apply_biattenuation(*args)
    explicit = _apply_biattenuation(*args, host_screen_on_agn=True)
    for a, b in zip(default, explicit):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    gal_att, agn_att, host_abs, dust = _apply_biattenuation(*args, host_screen_on_agn=False)
    curve = _grahsp(wave)
    np.testing.assert_allclose(gal_att, gal * 10 ** (-0.4 * 0.3 * curve), rtol=1e-12)
    np.testing.assert_allclose(agn_att, agn * 10 ** (-0.4 * 0.5 * curve), rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(host_abs), np.asarray(default[2]))  # host energy budget unchanged
    np.testing.assert_array_equal(np.asarray(dust), np.asarray(default[3]))
    # Noll host curve: the AGN still sees only its own GRAHSP screen.
    gal_att, agn_att, _, _ = _apply_biattenuation(*args, noll_delta=-0.3, host_screen_on_agn=False)
    np.testing.assert_allclose(gal_att, gal * 10 ** (-0.4 * 0.3 * np.asarray(_noll2009_attenuation_curve(wave, -0.3))), rtol=1e-12)
    np.testing.assert_allclose(agn_att, agn * 10 ** (-0.4 * 0.5 * curve), rtol=1e-12)


@pytest.fixture
def fake_ssp(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.5, -1.0, -0.5])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((4, 7, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr("jaxsedfit.context.ssp._SSP_DATA_CACHE", {})


def _config(**agn_kwargs):
    filters = FilterSet(curves=[
        FilterCurve(name="f1", wave=[1500.0, 2000.0, 2500.0], transmission=[0.0, 1.0, 0.0]),
        FilterCurve(name="f2", wave=[5000.0, 6000.0, 7000.0], transmission=[0.0, 1.0, 0.0]),
        FilterCurve(name="f3", wave=[7000.0, 8000.0, 9000.0], transmission=[0.0, 1.0, 0.0]),
    ])
    cfg = simulation_config(
        FILTERS,
        redshift=0.01,
        filters=filters,
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", rest_wave_max=20000.0, n_wave=256, sfh_n_steps=64),
        agn=AGNConfig(
            feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0], lumin=[1.0, 0.5], wavelength_unit="angstrom"),
            emission_line_template=EmissionLineTemplate(
                wave=[121.6, 486.1], lumin_blagn=[1.0, 0.5], lumin_sy2=[0.2, 0.1], lumin_liner=[0.1, 0.05],
                wavelength_unit="angstrom",
            ),
            **agn_kwargs,
        ),
    )
    cfg.prior_config.agn.log_amp = dist.Uniform(np.log(1e34), np.log(1e35))
    return cfg


def _fixed(ebv_gal, ebv_agn, n=3):
    return {
        "log_stellar_mass": np.full(n, 10.0),
        "log_ebv_gal": np.log(np.full(n, ebv_gal)),
        "log_ebv_agn": np.log(np.full(n, ebv_agn)),
        "log_agn_amp": np.full(n, np.log(5e34)),
    }


def test_simulation_default_equals_explicit_false(fake_ssp):
    a = simulate(_config(), _fixed(0.3, 0.2), seed=4)
    b = simulate(_config(host_screen_on_agn=False), _fixed(0.3, 0.2), seed=4)
    np.testing.assert_array_equal(a.fluxes, b.fluxes)


def test_simulation_false_agn_light_ignores_host_screen(fake_ssp):
    off = _config(host_screen_on_agn=False)
    lo = simulate(off, _fixed(0.01, 0.2), seed=5)
    hi = simulate(off, _fixed(1.0, 0.2), seed=5)
    on = simulate(_config(host_screen_on_agn=True, disk_ebv_half_t_scale=None), _fixed(1.0, 0.2), seed=5)
    # The light that ebv_agn attenuates does not depend on the host E(B-V) when the switch is off ...
    for key in AGN_SCREENED_FLUXES:
        np.testing.assert_allclose(lo.components[key], hi.components[key], rtol=1e-10, atol=1e-30)
    # ... and is brighter than with the host screen in front of the nucleus.
    assert np.all(np.asarray(hi.components["disk_fluxes"])[:, 0] > np.asarray(on.components["disk_fluxes"])[:, 0])
    # The torus keeps the host screen (unchanged by the switch); the host still sees ebv_gal.
    np.testing.assert_array_equal(np.asarray(hi.components["torus_fluxes"]), np.asarray(on.components["torus_fluxes"]))
    assert np.all(np.asarray(hi.components["torus_fluxes"]) < np.asarray(lo.components["torus_fluxes"]))
    np.testing.assert_array_equal(np.asarray(hi.components["host_fluxes"]), np.asarray(on.components["host_fluxes"]))
    assert np.all(np.asarray(hi.components["host_fluxes"])[:, 0] < np.asarray(lo.components["host_fluxes"])[:, 0])


AGN_SCREENED_FLUXES = ("disk_fluxes", "feii_fluxes", "balmer_fluxes", "line_fluxes", "line_bl_fluxes", "line_nl_fluxes", "line_liner_fluxes")
AGN_SCREENED_REST = ("disk_rest_sed", "feii_rest_sed", "balmer_rest_sed", "line_rest_sed", "line_bl_rest_sed", "line_nl_rest_sed", "line_liner_rest_sed")


# Joint (photometry + spectrum) model, with the small assembly configuration of test_model_assembly.
def _joint(monkeypatch, host_screen_on_agn=None):
    from test_model_assembly import _cfg, _patch_ssp
    from jaxsedfit.context.build import build_model_context

    _patch_ssp(monkeypatch)
    cfg = _cfg(spectroscopy_enabled=True)
    if host_screen_on_agn is not None:
        cfg.agn.host_screen_on_agn = host_screen_on_agn
        if host_screen_on_agn:
            cfg.agn.disk_ebv_half_t_scale = None
    return build_model_context(cfg)


def _joint_trace(context, ebv_gal, ebv_agn):
    from test_model_assembly import _deterministic_trace, _fixed_component_data, _log_positive

    data = _fixed_component_data()
    data["log_ebv_gal"] = _log_positive(ebv_gal)
    data["log_ebv_agn"] = _log_positive(ebv_agn)
    tr = _deterministic_trace(context, data)
    return {k: np.asarray(v["value"], dtype=float) for k, v in tr.items() if v["type"] in ("deterministic", "sample")}


def test_joint_default_equals_explicit_false(monkeypatch):
    a = _joint_trace(_joint(monkeypatch), 0.3, 0.2)
    b = _joint_trace(_joint(monkeypatch, False), 0.3, 0.2)
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def test_joint_false_sed_and_spectrum_agn_ignore_host_screen(monkeypatch):
    off = _joint(monkeypatch, False)
    lo, hi = _joint_trace(off, 1e-12, 0.2), _joint_trace(off, 0.8, 0.2)
    on_no_host = _joint_trace(_joint(monkeypatch, True), 1e-12, 0.2)
    on = _joint_trace(_joint(monkeypatch, True), 0.8, 0.2)
    for key in AGN_SCREENED_REST + AGN_SCREENED_FLUXES + ("spec_disk_model_fluxes",):
        # SED grid and spectral pixels alike: the AGN light is the same as with no host screen at all.
        np.testing.assert_allclose(hi[key], lo[key], rtol=1e-10, atol=1e-300, err_msg=key)
        np.testing.assert_allclose(hi[key], on_no_host[key], rtol=1e-8, atol=1e-300, err_msg=key)
    assert np.sum(hi["spec_disk_model_fluxes"]) > np.sum(on["spec_disk_model_fluxes"])
    # Host light and torus still see ebv_gal, exactly as with the switch on.
    for key in ("host_rest_sed", "host_fluxes", "spec_host_model_fluxes", "torus_rest_sed", "torus_fluxes", "spec_torus_model_fluxes"):
        np.testing.assert_array_equal(hi[key], on[key], err_msg=key)
    assert np.sum(hi["host_rest_sed"]) < np.sum(lo["host_rest_sed"])
    assert np.sum(hi["torus_rest_sed"]) < np.sum(lo["torus_rest_sed"])


def test_joint_false_gradients_finite(monkeypatch):
    import jax.numpy as jnp
    from numpyro.handlers import seed, substitute, trace
    from jaxsedfit.model.sed import grahsp_photometric_model
    from test_model_assembly import _fixed_component_data

    context = _joint(monkeypatch, False)
    data = _fixed_component_data()

    def log_prob(x):
        d = {**data, "log_ebv_gal": x[0], "log_ebv_agn": x[1]}
        tr = trace(seed(substitute(lambda: grahsp_photometric_model(context), data=d), 0)).get_trace()
        return sum(jnp.sum(site["fn"].log_prob(site["value"])) for site in tr.values() if site["type"] == "sample")

    g = np.asarray(jax.grad(log_prob)(jnp.log(jnp.asarray([0.2, 0.1]))))
    assert np.all(np.isfinite(g)), g
    assert np.all(g != 0.0), g  # the host still depends on ebv_gal, the AGN on ebv_agn
