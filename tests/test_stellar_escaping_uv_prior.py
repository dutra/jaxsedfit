"""The QVC stellar UV weight is a native host-state factor, with no model changes."""
import copy
import jax
import jax.numpy as jnp
import numpy as np
from numpyro.handlers import seed, substitute, trace
import pytest

from jaxsedfit.config import GalaxyConfig, fit_config_from_mapping
from jaxsedfit.context.build import build_model_context
from jaxsedfit.model.constants import GRAHSP_BIATTENUATION_BREAK_A
from jaxsedfit.model.dust import _attenuation_curve, _noll2009_attenuation_curve
from jaxsedfit.model.sed import grahsp_photometric_model
from jaxsedfit.model.stellar import _build_host_state, _young_host_rest_on_basis
from test_model_assembly import _cfg, _patch_ssp, _fixed_component_data

FIELD = "stellar_escaping_uv_specific_rate_scale_gyr_inv"
SITE = "stellar_escaping_uv_specific_rate_prior"
RATE = "stellar_escaping_uv_specific_rate_gyr_inv"


def test_config_validation_and_older_mapping(tmp_path):
    old = _cfg().to_dict()
    old["galaxy"].pop(FIELD)
    assert getattr(fit_config_from_mapping(old).galaxy, FIELD) is None
    for scale in (0., -1., float("inf"), float("nan")):
        cfg = GalaxyConfig(**{FIELD: scale})
        with pytest.raises(ValueError, match=FIELD):
            cfg.validate()
    with pytest.raises(ValueError, match="2800 Angstrom"):
        GalaxyConfig(rest_wave_max=2700, **{FIELD: .3}).validate()
    cfg = _cfg()
    setattr(cfg.galaxy, FIELD, .3)
    assert getattr(fit_config_from_mapping(cfg.to_dict()).galaxy, FIELD) == .3
    # Use the native HDF5 configuration reader/writer for both generations.
    import h5py
    from jaxsedfit import JAXSEDFit
    path = tmp_path / "config_roundtrip.h5"
    for mapping, expected in ((old, None), (cfg.to_dict(), .3)):
        with h5py.File(path, "w") as f:
            JAXSEDFit._write_hdf5_node(f, "config", mapping)
        with h5py.File(path, "r") as f:
            recovered = fit_config_from_mapping(JAXSEDFit._read_hdf5_node(f, "config"))
        assert getattr(recovered.galaxy, FIELD) == expected


def _trace(context, data, components=False):
    fn = lambda: grahsp_photometric_model(context, include_components=components)
    return trace(seed(substitute(fn, data=data), 13)).get_trace()


def _factor(context, data):
    return _trace(context, data)[SITE]["fn"].log_factor


def _independent_rate(context, data):
    """Use the separately traced native SFH basis then explicit independent host screens."""
    cfg = context.fit_config
    host_data = {k: v for k, v in data.items()}
    work = seed(substitute(_build_host_state, data=host_data), 13)
    state = work(context, cfg.prior_config.to_mapping(), full_output=True,
                 redshift=context.fixed_redshift_jax)
    wave = context.rest_wave_jax
    stellar = state["host_rest"]
    ebv = jnp.exp(data["log_ebv_gal"])
    if cfg.galaxy.attenuation_curve == "noll2009":
        curve = _noll2009_attenuation_curve(wave, data["dust_delta"])
    else:
        curve = _attenuation_curve(wave, -1.2, -3.0, 1.2, GRAHSP_BIATTENUATION_BREAK_A)
    if cfg.galaxy.differential_attenuation:
        young = _young_host_rest_on_basis(context, state, context.host_basis_jax)
        extra = ebv * (1 / cfg.galaxy.old_to_young_ebv_ratio - 1)
        stellar = stellar - young + young * 10 ** (-.4 * extra * curve)
    escaped = stellar * 10 ** (-.4 * ebv * curve)
    # Independent formula in physically readable units.
    uv_lsun = 2800. * jnp.interp(2800., wave, escaped) / 3.828e26
    sfr = 1.09e-10 * 3.3 * uv_lsun
    return 1e9 * sfr / 10**state["log_stellar_mass"]


@pytest.mark.parametrize("spectroscopy,curve,differential", [
    (False, "grahsp", False),
    (True, "grahsp", False),
    (True, "noll2009", True),
])
def test_once_exact_rate_and_unchanged_likelihood(spectroscopy, curve, differential, monkeypatch):
    _patch_ssp(monkeypatch)
    # The assembly fixture has unit Lsun/Hz entries. Rescale its absolute
    # amplitude to a stellar SPS-like scale so cancellation around mass
    # invariance can be tested in physical prior units.
    from jaxsedfit.context import ssp
    loader = ssp._load_ssp_templates
    def scaled_loader(path):
        data = loader(path)
        data.ssp_flux = data.ssp_flux * 1e-15
        return data
    monkeypatch.setattr(ssp, "_load_ssp_templates", scaled_loader)
    cfg = _cfg(spectroscopy_enabled=spectroscopy, n_wave=256)
    cfg.galaxy.attenuation_curve = curve
    cfg.galaxy.differential_attenuation = differential
    cfg.agn.host_screen_on_agn = False
    legacy = build_model_context(copy.deepcopy(cfg))
    setattr(cfg.galaxy, FIELD, .3)
    active = build_model_context(cfg)
    data = _fixed_component_data()
    data["dust_delta"] = -.3
    base = _trace(legacy, data, True)
    # Explicitly hold every native sample coordinate fixed, including the
    # shared metallicity/SFH sites and joint calibration parameters.
    fixed = {k: v["value"] for k,v in base.items() if v["type"] == "sample" and not v["is_observed"]}
    fitted = _trace(active, fixed, True)
    assert set(fitted)-set(base) == {SITE, RATE}
    for k in base:
        np.testing.assert_array_equal(fitted[k]["value"], base[k]["value"], err_msg=k)
        if base[k]["type"] == "sample":
            np.testing.assert_allclose(fitted[k]["fn"].log_prob(fitted[k]["value"]),
                                       base[k]["fn"].log_prob(base[k]["value"]), rtol=0., atol=0.)
    expected = _independent_rate(active, fixed)
    assert float(expected) > 0
    tolerance = 1e-9 if differential else 1e-11
    np.testing.assert_allclose(fitted[RATE]["value"], expected, rtol=tolerance)
    np.testing.assert_allclose(fitted[SITE]["fn"].log_factor, -expected/.3, rtol=tolerance)
    # Lightweight MAP/NUTS path also includes exactly the same factor.
    light = _trace(active, fixed, False)
    np.testing.assert_allclose(light[SITE]["fn"].log_factor, -expected/.3, rtol=tolerance)
    higher = dict(fixed, log_ebv_gal=jnp.log(.8))
    assert float(_factor(active, higher)) > float(_factor(active, fixed))
    np.testing.assert_array_equal(_factor(active, fixed), _factor(active, dict(fixed, log_ebv_agn=jnp.log(.8))))
    if spectroscopy and not differential:
        # Differentiate the actual model factor and an independent physical
        # calculation at fixed state, including the shared surviving mass.
        def coords(x):
            return dict(fixed, log_ebv_gal=x[0], log_ebv_agn=x[1], log_stellar_mass=x[2])
        x = jnp.asarray([fixed["log_ebv_gal"], fixed["log_ebv_agn"], fixed["log_stellar_mass"]])
        actual = jax.grad(lambda y: _factor(active, coords(y)))(x)
        expected_grad = jax.grad(lambda y: -_independent_rate(active, coords(y))/.3)(x)
        np.testing.assert_allclose(actual, expected_grad, rtol=1e-7, atol=1e-11)
        assert actual[0] > 0 and actual[1] == 0.
        assert abs(float(actual[2])) < 1e-9


def test_disabled_host_has_no_rate_site(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_host=False, spectroscopy_enabled=True, n_wave=256)
    setattr(cfg.galaxy, FIELD, .3)
    context = build_model_context(cfg)
    tr = _trace(context, _fixed_component_data())
    assert SITE not in tr and RATE not in tr
