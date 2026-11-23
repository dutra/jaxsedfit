"""Filter-curve registry: name aliases, loading of the vendored filter curves and
normalization of user-supplied curves.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import FilterCurve

FILTER_NAME_ALIASES = {
    "FUV_galex": "galex.FUV",
    "NUV_galex": "galex.NUV",
    "B_johnson": "generic.johnson.B",
    "V_johnson": "generic.johnson.V",
    "u_sdss": "sloan.sdss.u",
    "g_sdss": "sloan.sdss.g",
    "r_sdss": "sloan.sdss.r",
    "i_sdss": "sloan.sdss.i",
    "z_sdss": "sloan.sdss.z",
    "J_2mass": "2mass.J",
    "H_2mass": "2mass.H",
    "Ks_2mass": "2mass.Ks",
    "Y_vhs": "paranal.vircam.Y",
    "J_vhs": "paranal.vircam.J",
    "H_vhs": "paranal.vircam.H",
    "Ks_vhs": "paranal.vircam.Ks",
    "Y_ukidss": "ukirt.wfcam.Y",
    "J_ukidss": "ukirt.wfcam.J",
    "H_ukidss": "ukirt.wfcam.H",
    "K_ukidss": "ukirt.wfcam.K",
    "W1": "wise.W1",
    "W2": "wise.W2",
    "W3": "wise.W3",
    "W4": "wise.W4",
}


def _package_resource_path(relpath: str) -> Path:
    """Return an absolute path to a packaged jaxsedfit resource.

    Parameters
    ----------
    relpath : str
        Resource path relative to the ``jaxsedfit`` package root.
    """
    return Path(str(resources.files("jaxsedfit").joinpath(relpath)))


@lru_cache(maxsize=1)
def vendored_filter_registry() -> dict[str, str]:
    """Return the packaged filter registry as ``filter_name -> resource path``."""
    registry_path = _package_resource_path("resources/filters/filter_registry.txt")
    data = np.loadtxt(registry_path, dtype=str, comments="#")
    if data.ndim == 1:
        data = data[None, :]
    return dict(zip(data[:, 0].tolist(), data[:, 1].tolist()))


def resolve_filter_name(filter_name: str) -> str:
    """Return the canonical vendored filter name for a public alias.

    Parameters
    ----------
    filter_name : str
        Filter name or public alias (e.g. ``'g_sdss'``).
    """
    return FILTER_NAME_ALIASES.get(str(filter_name), str(filter_name))


def filter_effective_wavelength(wave: Sequence[float], transmission: Sequence[float]) -> float:
    """Compute the filter pivot wavelength used for exact f_lambda-to-f_nu conversion.

    Parameters
    ----------
    wave : Sequence[float]
        Filter wavelength samples in Angstrom.
    transmission : Sequence[float]
        Energy-counting transmission at ``wave``.
    """
    wave_arr = np.asarray(wave, dtype=float)
    trans_arr = np.asarray(transmission, dtype=float)
    numerator = float(np.trapezoid(trans_arr, wave_arr))
    denominator = float(np.trapezoid(trans_arr / np.maximum(wave_arr, 1.0e-30) ** 2, wave_arr))
    if numerator <= 0.0 or denominator <= 0.0:
        return float(np.nanmean(wave_arr))
    return float(np.sqrt(numerator / denominator))


def filter_fraction_below(wave: Sequence[float], transmission: Sequence[float], wavelength_cut: float) -> float:
    """Return the fraction of a band's response at wavelengths below a cut.

    The weight per unit wavelength is ``T(lambda) / lambda**2`` with ``T`` the
    energy-counting transmission. jaxsedfit's band flux is
    ``<f_lambda> = int f_lambda T dlambda / int T dlambda`` converted to f_nu at
    the pivot wavelength, so for a source with flat ``f_nu``
    (``f_lambda ∝ lambda**-2``) this weight gives exactly the fraction of the
    band flux that comes from ``lambda < wavelength_cut``. The curve is
    integrated with the trapezoid rule, splitting the interval that contains
    the cut at the linearly interpolated transmission.

    Parameters
    ----------
    wave : Sequence[float]
        Filter wavelength samples in Angstrom, increasing.
    transmission : Sequence[float]
        Energy-counting transmission at ``wave``.
    wavelength_cut : float
        Cut wavelength in the same frame as ``wave`` (Angstrom).

    Returns
    -------
    float
        Fraction in [0, 1]; NaN when the curve has no positive response.
    """
    wave_arr = np.asarray(wave, dtype=float)
    weight = np.clip(np.asarray(transmission, dtype=float), 0.0, None) / np.maximum(wave_arr, 1.0e-30) ** 2
    total = float(np.trapezoid(weight, wave_arr))
    if not (np.isfinite(total) and total > 0.0):
        return float("nan")
    cut = float(wavelength_cut)
    if cut <= wave_arr[0]:
        return 0.0
    if cut >= wave_arr[-1]:
        return 1.0
    below = wave_arr < cut
    part_wave = np.append(wave_arr[below], cut)
    part_weight = np.append(weight[below], np.interp(cut, wave_arr, weight))
    return float(np.clip(np.trapezoid(part_weight, part_wave) / total, 0.0, 1.0))


def rest_excluded_photometry(context, shape) -> np.ndarray:
    """Return the per-band rest-frame exclusion flags of a model context.

    ``ModelContext.photometry_rest_excluded`` (set by
    ``likelihood.exclude_photometry_below_rest_wavelength``) when it matches
    ``shape``, else all False (contexts built before the option existed).
    """
    excluded = np.asarray(getattr(context, "photometry_rest_excluded", np.zeros(0, dtype=bool)), dtype=bool)
    if excluded.shape != np.zeros(shape, dtype=bool).shape:
        return np.zeros(shape, dtype=bool)
    return excluded


def normalize_filter_curve(curve: FilterCurve, name: str | None = None) -> FilterCurve:
    """Return a sorted, unique, non-negative filter curve.

    Parameters
    ----------
    curve : FilterCurve
        Input filter curve.
    name : str or None
        Name for the returned curve; defaults to ``curve.name``.
    """
    wave = np.asarray(curve.wave, dtype=float)
    trans = np.clip(np.asarray(curve.transmission, dtype=float), 0.0, None)
    if wave.ndim != 1 or trans.ndim != 1 or wave.size != trans.size:
        raise ValueError(f"Filter curve {curve.name!r} must have 1D wave/transmission arrays of equal length.")
    if wave.size < 3:
        raise ValueError(f"Filter curve {curve.name!r} must have at least 3 wavelength samples.")
    finite = np.isfinite(wave) & np.isfinite(trans)
    wave = wave[finite]
    trans = trans[finite]
    if wave.size < 3:
        raise ValueError(f"Filter curve {curve.name!r} must have at least 3 finite wavelength samples.")
    order = np.argsort(wave, kind="stable")
    wave, trans = wave[order], trans[order]
    unique = np.concatenate(([True], np.diff(wave) > 0))
    wave, trans = wave[unique], trans[unique]
    if wave.size < 3:
        raise ValueError(f"Filter curve {curve.name!r} must have at least 3 unique wavelength samples.")
    wave = wave.copy()
    trans = trans.copy()
    trans[0] = 0.0
    trans[-1] = 0.0
    return FilterCurve(
        name=name if name is not None else curve.name,
        wave=wave,
        transmission=trans,
        effective_wavelength=filter_effective_wavelength(wave, trans),
    )


def load_filter_curve(filter_name: str) -> FilterCurve:
    """Load one packaged jaxsedfit filter curve by canonical name or alias.

    Parameters
    ----------
    filter_name : str
        Canonical vendored filter name or public alias.
    """
    resolved_name = resolve_filter_name(filter_name)
    relpath = vendored_filter_registry().get(resolved_name)
    if relpath is None:
        raise ValueError(f"Filter {filter_name!r} is not available in the vendored jaxsedfit filter registry.")

    path = _package_resource_path(relpath)
    data = np.loadtxt(path, comments="#")
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Vendored filter file {path} does not contain two-column transmission data.")

    wave = np.array(data[:, 0], dtype=float)
    trans = np.array(data[:, 1], dtype=float)
    if _load_filter_type(path) == "photon":
        trans *= wave
    return normalize_filter_curve(FilterCurve(name=str(filter_name), wave=wave, transmission=trans), name=str(filter_name))


def load_filter_curves(filter_names: Sequence[str]) -> list[FilterCurve]:
    """Load multiple packaged jaxsedfit filter curves in order.

    Parameters
    ----------
    filter_names : Sequence[str]
        Filter names or aliases to load.
    """
    return [load_filter_curve(name) for name in filter_names]


def _load_filter_type(path: Path) -> str:
    """Read the # photon / # energy header line from a .dat filter file.

    Parameters
    ----------
    path : pathlib.Path
        Path to a vendored ``.dat`` filter file.
    """
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                stripped = line.lstrip("#").strip()
                if stripped in ("energy", "photon"):
                    return stripped
    return "energy"
