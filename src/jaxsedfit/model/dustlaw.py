"""Continuous extension of the default reddening prior down to zero."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from numpyro.distributions import constraints

from .constants import GRAHSP_EBV_MIN, GRAHSP_EBV_MAX

_BREAK = np.log(GRAHSP_EBV_MIN)


class DustQuantile:
    """Normal quantile coordinates for the continuous piecewise dust density."""

    def __init__(self, norm):
        self.norm = norm

    def __call__(self, x):
        log_u = jax.scipy.special.log_ndtr(x) + np.log(self.norm)
        return _BREAK + jnp.where(log_u < 0, log_u, jnp.expm1(log_u))

    def inv(self, y):
        t = y - _BREAK
        p = jnp.where(t < 0, jnp.exp(t), 1 + t) / self.norm
        return jax.scipy.special.ndtri(p)

    def log_abs_det_jacobian(self, x, y):
        return (-0.5 * (x*x + np.log(2*np.pi))
                - jnp.minimum(y - _BREAK, 0.) + np.log(self.norm))


class ExtendedLogEBV(dist.Distribution):
    """Log E(B-V) with constant linear density below the usual lower bound.

    Above the break the linear density falls as 1/E. In log coordinates
    the Jacobian produces an exponential lower tail with mass 1/self.norm.
    """

    arg_constraints = {}
    pytree_aux_fields = ("upper", "norm")

    def __init__(self, max_ebv=GRAHSP_EBV_MAX):
        if not np.isfinite(max_ebv) or max_ebv <= GRAHSP_EBV_MIN:
            raise ValueError("extended_dust_max must be finite and above the break")
        self.upper = float(np.log(max_ebv))
        self.norm = float(1 + self.upper - _BREAK)
        super().__init__()

    @property
    def support(self):
        return constraints.less_than(self.upper)

    def laplace_transform(self):
        """Avoid a cusp at the dust break in the Laplace prior potential."""
        return DustQuantile(self.norm)

    def sample(self, key, sample_shape=()):
        # Avoid evaluating log(0) even for a zero-valued uniform draw.
        u = jax.random.uniform(key, shape=sample_shape)
        u = jnp.maximum(u, jnp.finfo(u.dtype).tiny) * self.norm
        return _BREAK + jnp.where(u < 1, jnp.log(u), u - 1)

    def log_prob(self, value):
        log_density = jnp.minimum(value - _BREAK, 0.0) - np.log(self.norm)
        return jnp.where(value < self.upper, log_density, -jnp.inf)


class LogHalfStudentT4(dist.Distribution):
    """Distribution of ln E for E ~ half Student-t(4, scale) truncated to (0, 3).

    For y = E / hypot(E, 2 scale), the half-t CDF is (3 y - y**3) / 2.
    Its analytic inverse avoids numerical quantile solves inside JAX.
    """

    arg_constraints = {}
    pytree_aux_fields = ("scale", "mass")
    support = constraints.less_than(float(np.log(3.0)))

    def __init__(self, scale):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("disk_ebv_half_t_scale must be finite and positive")
        self.scale = float(scale)
        y = 3.0 / np.hypot(3.0, 2 * self.scale)
        self.mass = float(0.5 * y * (3.0 - y**2))
        super().__init__()

    def sample(self, key, sample_shape=()):
        u = jax.random.uniform(key, sample_shape)
        u = jnp.maximum(u, jnp.finfo(u.dtype).tiny) * self.mass
        y = 2 * jnp.sin(jnp.arcsin(u) / 3)
        return np.log(2 * self.scale) + jnp.log(y) - 0.5 * jnp.log1p(-y**2)

    def log_prob(self, value):
        # The density is per unit log E, including the +log E Jacobian.
        log_ratio = value - np.log(2 * self.scale)
        lp = value + np.log(0.75 / (self.scale * self.mass)) - 2.5 * jax.nn.softplus(2 * log_ratio)
        return jnp.where(value < np.log(3.0), lp, -jnp.inf)
