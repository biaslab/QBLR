# ---------------------------------------------------------------------
# tests/test_projection_normal_wishart.py
# ---------------------------------------------------------------------
import pytest
import jax
import jax.numpy as jnp
from jax import random

from gstmm.vi.vi_distributions.normal_wishart import NormalWishartDistribution


def _vertical(l1, l2, l3):
    v1, v2, v3 = l1, -l2, l3
    n = jnp.sqrt(jnp.dot(v1, v1) + jnp.sum(v2 * v2) + v3**2)
    return v1 / n, v2 / n, v3 / n, 0.0


def _ip(a1, a2, a3, a4, b1, b2, b3, b4):
    return jnp.dot(a1, b1) + jnp.sum(a2 * b2) + a3 * b3 + a4 * b4


@pytest.mark.parametrize("dim", [3, 5, 7])
def test_projection_on_horizontal_space(dim):
    key = random.PRNGKey(9052025)
    key, *sub = random.split(key, 5)

    mu  = random.normal(sub[0], (dim,))
    A   = random.normal(sub[1], (dim, dim))
    Psi = jnp.eye(dim) + A @ A.T
    kappa = 0.5 + random.uniform(sub[2])
    nu    = dim + 1.0 + random.uniform(sub[3])

    nw = NormalWishartDistribution(dim,
                                   mu0=mu, Psi0=Psi,
                                   kappa0=kappa, nu0=nu)

    lam1, lam2, lam3, lam4 = nw.standard_to_natural_parameters(mu, Psi, kappa, nu)
    v1, v2, v3, v4 = _vertical(lam1, lam2, lam3)

    # vertical vector must project to zero
    alpha = 0.123
    g1, g2, g3, g4 = alpha * v1, alpha * v2, alpha * v3, 0.0
    h1, h2, h3, h4 = nw.projection_on_horizontal_space(g1, g2, g3, g4)

    tol = 5e-7        # ~0.4 · eps_f32

    assert jnp.allclose(h1, 0.0, atol=tol)
    assert jnp.allclose(h2, 0.0, atol=tol)
    assert jnp.allclose(h3, 0.0, atol=tol)
    assert jnp.allclose(h4, 0.0, atol=tol)

    # generic vector → result orthogonal & idempotent
    key, subkey = random.split(key)
    g1 = random.normal(subkey, lam1.shape)
    key, subkey = random.split(key)
    g2 = random.normal(subkey, lam2.shape)
    g2 = 0.5 * (g2 + g2.T)
    key, subkey = random.split(key)
    g3 = random.normal(subkey)
    g4 = random.normal(subkey)

    h1, h2, h3, h4 = nw.projection_on_horizontal_space(g1, g2, g3, g4)
    assert jnp.allclose(_ip(h1, h2, h3, h4, v1, v2, v3, v4), 0.0, atol=tol)

    h1b, h2b, h3b, h4b = nw.projection_on_horizontal_space(h1, h2, h3, h4)
    assert jnp.allclose(h1b, h1, atol=tol)
    assert jnp.allclose(h2b, h2, atol=tol)
    assert jnp.allclose(h3b, h3, atol=tol)
    assert jnp.allclose(h4b, h4, atol=tol)
