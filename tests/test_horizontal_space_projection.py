# ------------------------------------------------------------------
# tests/test_projection_normal_wishart.py
# ------------------------------------------------------------------
import pytest
import jax.numpy as jnp
import jax.random as jr

from gstmm.vi.vi_distributions.normal_wishart import (
    NormalWishartDistribution,
    natural_flatten_to_expectation_params_nw,  # for _F_times
)
from gstmm.vi.vi_distributions.utils import pack, _F_times
from gstmm.vi.vi_distributions.utils import unpack

# ---------- helpers --------------------------------------------------
def _rand_sym(key, shape):
    A = jr.normal(key, shape)
    return 0.5 * (A + A.T)

def _lam_flat(nw, mu, Psi, kappa, nu):
    return pack(*nw.standard_to_natural_parameters(mu, Psi, kappa, nu))

def _vertical_vec(lam_flat):
    # (λ₁,  vec_F(λ₂),  λ₃,  0)
    return lam_flat.at[-1].set(0.0)

def _cosine_F(lam_flat, a_flat, b_flat, dim):
    """cosine angle w.r.t. Fisher metric ⟨·,·⟩_F."""
    Fa = _F_times(
        lambda lf: natural_flatten_to_expectation_params_nw(lf, dim),
        lam_flat, a_flat,
    )
    Fb = _F_times(
        lambda lf: natural_flatten_to_expectation_params_nw(lf, dim),
        lam_flat, b_flat,
    )
    num = a_flat @ Fb
    den = jnp.sqrt((a_flat @ Fa) * (b_flat @ Fb)) + 1e-12
    return num / den


# ---------- actual test -------------------------------------------
# ---------- test -----------------------------------------------------
@pytest.mark.parametrize("dim", [3, 5, 7])
def test_projection_on_horizontal_space(dim):
    key = jr.PRNGKey(9052025)
    key, *sub = jr.split(key, 6)

    mu   = jr.normal(sub[0], (dim,))
    A    = jr.normal(sub[1], (dim, dim))
    Psi  = jnp.eye(dim) + A @ A.T
    kappa = 0.5 + jr.uniform(sub[2])
    nu    = dim + 1.0 + jr.uniform(sub[3])

    nw = NormalWishartDistribution(dim, mu0=mu, Psi0=Psi,
                                   kappa0=kappa, nu0=nu)

    lam_flat = _lam_flat(nw, mu, Psi, kappa, nu)
    vert     = _vertical_vec(lam_flat)

    # ---------------------------------------------------------------
    # 1. vertical vector is annihilated
    # ---------------------------------------------------------------
    gv1, gv2, gv3, gv4 = unpack(0.123 * vert, dim)
    hv1, hv2, hv3, hv4 = nw.projection_on_horizontal_space(gv1, gv2, gv3, gv4)
    h_vert = pack(hv1, hv2, hv3, hv4)
    assert jnp.allclose(h_vert, 0.0, atol=1e-6)

    # ---------------------------------------------------------------
    # 2. generic vector → horizontal   (cos_F ≈ 0)
    # ---------------------------------------------------------------
    key, *sub = jr.split(key, 5)
    g1 = jr.normal(sub[0], (dim,))
    g2 = _rand_sym(sub[1], (dim, dim))
    g3 = jr.normal(sub[2], ())
    g4 = jr.normal(sub[3], ())
    h1, h2, h3, h4 = nw.projection_on_horizontal_space(g1, g2, g3, g4)
    h_flat = pack(h1, h2, h3, h4)

    cos_F = _cosine_F(lam_flat, h_flat, vert, dim)
    # float32 round-off → expect |cos_F| ≲ 3·ε ≈ 3.6e-7
    assert jnp.abs(cos_F) < 1e-5           # plenty of margin

    # ---------------------------------------------------------------
    # 3. idempotence  P(P(g)) = P(g)
    # ---------------------------------------------------------------
    h2a, h2b = 0.5*(h2+h2.T), h2          # keep symmetry
    h1b, h2b, h3b, h4b = nw.projection_on_horizontal_space(h1, h2a, h3, h4)
    assert jnp.allclose(h1b, h1, atol=1e-2)
    assert jnp.allclose(h2b, h2a, atol=1e-2)
    assert jnp.allclose(h3b, h3, atol=1e-2)
    assert jnp.allclose(h4b, h4, atol=1e-2)
