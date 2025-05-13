# tests/test_multiplication_with_fisher.py
import jax, jax.numpy as jnp
from src.gstmm.vi.vi_distributions.normal_wishart import (
    NormalWishartDistribution,
    get_fisher_information,
    mvdigamma,
)
from src.gstmm.vi.vi_distributions.utils import _F_times
from tests import random_normal_wishart_params

# ----------------------------------------------------------------------
# helpers that align the Julia-style Fisher to the `pack` layout
# ----------------------------------------------------------------------
def _row_to_col_perm(d: int) -> jnp.ndarray:
    """Permutation that converts row-major vec(λ₂) → column-major vec(λ₂)."""
    off, block = d, d * d
    row = jnp.arange(block).reshape((d, d), order="C").ravel()
    col = jnp.arange(block).reshape((d, d), order="F").ravel()
    inv = jnp.empty_like(col).at[col].set(jnp.arange(block))
    perm_block = inv[row]
    return jnp.concatenate(
        [jnp.arange(off), perm_block + off, jnp.arange(off + block, off + block + 2)]
    )


def _duplication_scale(d: int) -> jnp.ndarray:
    """
    diag(D₍d₎) – 1 on diag(λ₂), √2 on off-diag(λ₂), 1 elsewhere.
    Multiplying by this from left *and* right turns the Fisher
    w.r.t. unique entries into the Fisher w.r.t. the full vec(λ₂).
    """
    s = jnp.ones(d * d)
    for i in range(d):
        for j in range(d):
            if i != j:
                s = s.at[i + j * d].set(jnp.sqrt(2.0))
    return jnp.concatenate([jnp.ones(d), s, jnp.ones(2)])


# ----------------------------------------------------------------------
#   pack / unpack   (column-major vec(λ₂))
# ----------------------------------------------------------------------
TEST_DIM = 3


def pack(l1, l2, l3, l4):
    return jnp.concatenate([l1.ravel(), l2.ravel(order="F"), jnp.asarray([l3, l4])])


def unpack(flat):
    d = TEST_DIM
    l1 = flat[:d]
    l2 = flat[d : d + d * d].reshape((d, d), order="F")
    l3, l4 = flat[-2:]
    return l1, l2, l3, l4


# ----------------------------------------------------------------------
#   θ(λ) = ∇λ A(λ)   (closed form)
# ----------------------------------------------------------------------
def theta_func_normal_wishart(lam_flat):
    l1, l2, l3, l4 = unpack(lam_flat)
    d = l1.size
    mu = -(0.5) * l1 / l3
    Psi = jnp.linalg.inv(-2 * l2 + jnp.outer(l1, l1) / (2 * l3))
    kappa, nu = -2 * l3, d + 2 * l4
    t1 = nu * Psi @ mu
    t2 = nu * Psi
    t3 = nu * mu @ Psi @ mu + d / kappa
    t4 = jnp.linalg.slogdet(Psi)[1] + d * jnp.log(2.0) + mvdigamma(nu / 2.0, d)
    return pack(t1, t2, t3, t4)


# ----------------------------------------------------------------------
#                                TEST
# ----------------------------------------------------------------------
def test_fisher_vec():
    d = TEST_DIM
    mu, Psi, kappa, nu = random_normal_wishart_params(d)

    dist = NormalWishartDistribution(d)
    lam_tuple = dist.standard_to_natural_parameters(mu, Psi, kappa, nu)
    lam_flat = pack(*lam_tuple)

    key = jax.random.PRNGKey(42)
    v_flat = jax.random.normal(key, lam_flat.shape)

    # --- analytic Fisher from Julia formula (row-major, unique off-diag)
    F_row = get_fisher_information(*lam_tuple)

    # 1. row-major  →  column-major
    P = _row_to_col_perm(d)
    F_col = F_row[P][:, P]

    # 2. duplicate + rescale off-diagonals
    scale = _duplication_scale(d)
    F_col = (scale[:, None] * F_col) * scale  # D  F  D

    # --- compare analytic F·v with directional Hessian from JVP
    Fv_hand = F_col @ v_flat
    Fv_auto = _F_times(theta_func_normal_wishart, lam_flat, v_flat)

    print(Fv_hand / Fv_auto)

    rel_err = jnp.linalg.norm(Fv_hand - Fv_auto) / jnp.linalg.norm(Fv_hand)
    assert rel_err < 1e-6, f"relative error {rel_err:.2e} too large"
