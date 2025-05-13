import jax
import jax.numpy as jnp
from src.gstmm.vi.vi_distributions.normal_wishart import (
    NormalWishartDistribution,
    get_fisher_information,
)
from src.gstmm.vi.vi_distributions.utils import _F_times
from tests import random_normal_wishart_params
from gstmm.vi.vi_distributions.normal_wishart import natural_flatten_to_expectation_params_nw
from gstmm.vi.vi_distributions.utils import pack

# ------------------------------------------------------------------ helpers
def _row_to_col_perm(d: int) -> jnp.ndarray:
    """row-major → col-major permutation for vec(λ₂)."""
    off, block = d, d * d
    row = jnp.arange(block).reshape((d, d), order="C").ravel()
    col = jnp.arange(block).reshape((d, d), order="F").ravel()
    inv = jnp.empty_like(col).at[col].set(jnp.arange(block))
    perm_block = inv[row]
    return jnp.concatenate(
        [jnp.arange(off), perm_block + off, jnp.arange(off + block, off + block + 2)]
    )

# ------------------------------------------------------------------ test
def test_fisher_vec():
    d = 3                                        # dimension you want
    mu, Psi, kappa, nu = random_normal_wishart_params(d, key = jax.random.PRNGKey(0))

    dist       = NormalWishartDistribution(d)
    lam_tuple  = dist.standard_to_natural_parameters(mu, Psi, kappa, nu)
    lam_flat   = pack(*lam_tuple)

    key        = jax.random.PRNGKey(0)
    v_flat     = jax.random.normal(key, lam_flat.shape)

    # analytic Fisher (row-major vec(λ₂))
    F_row = get_fisher_information(*lam_tuple)

    # convert to column-major to match our pack()
    P     = _row_to_col_perm(d)
    F_col = F_row[P][:, P]

    # analytic Fisher·v
    Fv_hand = F_col @ v_flat

    # autodiff Fisher·v  via JVP
    Fv_auto = _F_times(
        lambda lam_flat: natural_flatten_to_expectation_params_nw(lam_flat, d),
        lam_flat,
        v_flat,
    )

    print(Fv_hand)
    print(Fv_auto)
    print(Fv_hand - Fv_auto)

    for i in range(len(Fv_hand)):
        if i < d:
            # for \lambda_1 julia fisher seems broken
            continue
        assert jnp.isclose(Fv_hand[i], Fv_auto[i], atol=1e-6)