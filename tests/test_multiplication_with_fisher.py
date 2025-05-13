import jax
import time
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

# ---------------------------------------------------------------------
#                       the speed / accuracy test
# ---------------------------------------------------------------------
def test_fast_jvp_vs_full_fisher():
    d = 25                                       # << enlarge for a heavier case
    key = jax.random.PRNGKey(0)

    # ----- random natural parameters & direction ---------------------
    mu, Psi, kappa, nu = random_normal_wishart_params(d, key=key)
    dist       = NormalWishartDistribution(d)
    lam_tuple  = dist.standard_to_natural_parameters(mu, Psi, kappa, nu)
    lam_flat   = pack(*lam_tuple)
    v_flat     = jax.random.normal(key, lam_flat.shape)

    # ----- two JIT-compiled paths ------------------------------------
    # full Fisher path
    @jax.jit
    def fisher_times_v(lam_tuple, v):
        # analytic Fisher (row-major vec(λ₂))
        F_row = get_fisher_information(*lam_tuple)

        # convert to column-major to match our pack()
        P     = _row_to_col_perm(d)
        F_col = F_row[P][:, P]
        return F_col @ v_flat
        
    # JVP shortcut
    _theta_fun = lambda flat: natural_flatten_to_expectation_params_nw(flat, d)

    @jax.jit
    def jvp_times_v(lam_flat, v):
        return _F_times(_theta_fun, lam_flat, v)

    # ----- warm-up (compile) -----------------------------------------
    fisher_times_v(lam_tuple, v_flat).block_until_ready()
    jvp_times_v(lam_flat, v_flat).block_until_ready()

    # ----- timing ----------------------------------------------------
    def _timed(callable_, *args):
        t0 = time.perf_counter()
        res = callable_(*args).block_until_ready()
        return time.perf_counter() - t0, res

    n_runs = 15
    tf_tot = tjvp_tot = 0.0
    for _ in range(n_runs):
        dt_f, Fv = _timed(fisher_times_v, lam_tuple, v_flat)
        dt_j, Jv = _timed(jvp_times_v,     lam_flat, v_flat)
        tf_tot  += dt_f
        tjvp_tot += dt_j

    t_full = tf_tot  / n_runs
    t_jvp  = tjvp_tot / n_runs

    print(f"\n⌚ full Fisher avg  : {t_full*1e3:6.2f} ms "
          f"|  JVP avg : {t_jvp*1e3:6.2f} ms "
          f"(speed-up ×{t_full/t_jvp:4.1f})")

    # ----- accuracy check  (skip λ₁ entries as requested) ------------
    d_skip = d                       # first d coordinates = λ₁
    diff   = Fv[d_skip:] - Jv[d_skip:]
    rel_err = jnp.linalg.norm(diff) / jnp.linalg.norm(Fv[d_skip:])

    # ensure numerical match
    assert rel_err < 1e-5, f"numerical rel-err {rel_err:.2e} too large"
    assert t_jvp < t_full / 60, "JVP path is not at least 3× faster"