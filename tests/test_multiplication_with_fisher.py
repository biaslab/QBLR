import jax, jax.numpy as jnp

from src.gstmm.vi.vi_distributions.normal_wishart import NormalWishartDistribution, get_fisher_information, mvdigamma
from src.gstmm.vi.vi_distributions.utils import _F_times
from tests import random_normal_wishart_params

TEST_DIM = 3

# --------------------------------------------------------------------
# utilities just for the test file
# --------------------------------------------------------------------
def pack(lam1, lam2, lam3, lam4):
    """
    Concatenate (λ₁, vec(λ₂), λ₃, λ₄) → 1-D array.
      lam1 : shape (d,)
      lam2 : shape (d,d)   (symmetric but we take the full ravel)
      lam3 : scalar
      lam4 : scalar
    """
    return jnp.concatenate((
        lam1.ravel(),
        lam2.ravel(order='F'),
        jnp.asarray([lam3, lam4])
    ))


def unpack(lam_flat):
    """
    Inverse of `pack` given we know d.
    Returns tuple (λ₁, λ₂, λ₃, λ₄).
    """
    # `d` is the global dimension used in the test
    d = TEST_DIM           # set below
    idx1 = d
    idx2 = d + d * d
    lam1 = lam_flat[:idx1].reshape((d,))
    lam2 = lam_flat[idx1:idx2].reshape((d, d), order='F')
    lam3 = lam_flat[idx2]
    lam4 = lam_flat[idx2 + 1]
    return lam1, lam2, lam3, lam4

# --- λ → θ closed-form ------------------------------------
def normal_wishart_natural_to_standard(l1, l2, l3, l4):
    d = l1.shape[0]
    mu   = -(0.5) * l1 / l3
    Psi  = jnp.linalg.inv(-2 * l2 + jnp.outer(l1, l1) / (2 * l3))
    kappa = -2 * l3
    nu    = d + 2 * l4
    return mu, Psi, kappa, nu

def theta_func_normal_wishart(lam_flat):
    """
    θ(λ) = ∇_λ A(λ) for Normal–Wishart, returned in the SAME flat layout
    as `lam_flat`.
    """
    # --------- unpack λ = (λ1,λ2,λ3,λ4) -------------
    lam1, lam2, lam3, lam4 = unpack(lam_flat)  # λ2 is (d,d) symm

    # --------- λ → standard parameters --------------
    mu, Psi, kappa, nu = normal_wishart_natural_to_standard(
        lam1, lam2, lam3, lam4
    )                                             # helpers you posted

    d  = mu.shape[0]

    # --------- closed-form expectation parameters (Eq. 29) ----------
    theta1 = nu * Psi @ mu                                    # (d,)
    theta2 = nu * Psi                                         # (d,d) symm
    theta3 = nu * mu @ Psi @ mu + d / kappa                   # scalar
    theta4 = (jnp.linalg.slogdet(Psi)[1]                      # scalar
              + d * jnp.log(2.0)
              + mvdigamma(nu / 2.0, d))

    # --------- pack back to flat -------------------------------
    theta_flat = pack(theta1, theta2, theta3, theta4)
    return theta_flat

def test_fisher_vec():
    d = TEST_DIM
    mu, Psi, kappa, nu = random_normal_wishart_params(d)
    dist = NormalWishartDistribution(d)
    lam_tuple  = dist.standard_to_natural_parameters(mu, Psi, kappa, nu)  # your helper
    lam_flat   = pack(*lam_tuple)

    key        = jax.random.PRNGKey(42)
    v_flat     = jax.random.normal(key, lam_flat.shape)

    # analytic Fisher·v  (you provide fisher_vec)
    Fv_hand    = get_fisher_information(*lam_tuple) @ v_flat            # returns flat vec

    # autodiff Fisher·v
    Fv_auto    = _F_times(theta_func_normal_wishart, lam_flat, v_flat)

    # they must match to ~1e-6 relative
    err = jnp.linalg.norm(Fv_hand - Fv_auto) / jnp.linalg.norm(Fv_hand)
    assert err < 1e-6, f"relative error {err:.2e} too large"
