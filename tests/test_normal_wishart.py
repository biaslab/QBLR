import pytest
import jax
import jax.numpy as jnp
from jax import random, grad

from gstmm.vi.vi_distributions.normal_wishart import NormalWishartDistribution


# -----------------------------------------------------------------------------
# Helpers – natural‑parameter mapping and log‑partition -------------------------
# -----------------------------------------------------------------------------

def _standard_to_natural(mu, Psi, kappa, nu):
    """Return concatenated η = (η1, vec(η2), η3, η4) following the same order
    as the Julia reference implementation.

        η₁ = κ μ                       (ℝᵈ)
        η₂ = -(1/2)(Ψ⁻¹ + κ μ μᵀ)      (ℝ^{d×d})
        η₃ = -κ / 2                    (ℝ)
        η₄ = (ν - d) / 2              (ℝ)
    """
    d = mu.shape[0]
    eta1 = kappa * mu
    eta2 = -0.5 * (jnp.linalg.inv(Psi) + kappa * jnp.outer(mu, mu))
    eta3 = -0.5 * kappa
    eta4 = 0.5 * (nu - d)
    return jnp.concatenate([eta1, eta2.reshape(-1), jnp.array([eta3, eta4])])


def _log_Z(eta):
    """Log‑partition for the Normal–Wishart exponential family in natural coords.
    Matches getlogpartition(NaturalParametersSpace, MvNormalWishart) from Julia.
    """
    # unpack
    d = int((-1 + jnp.sqrt(1 - 4 * (2 - eta.shape[0]))) // 2)
    eta1 = eta[:d]
    eta2 = eta[d:d + d * d].reshape((d, d))
    eta3 = eta[d * d + d]
    eta4 = eta[d * d + d + 1]

    term1 = -0.5 * d * jnp.log(-2.0 * eta3)
    Sigma_inv = -2.0 * eta2 + 0.5 * jnp.outer(eta1, eta1) / eta3
    term2 = -0.5 * (d + 2 * eta4) * jnp.linalg.slogdet(Sigma_inv)[1]
    term3 = 0.5 * d * (d + 2 * eta4) * jnp.log(2.0)
    term4 = jax.scipy.special.logmvgamma(d, 0.5 * (d + 2 * eta4))
    return term1 + term2 + term3 + term4 + 0.5 * d * jnp.log(2 * jnp.pi)


# -----------------------------------------------------------------------------
# Test itself ------------------------------------------------------------------
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("dim,samples", [(3, 5000), (4, 8000)])
def test_sufficient_statistics_match_grad(dim, samples):
    key = random.PRNGKey(12345)
    key, sub = random.split(key)

    mu = random.normal(sub, (dim,))
    key, sub = random.split(key)
    # create random positive‑definite scale matrix Psi
    A = random.normal(sub, (dim, dim))
    Psi = jnp.eye(dim) + A @ A.T  # ensure PD
    kappa = 1.5 + random.uniform(key, ())
    key, sub = random.split(key)
    nu = dim + 1.0 + random.uniform(sub, ()) * 5.0  # > d

    dist = NormalWishartDistribution(dim, mu0=mu, Psi0=Psi, kappa0=kappa, nu0=nu)

    # ---- analytic expectation via gradient ---------------------------------
    eta = _standard_to_natural(mu, Psi, kappa, nu)
    grad_logZ = grad(_log_Z)(eta)

    # ---- Monte‑Carlo estimate ---------------------------------------------
    T_accum = jnp.zeros_like(grad_logZ)
    for i in range(samples):
        key, sub = random.split(key)
        mu_s, Lambda_s = dist.sample(key=sub)
        # sufficient statistics
        T1 = Lambda_s @ mu_s                           # ℝᵈ
        T2 = Lambda_s                                  # d×d
        T3 = mu_s @ (Lambda_s @ mu_s)                  # scalar
        T4 = jnp.linalg.slogdet(Lambda_s)[1]           # scalar
        vec_T = jnp.concatenate([T1, T2.reshape(-1), jnp.array([T3, T4])])
        T_accum += vec_T

    T_mean = T_accum / samples

    # ---- compare -----------------------------------------------------------
    max_abs_err = jnp.max(jnp.abs(T_mean - grad_logZ))
    # expect ≈ O(1/√samples); use 5 / sqrt(samples) as loose bound
    tol = 5.0 / jnp.sqrt(samples)
    assert max_abs_err < tol, f"max |Δ| = {max_abs_err}, tol = {tol}"
