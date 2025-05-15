import jax.numpy as jnp
from jax import random
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import pytest

from gstmm.vi.vi_distributions.normal_wishart import NormalWishartDistribution


@pytest.mark.parametrize("dim", [2, 3, 4])
def test_normal_wishart_student_t_equivalence(dim):
    """
    If (μ, ν) are fixed and κ Ψ = constant, marginalising the
    Normal–Wishart (μ, Ψ, κ, ν) over Λ yields the **same**
    multivariate Student‑t distribution for every κ.

    We check:
        • sample mean  ≈ μ
        • sample cov   ≈ theoretical cov (κ‑independent)
        • empirical distribution identical across κ (KS test)
    """
    # ------------------------------------------------------------------ #
    # set‑up                                                             #
    # ------------------------------------------------------------------ #
    num_samples = 100_000
    key         = random.PRNGKey(12345)

    mu = jnp.linspace(1.0, -0.5, dim)            # fixed location
    nu = dim + 5.0                               # > d + 1
    df = nu - dim + 1                            # Student‑t d.o.f.

    # choose **one** positive‑definite matrix  S = κ Ψ  (the constant product)
    A = random.normal(key, (dim, dim))
    S = jnp.eye(dim) + 0.1 * (A @ A.T)           # (d,d)  PD

    kappas = jnp.array([1.0, 2.0, 0.5, 5.0])     # four κ values
    K      = kappas.size

    # Ψ_i chosen so that κ_i Ψ_i = S   (=> κ‑independent marginal)
    psis = S[None, :, :] / kappas[:, None, None]   # shape (K,d,d)

    # ------------------------------------------------------------------ #
    # sample once per κ                                                  #
    # ------------------------------------------------------------------ #
    dists = [
        NormalWishartDistribution(
            dim=dim,
            mu0=mu,
            Psi0=psis[i],
            kappa0=float(kappas[i]),
            nu0=nu,
            seed=0,
        )
        for i in range(K)
    ]

    sample_keys = random.split(key, K)

    z_batches = []
    for dist, k in zip(dists, sample_keys):
        z, _ = dist.sample(n_samples=num_samples, key=k)  # (S,d)
        z_batches.append(z)

    z_samples = jnp.stack(z_batches)                       # (K,S,d)

    # ------------------------------------------------------------------ #
    # sample statistics                                                  #
    # ------------------------------------------------------------------ #
    sample_means = z_samples.mean(axis=1)                  # (K,d)
    sample_covs  = jnp.stack([jnp.cov(z, rowvar=False) for z in z_samples])

    # theoretical Student‑t covariance  (independent of κ)
    Sigma = jnp.linalg.inv(S) / df                         # scale matrix
    cov_theory = Sigma * df / (df - 2)                     # cov = Σ·ν'/(ν'-2)

    # broadcast to compare with (K,d,d)
    covs_target = jnp.broadcast_to(cov_theory, sample_covs.shape)

    # ------------------------------------------------------------------ #
    # assertions                                                         #
    # ------------------------------------------------------------------ #
    assert jnp.allclose(sample_means, mu, rtol=0.005, atol=0.005)
    assert jnp.allclose(sample_covs,  covs_target, rtol=0.005, atol=0.005)

    # ---- KS tests -------------------------------------------------------
    alpha_global = 0.05
    n_comparisons = (K - 1) * dim          # 3 * d
    alpha_local = alpha_global / n_comparisons  # Bonferroni
    base = z_samples[0] - mu
    # shape (S, dim)
    for i in range(1, K):
        for d in range(dim):
            _, p = stats.ks_2samp(
                np.asarray(base[:, d]),
                np.asarray(z_samples[i][:, d] - mu[d]),
            )
            assert p > alpha_local, (
                f"KS‑test failed (p={p:.4f} ≤ {alpha_local:.4f}) "
                f"for κ={float(kappas[i])} dim={d}"
        )


def test_normal_wishart_scale_invariance_fixed_seed():
    dim          = 2
    n_samples    = 500
    init_seed    = 42
    sample_seed  = 43
    verbose      = False

    mu  = jnp.array([1.0, -0.5])
    nu  = dim + 5.0

    # --------------------------------------------------------------- #
    # κ Ψ = constant  (call it  S)                                    #
    # --------------------------------------------------------------- #
    base_key = random.PRNGKey(init_seed)
    A        = random.normal(base_key, (dim, dim))
    S        = jnp.eye(dim) + 0.1 * (A @ A.T)          # constant product

    kappas = jnp.array([1.0, 2.0, 0.5, 5.0])           # 4 κ values
    K      = kappas.size
    psis   = S[None, :, :] / kappas[:, None, None]     # Ψ_i = S / κ_i

    # --------------------------------------------------------------- #
    # build dists – identical internal seed, different κ,Ψ            #
    # --------------------------------------------------------------- #
    dists = [
        NormalWishartDistribution(dim=dim,
                                   mu0=mu,
                                   Psi0=psis[i],
                                   kappa0=float(kappas[i]),
                                   nu0=nu,
                                   seed=init_seed)     # same seed for all
        for i in range(K)
    ]

    # --------------------------------------------------------------- #
    # one *shared* sampling key reused for every κ                    #
    # --------------------------------------------------------------- #
    sample_key = random.PRNGKey(sample_seed)

    z_samples      = []
    lambda_samples = []

    for dist in dists:
        # re‑use the *same* key for each κ – gives “matched” randomness
        z, Λ = dist.sample(n_samples=n_samples, key=sample_key)
        z_samples.append(z)       # (S,d)
        lambda_samples.append(Λ)  # (S,d,d)

    z_samples      = jnp.stack(z_samples)       # (K,S,d)
    lambda_samples = jnp.stack(lambda_samples)  # (K,S,d,d)

    # --------------------------------------------------------------- #
    # 1.  Λ scaling check                                             #
    # --------------------------------------------------------------- #
    base_Λ   = lambda_samples[0]
    for i in range(1, K):
        scale = kappas[0] / kappas[i]
        rel   = jnp.abs(lambda_samples[i] - base_Λ * scale) / (base_Λ * scale)
        assert rel.mean() < 0.30, "Λ scaling deviates >30 %"

    # --------------------------------------------------------------- #
    # 2.  z‑marginals identical                                       #
    # --------------------------------------------------------------- #
    base_z = z_samples[0]
    for i in range(1, K):
        for j in range(n_samples):
            assert jnp.allclose(z_samples[i][j], base_z[j], rtol=1e-6, atol=1e-6)
    # --------------------------------------------------------------- #
    # 3.  quick scatter plot (first 100 points)                       #
    # --------------------------------------------------------------- #
    colours = ["blue", "red", "green", "orange"]
    markers = ["o", "x", "+", "s"]
    
    if verbose:
        plt.figure(figsize=(8, 7))
        for i, (κ, zs) in enumerate(zip(kappas, z_samples)):
            plt.scatter(zs[:100, 0], zs[:100, 1],
                        label=f"κ={κ}", c=colours[i], marker=markers[i],
                        s=40, alpha=0.6)

        plt.title("Normal‑Wishart, κΨ constant – fixed‑seed scatter")
        plt.xlabel("dim 0"); plt.ylabel("dim 1")
        plt.legend(); plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("fixed_seed_samples_comparison.png")
