import pytest
import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.special import digamma
import numpy as np

from gstmm.vi.vi_distributions.normal_wishart import NormalWishartDistribution


def normal_wishart_sufficient_expectations(mu, Psi, kappa, nu):
    """Return E_q[T(z,Λ)] as a *flattened* vector matching the order
    (Λ μ,  vec(Λ),  μ^T Λ μ,  log|Λ|)."""
    d = mu.shape[0]

    # E[Λ] and E[Λ μ]
    E_Lambda = nu * Psi                 # (d,d)
    E_Lambda_mu = E_Lambda @ mu         # (d,)

    # E[μ^T Λ μ]  = μ^T E[Λ] μ + d/κ
    E_quad = mu @ (E_Lambda @ mu) + d / kappa

    # E[log |Λ|]  for Wishart(ν, Ψ)
    # Note: For a Wishart(ν, Ψ), E[log|Λ|] = Σᵢ digamma((ν+1-i)/2) + d*log(2) + log|Ψ|
    E_logdet = jnp.sum(digamma((nu + 1 - jnp.arange(1, d + 1)) / 2.0)) + d * jnp.log(2.0) + jnp.linalg.slogdet(Psi)[1]

    # flatten
    return jnp.concatenate([
        E_Lambda_mu,
        E_Lambda.reshape(-1),
        jnp.array([E_quad, E_logdet])
    ])

@pytest.mark.parametrize("dim,samples", [(3, 6000), (4, 10000)])
def test_sufficient_statistics_match_closed_form(dim, samples):
    key = random.PRNGKey(9876 + dim)

    # random but tame parameters ------------------------------------------------
    mu = random.normal(key, (dim,))
    key, sub = random.split(key)
    A = random.normal(sub, (dim, dim))
    Psi = jnp.eye(dim) + A @ A.T           # PD scale
    key, sub = random.split(key)
    kappa = 1.0 + random.uniform(sub, ()) * 3.0
    key, sub = random.split(key)
    nu = dim + 1.0 + random.uniform(sub, ()) * 6.0

    # analytic expectations -----------------------------------------------------
    theta_exp = normal_wishart_sufficient_expectations(mu, Psi, kappa, nu)

    # Monte‑Carlo ---------------------------------------------------------------
    dist = NormalWishartDistribution(dim, mu0=mu, Psi0=Psi, kappa0=kappa, nu0=nu)
    T_mc = jnp.zeros_like(theta_exp)
    
    # Lists to collect individual statistics
    t1_samples = []
    t2_samples = []
    t3_samples = [] 
    t4_samples = []
    
    for _ in range(samples):
        key, sub = random.split(key)
        mu_s, Lambda_s = dist.sample(key=sub)  # Now returns (1, dim) and (1, dim, dim)
        
        # Extract the first sample
        mu_s = mu_s[0]       # Extract (dim,) from (1, dim)
        Lambda_s = Lambda_s[0]  # Extract (dim, dim) from (1, dim, dim)
        
        t1 = Lambda_s @ mu_s
        t2 = Lambda_s
        t3 = mu_s @ (Lambda_s @ mu_s)
        t4 = jnp.linalg.slogdet(Lambda_s)[1]
        
        t1_samples.append(t1)
        t2_samples.append(t2)
        t3_samples.append(t3)
        t4_samples.append(t4)
        
        T_mc += jnp.concatenate([t1, t2.reshape(-1), jnp.array([t3, t4])])
    
    T_mc /= samples
    
    # Split the expectations and MC estimates for better diagnostics
    d = mu.shape[0]
    theta1_exp = theta_exp[:d]
    theta2_exp = theta_exp[d:d+d*d].reshape(d, d)
    theta3_exp = theta_exp[d+d*d]
    theta4_exp = theta_exp[d+d*d+1]
    
    theta1_mc = T_mc[:d]
    theta2_mc = T_mc[d:d+d*d].reshape(d, d)
    theta3_mc = T_mc[d+d*d]
    theta4_mc = T_mc[d+d*d+1]
    
    # Calculate errors for each statistic
    err1 = jnp.max(jnp.abs(theta1_exp - theta1_mc))
    err2 = jnp.max(jnp.abs(theta2_exp - theta2_mc))
    err3 = jnp.abs(theta3_exp - theta3_mc)
    err4 = jnp.abs(theta4_exp - theta4_mc)
    
    # Print diagnostic information
    print(f"\nDiagnostic information for dim={dim}, samples={samples}:")
    print(f"E[Λz] error: {err1:.4e}")
    print(f"E[Λ] error: {err2:.4e}")
    print(f"E[z^TΛz] error: {err3:.4e}")
    print(f"E[log|Λ|] error: {err4:.4e}")
    
    # Also show the theoretical vs MC values
    print(f"\nTheoretical vs MC for E[Λz]:")
    print(f"Theory: {theta1_exp}")
    print(f"MC: {theta1_mc}")
    
    print(f"\nTheoretical vs MC for E[z^TΛz]:")
    print(f"Theory: {theta3_exp}")
    print(f"MC: {theta3_mc}")
    
    print(f"\nTheoretical vs MC for E[log|Λ|]:")
    print(f"Theory: {theta4_exp}")
    print(f"MC: {theta4_mc}")
    
    # Overall error check
    max_err = jnp.max(jnp.abs(T_mc - theta_exp))
    print(f"\nMax error across all statistics: {max_err:.4e}")
    
    # law of large numbers ⇒ error ≈ σ / √S ; use c/√S with c≈90 as loose bound
    # tight bound could be obtain from fisher information matrix
    tol = 90.0 / jnp.sqrt(samples)
    assert max_err < tol, f"max |Δ|={max_err:.3e}  tol={tol:.3e}"

@pytest.mark.parametrize("n_samples", [1, 5, 10])
def test_sample_always_returns_leading_axis(n_samples):
    """Test that sample method always returns tensors with a leading sample axis."""
    # Initialize with some values
    dim = 3
    dist = NormalWishartDistribution(dim=dim, seed=42)
    
    # Sample with different n_samples values
    key = random.PRNGKey(42)
    z_samples, Lambda_samples = dist.sample(n_samples=n_samples, key=key)
    
    # Check shapes
    assert z_samples.shape[0] == n_samples, f"z_samples shape should be ({n_samples}, {dim}), got {z_samples.shape}"
    assert z_samples.ndim == 2, f"z_samples should be 2-dimensional, got {z_samples.ndim}"
    assert z_samples.shape[1] == dim, f"z_samples shape should be ({n_samples}, {dim}), got {z_samples.shape}"
    
    assert Lambda_samples.shape[0] == n_samples, f"Lambda_samples shape should be ({n_samples}, {dim}, {dim}), got {Lambda_samples.shape}"
    assert Lambda_samples.ndim == 3, f"Lambda_samples should be 3-dimensional, got {Lambda_samples.ndim}"
    assert Lambda_samples.shape[1:] == (dim, dim), f"Lambda_samples shape should be ({n_samples}, {dim}, {dim}), got {Lambda_samples.shape}"

def test_natural_standard_parameter_conversion():
    """Test that natural_to_standard_parameters and standard_to_natural_parameters are inverses."""
    # Initialize with some values
    dim = 3
    dist = NormalWishartDistribution(dim=dim, seed=42)
    
    # Set some test parameters
    mu = jnp.array([1.0, -0.5, 2.0])
    Psi = jnp.array([
        [2.0, 0.5, 0.3],
        [0.5, 3.0, 0.2],
        [0.3, 0.2, 1.5]
    ])
    kappa = 2.0
    nu = 10.0
    
    # Convert to natural parameters
    theta1, theta2, theta3, theta4 = dist.standard_to_natural_parameters(mu, Psi, kappa, nu)
    
    # Convert back to standard parameters
    mu_restored, Psi_restored, kappa_restored, nu_restored = dist.natural_to_standard_parameters(
        theta1, theta2, theta3, theta4
    )
    
    # Check if the original and restored parameters are close
    assert jnp.allclose(mu, mu_restored, rtol=1e-5), f"mu mismatch: {mu} vs {mu_restored}"
    assert jnp.allclose(Psi, Psi_restored, rtol=1e-5), f"Psi mismatch: {Psi} vs {Psi_restored}"
    assert jnp.isclose(kappa, kappa_restored, rtol=1e-5), f"kappa mismatch: {kappa} vs {kappa_restored}"
    assert jnp.isclose(nu, nu_restored, rtol=1e-5), f"nu mismatch: {nu} vs {nu_restored}"
    
    # Now test the other direction
    # Start with some natural parameters
    theta1 = jnp.array([3.0, -1.0, 4.0])
    theta2 = jnp.array([
        [-2.0, 0.5, 0.1],
        [0.5, -1.5, 0.2],
        [0.1, 0.2, -2.5]
    ])
    theta3 = -5.0
    theta4 = 3.5
    
    # Convert to standard parameters
    mu, Psi, kappa, nu = dist.natural_to_standard_parameters(theta1, theta2, theta3, theta4)
    
    # Convert back to natural parameters
    theta1_restored, theta2_restored, theta3_restored, theta4_restored = dist.standard_to_natural_parameters(
        mu, Psi, kappa, nu
    )
    
    # Check if the original and restored parameters are close
    assert jnp.allclose(theta1, theta1_restored, rtol=1e-5), f"theta1 mismatch: {theta1} vs {theta1_restored}"
    assert jnp.allclose(theta2, theta2_restored, rtol=1e-5), f"theta2 mismatch: {theta2} vs {theta2_restored}"
    assert jnp.isclose(theta3, theta3_restored, rtol=1e-5), f"theta3 mismatch: {theta3} vs {theta3_restored}"
    assert jnp.isclose(theta4, theta4_restored, rtol=1e-5), f"theta4 mismatch: {theta4} vs {theta4_restored}"

def test_marginal_mean_std():
    """Test that marginal_mean_std returns correct values and shapes."""
    # Initialize with some values
    dim = 3
    seed = 42
    mu0 = jnp.array([1.0, -0.5, 2.0])
    A = jnp.array([
        [2.0, 0.5, 0.3],
        [0.5, 3.0, 0.2],
        [0.3, 0.2, 1.5]
    ])
    Psi0 = A @ A.T  # Ensure positive definite
    kappa0 = 2.0
    nu0 = 10.0
    
    dist = NormalWishartDistribution(dim=dim, mu0=mu0, Psi0=Psi0, kappa0=kappa0, nu0=nu0, seed=seed)
    
    # Get marginal mean and std
    mean, std = dist.marginal_mean_std()
    
    # Check shapes
    assert mean.shape == (dim,), f"mean shape should be ({dim},), got {mean.shape}"
    assert std.shape == (dim,), f"std shape should be ({dim},), got {std.shape}"
    
    # Check mean value
    assert jnp.allclose(mean, mu0), f"mean should be {mu0}, got {mean}"
    
    # Check std calculation - compare with manual calculation
    df = nu0 - dim + 1
    scale_matrix = (Psi0 * (kappa0 + 1)) / (kappa0 * df)
    variance_factor = df / (df - 2)  # Since df = 10-3+1 = 8 > 2
    expected_std = jnp.sqrt(jnp.diag(scale_matrix) * variance_factor)
    
    assert jnp.allclose(std, expected_std, rtol=1e-5), f"std should be {expected_std}, got {std}"
    
    # Also check Monte Carlo values
    n_samples = 5000
    key = random.PRNGKey(seed)
    
    # Sample weights
    z_samples, _ = dist.sample(n_samples=n_samples, key=key)
    
    # Compute empirical mean and std
    empirical_mean = jnp.mean(z_samples, axis=0)
    empirical_std = jnp.std(z_samples, axis=0)
    
    # The empirical mean should be close to theoretical mean, up to sampling error
    assert jnp.allclose(empirical_mean, mean, rtol=0.1), f"MC mean {empirical_mean} differs from theoretical {mean}"
    
    # The empirical std should be close to theoretical std, up to sampling error
    assert jnp.allclose(empirical_std, std, rtol=0.15), f"MC std {empirical_std} differs from theoretical {std}"
