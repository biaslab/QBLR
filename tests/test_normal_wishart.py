import pytest
import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.special import digamma

from gstmm.vi.vi_distributions.normal_wishart import NormalWishartDistribution, natural_flatten_to_expectation_params_nw
from tests import random_normal_wishart_params
from gstmm.vi.vi_distributions.utils import pack, unpack

def normal_wishart_sufficient_expectations(mu, Psi, kappa, nu):
    """Return E_q[T(z,Λ)] as a *flattened* vector matching the order
    (Λ μ,  vec(Λ),  μ^T Λ μ,  log|Λ|)."""
    d = mu.shape[0]

    # E[Λ] and E[Λ μ]
    E_Lambda = nu * Psi  # (d,d)
    E_Lambda_mu = E_Lambda @ mu  # (d,)

    # E[μ^T Λ μ]  = μ^T E[Λ] μ + d/κ
    E_quad = mu @ (E_Lambda @ mu) + d / kappa

    # E[log |Λ|]  for Wishart(ν, Ψ)
    # Note: For a Wishart(ν, Ψ), E[log|Λ|] = Σᵢ digamma((ν+1-i)/2) + d*log(2) + log|Ψ|
    E_logdet = (
        jnp.sum(digamma((nu + 1 - jnp.arange(1, d + 1)) / 2.0))
        + d * jnp.log(2.0)
        + jnp.linalg.slogdet(Psi)[1]
    )

    # flatten
    return jnp.concatenate(
        [E_Lambda_mu, E_Lambda.reshape(-1), jnp.array([E_quad, E_logdet])]
    )


@pytest.mark.parametrize("dim,samples", [(3, 8000), (4, 20_000)])
def test_sufficient_statistics_match_closed_form(dim, samples):
    key = random.PRNGKey(9876 + dim)

    mu, Psi, kappa, nu = random_normal_wishart_params(dim, key)

    # analytic expectations -----------------------------------------------------
    theta_exp = normal_wishart_sufficient_expectations(mu, Psi, kappa, nu)

    # Monte‑Carlo ---------------------------------------------------------------
    dist = NormalWishartDistribution(dim, mu0=mu, Psi0=Psi, kappa0=kappa, nu0=nu)

    # ----- Monte Carlo ---------------------------------------------------
    z_s, Λ_s = dist.sample(n_samples=samples, key=key)  # 1 compile, vectorised

    t1 = jnp.einsum("sij,sj->si", Λ_s, z_s)           # (S,d)
    t2 = Λ_s                                           # (S,d,d)
    t3 = jnp.einsum("si,sij,sj->s", z_s, Λ_s, z_s)     # (S,)
    t4 = jnp.linalg.slogdet(Λ_s)[1]                    # (S,)

    T_mc = jnp.concatenate(
        [
            t1.mean(0),
            t2.mean(0).reshape(-1),
            jnp.stack([t3.mean(), t4.mean()]),
        ]
    )

    # Split the expectations and MC estimates for better diagnostics
    d = mu.shape[0]
    theta1_exp = theta_exp[:d]
    theta2_exp = theta_exp[d : d + d * d].reshape(d, d)
    theta3_exp = theta_exp[d + d * d]
    theta4_exp = theta_exp[d + d * d + 1]

    theta1_mc = T_mc[:d]
    theta2_mc = T_mc[d : d + d * d].reshape(d, d)
    theta3_mc = T_mc[d + d * d]
    theta4_mc = T_mc[d + d * d + 1]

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
    print("\nTheoretical vs MC for E[Λz]:")
    print(f"Theory: {theta1_exp}")
    print(f"MC: {theta1_mc}")

    print("\nTheoretical vs MC for E[z^TΛz]:")
    print(f"Theory: {theta3_exp}")
    print(f"MC: {theta3_mc}")

    print("\nTheoretical vs MC for E[log|Λ|]:")
    print(f"Theory: {theta4_exp}")
    print(f"MC: {theta4_mc}")

    # Overall error check
    max_err = jnp.max(jnp.abs(T_mc - theta_exp))
    print(f"\nMax error across all statistics: {max_err:.4e}")

    # law of large numbers ⇒ error ≈ σ / √S ; use c/√S with c≈150 as loose bound
    # tight bound could be obtain from fisher information matrix
    tol = 150.0 / jnp.sqrt(samples)
    assert max_err < tol, f"max |Δ|={max_err:.3e}  tol={tol:.3e}"

    lam_tuple = dist.standard_to_natural_parameters(mu, Psi, kappa, nu)
    lam_flat = pack(*lam_tuple)
    theta_exp_implemented = natural_flatten_to_expectation_params_nw(lam_flat, dim)
    assert jnp.allclose(theta_exp_implemented, theta_exp, rtol=1e-4)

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
    assert (
        z_samples.shape[0] == n_samples
    ), f"z_samples shape should be ({n_samples}, {dim}), got {z_samples.shape}"
    assert (
        z_samples.ndim == 2
    ), f"z_samples should be 2-dimensional, got {z_samples.ndim}"
    assert (
        z_samples.shape[1] == dim
    ), f"z_samples shape should be ({n_samples}, {dim}), got {z_samples.shape}"

    assert (
        Lambda_samples.shape[0] == n_samples
    ), f"Lambda_samples shape should be ({n_samples}, {dim}, {dim}), got {Lambda_samples.shape}"
    assert (
        Lambda_samples.ndim == 3
    ), f"Lambda_samples should be 3-dimensional, got {Lambda_samples.ndim}"
    assert (
        Lambda_samples.shape[1:] == (dim, dim)
    ), f"Lambda_samples shape should be ({n_samples}, {dim}, {dim}), got {Lambda_samples.shape}"


def test_natural_standard_parameter_conversion():
    """Test that natural_to_standard_parameters and standard_to_natural_parameters are inverses."""
    # Initialize with some values
    dim = 3
    dist = NormalWishartDistribution(dim=dim, seed=42)
    key = random.PRNGKey(42)
    # Set some test parameters
    mu, Psi, kappa, nu = random_normal_wishart_params(dim, key)

    # Convert to natural parameters
    theta1, theta2, theta3, theta4 = dist.standard_to_natural_parameters(
        mu, Psi, kappa, nu
    )

    # Convert back to standard parameters
    mu_restored, Psi_restored, kappa_restored, nu_restored = (
        dist.natural_to_standard_parameters(theta1, theta2, theta3, theta4)
    )

    # Check if the original and restored parameters are close
    assert jnp.allclose(
        mu, mu_restored, rtol=1e-5
    ), f"mu mismatch: {mu} vs {mu_restored}"
    assert jnp.allclose(
        Psi, Psi_restored, rtol=1e-5
    ), f"Psi mismatch: {Psi} vs {Psi_restored}"
    assert jnp.isclose(
        kappa, kappa_restored, rtol=1e-5
    ), f"kappa mismatch: {kappa} vs {kappa_restored}"
    assert jnp.isclose(
        nu, nu_restored, rtol=1e-5
    ), f"nu mismatch: {nu} vs {nu_restored}"

    # Now test the other direction
    # Start with some natural parameters
    theta1 = jnp.array([3.0, -1.0, 4.0])
    theta2 = jnp.array([[-2.0, 0.5, 0.1], [0.5, -1.5, 0.2], [0.1, 0.2, -2.5]])
    theta3 = -5.0
    theta4 = 3.5

    # Convert to standard parameters
    mu, Psi, kappa, nu = dist.natural_to_standard_parameters(
        theta1, theta2, theta3, theta4
    )

    # Convert back to natural parameters
    theta1_restored, theta2_restored, theta3_restored, theta4_restored = (
        dist.standard_to_natural_parameters(mu, Psi, kappa, nu)
    )

    # Check if the original and restored parameters are close
    assert jnp.allclose(
        theta1, theta1_restored, rtol=1e-5
    ), f"theta1 mismatch: {theta1} vs {theta1_restored}"
    assert jnp.allclose(
        theta2, theta2_restored, rtol=1e-5
    ), f"theta2 mismatch: {theta2} vs {theta2_restored}"
    assert jnp.isclose(
        theta3, theta3_restored, rtol=1e-5
    ), f"theta3 mismatch: {theta3} vs {theta3_restored}"
    assert jnp.isclose(
        theta4, theta4_restored, rtol=1e-5
    ), f"theta4 mismatch: {theta4} vs {theta4_restored}"


def test_marginal_mean_std():
    """Test that marginal_mean_std returns correct values and shapes."""
    # Initialize with some values
    dim = 3
    seed = 42
    mu0 = jnp.array([1.0, -0.5, 2.0])
    A = jnp.array([[2.0, 0.5, 0.3], [0.5, 3.0, 0.2], [0.3, 0.2, 1.5]])
    Psi0 = A @ A.T  # Ensure positive definite
    kappa0 = 2.0
    nu0 = 5.0

    dist = NormalWishartDistribution(
        dim=dim, mu0=mu0, Psi0=Psi0, kappa0=kappa0, nu0=nu0, seed=seed
    )

    # Get marginal mean and std
    mean, std = dist.marginal_mean_std()

    # Check shapes
    assert mean.shape == (dim,), f"mean shape should be ({dim},), got {mean.shape}"
    assert std.shape == (dim,), f"std shape should be ({dim},), got {std.shape}"

    # Also check Monte Carlo values
    n_samples = 10000
    key = random.PRNGKey(seed)

    # Sample weights
    z_samples, _ = dist.sample(n_samples=n_samples, key=key)

    # Compute empirical mean and std
    empirical_mean = jnp.mean(z_samples, axis=0)
    empirical_std = jnp.std(z_samples, axis=0)

    # The empirical mean should be close to theoretical mean, up to sampling error
    assert jnp.allclose(
        empirical_mean, mean, rtol=0.1
    ), f"MC mean {empirical_mean} differs from theoretical {mean}"

    # The empirical std should be close to theoretical std, up to sampling error
    assert jnp.allclose(
        empirical_std, std, rtol=0.1
    ), f"MC std {empirical_std} differs from theoretical {std}"

@pytest.fixture
def nw_dist():
    """Create a NormalWishartDistribution instance for testing."""
    dim = 3
    seed = 0
    return NormalWishartDistribution(dim=dim, seed=seed)


@pytest.fixture
def test_params():
    """Create test parameters for normal-wishart distribution."""
    dim = 3
    mu = jnp.array([0.5, -0.3, 0.1])
    Psi = jnp.array([[2.0, 0.3, -0.1], [0.3, 1.5, 0.2], [-0.1, 0.2, 1.0]])
    Psi = 0.5 * (Psi + Psi.T)  # Ensure symmetry
    kappa = 1.5
    nu = 5.0
    return mu, Psi, kappa, nu


@pytest.fixture
def test_targets():
    """Create test target values for updates."""
    dim = 3
    target_theta1 = jnp.array([0.1, -0.2, 0.3])
    target_theta2 = jnp.array([[0.5, 0.1, -0.1], [0.1, 0.4, 0.05], [-0.1, 0.05, 0.3]])
    target_theta2 = 0.5 * (target_theta2 + target_theta2.T)  # Ensure symmetry
    target_theta3 = 0.2
    target_theta4 = -0.1
    
    return {
        "target_theta1": target_theta1,
        "target_theta2": target_theta2,
        "target_theta3": target_theta3,
        "target_theta4": target_theta4,
    }


@pytest.fixture
def test_gradients():
    """Create test gradient values for updates."""
    dim = 3
    g_mu = jnp.array([0.2, -0.1, 0.3])
    g_kappa = 0.1
    g_Psi = jnp.array([[0.3, 0.05, -0.1], [0.05, 0.2, 0.0], [-0.1, 0.0, 0.25]])
    g_Psi = 0.5 * (g_Psi + g_Psi.T)  # Ensure symmetry
    g_nu = -0.2
    
    return g_mu, g_kappa, g_Psi, g_nu


@pytest.fixture
def test_data():
    """Create test data for update targets computation."""
    dim = 3
    n_samples = 5
    key = random.PRNGKey(0)
    
    # Generate random test data
    keys = random.split(key, 4)
    f_vals = random.normal(keys[0], (n_samples,))
    grad_f = random.normal(keys[1], (n_samples, dim))
    hess_f = random.normal(keys[2], (n_samples, dim, dim))
    # Make hessians symmetric
    hess_f = 0.5 * (hess_f + jnp.transpose(hess_f, (0, 2, 1)))
    
    # Generate random samples
    z_batch = random.normal(keys[3], (n_samples, dim))
    
    # Generate random positive definite matrices for Lambda
    Lambda_keys = random.split(keys[3], n_samples)
    Lambda_batch = jnp.stack([
        jnp.eye(dim) + 0.1 * random.normal(k, (dim, dim)) @ random.normal(k, (dim, dim)).T
        for k in Lambda_keys
    ])
    
    N = 100  # Total dataset size for scaling
    
    return f_vals, grad_f, hess_f, N, z_batch, Lambda_batch


def test_natural_to_standard_parameters(nw_dist, test_params):
    """Test that natural_to_standard_parameters is consistent."""
    mu, Psi, kappa, nu = test_params
    
    # First convert to natural parameters
    theta1, theta2, theta3, theta4 = nw_dist.standard_to_natural_parameters(mu, Psi, kappa, nu)
    
    # Then convert back
    mu_back, Psi_back, kappa_back, nu_back = nw_dist.natural_to_standard_parameters(
        theta1, theta2, theta3, theta4
    )
    
    # Verify the results match the original parameters
    assert jnp.allclose(mu, mu_back, rtol=1e-4)
    assert jnp.allclose(Psi, Psi_back, rtol=1e-4)
    assert jnp.allclose(kappa, kappa_back, rtol=1e-4)
    assert jnp.allclose(nu, nu_back, rtol=1e-4)


def test_chain_rule_methods(nw_dist, test_params, test_gradients):
    """Test that pure and non-pure chain rule methods produce the same results."""
    mu, Psi, kappa, nu = test_params
    g_mu, g_kappa, g_Psi, g_nu = test_gradients
    
    # Set the distribution parameters
    nw_dist.mu = mu
    nw_dist.Psi = Psi
    nw_dist.kappa = kappa
    nw_dist.nu = nu
    
    # Call the non-pure method
    gθ1_np, gθ2_np, gθ3_np, gθ4_np = nw_dist.chain_rule_standard_to_expectation_parameters(
        g_mu, g_kappa, g_Psi, g_nu
    )
    
    # Call the pure method
    gθ1_p, gθ2_p, gθ3_p, gθ4_p = nw_dist._chain_rule_standard_to_expectation_parameters_pure(
        g_mu, g_kappa, g_Psi, g_nu, mu, Psi, kappa, nu
    )
    
    # Verify results match
    assert jnp.allclose(gθ1_np, gθ1_p, rtol=1e-4)
    assert jnp.allclose(gθ2_np, gθ2_p, rtol=1e-4)
    assert jnp.allclose(gθ3_np, gθ3_p, rtol=1e-4)
    assert jnp.allclose(gθ4_np, gθ4_p, rtol=1e-4)


def test_projection_methods(nw_dist, test_params, test_gradients):
    """Test that pure and non-pure projection methods produce the same results."""
    mu, Psi, kappa, nu = test_params
    g_mu, g_kappa, g_Psi, g_nu = test_gradients
    
    # Set the distribution parameters
    nw_dist.mu = mu
    nw_dist.Psi = Psi
    nw_dist.kappa = kappa
    nw_dist.nu = nu
    
    # First get the gradients in theta space using chain rule
    gθ1, gθ2, gθ3, gθ4 = nw_dist.chain_rule_standard_to_expectation_parameters(
        g_mu, g_kappa, g_Psi, g_nu
    )
    
    # Get natural parameters
    lam1, lam2, lam3, lam4 = nw_dist.standard_to_natural_parameters(mu, Psi, kappa, nu)
    
    # Call the non-pure method
    g1_h_np, g2_h_np, g3_h_np, g4_h_np = nw_dist.projection_on_horizontal_space(
        gθ1, gθ2, gθ3, gθ4
    )
    
    # Call the pure method
    g1_h_p, g2_h_p, g3_h_p, g4_h_p = nw_dist._projection_on_horizontal_space_pure(
        gθ1, gθ2, gθ3, gθ4, lam1, lam2, lam3, lam4
    )
    
    # Verify results match
    assert jnp.allclose(g1_h_np, g1_h_p, rtol=1e-4)
    assert jnp.allclose(g2_h_np, g2_h_p, rtol=1e-4)
    assert jnp.allclose(g3_h_np, g3_h_p, rtol=1e-4)
    assert jnp.allclose(g4_h_np, g4_h_p, rtol=1e-4)


def test_update_methods(nw_dist, test_params, test_targets):
    """Test that pure and non-pure update methods produce the same results."""
    mu, Psi, kappa, nu = test_params
    targets = test_targets
    beta = 0.1  # Step size
    
    # Set the distribution parameters
    nw_dist.mu = mu.copy()
    nw_dist.Psi = Psi.copy()
    nw_dist.kappa = kappa
    nw_dist.nu = nu
    
    # Call the non-pure method (this updates the distribution's state)
    params_updated = nw_dist.natural_gradient_update(targets, beta)
    
    # Store the updated parameters
    mu_np = nw_dist.mu
    Psi_np = nw_dist.Psi
    kappa_np = nw_dist.kappa
    nu_np = nw_dist.nu
    
    # Reset the distribution parameters
    nw_dist.mu = mu.copy()
    nw_dist.Psi = Psi.copy()
    nw_dist.kappa = kappa
    nw_dist.nu = nu
    
    # Call the pure method
    params_p = nw_dist.compute_updated_params(mu, Psi, kappa, nu, targets, beta)
    mu_p = params_p["mu"]
    Psi_p = params_p["Psi"]
    kappa_p = params_p["kappa"]
    nu_p = params_p["nu"]
    
    # Verify results match
    assert jnp.allclose(mu_np, mu_p, rtol=1e-4)
    assert jnp.allclose(Psi_np, Psi_p, rtol=1e-4)
    assert jnp.allclose(kappa_np, kappa_p, rtol=1e-4)
    assert jnp.allclose(nu_np, nu_p, rtol=1e-4)


def test_compute_update_targets(nw_dist, test_params, test_data):
    """Test that pure and non-pure compute_update_targets methods produce the same results."""
    mu, Psi, kappa, nu = test_params
    f_vals, grad_f, hess_f, N, z_batch, Lambda_batch = test_data
    
    # Set the distribution parameters
    nw_dist.mu = mu
    nw_dist.Psi = Psi
    nw_dist.kappa = kappa
    nw_dist.nu = nu
    
    # Update the digamma cache
    nw_dist._digamma_cache = jax.scipy.special.digamma(
        (nw_dist.nu + 1 - jnp.arange(1, nw_dist.dim + 1)) / 2
    )
    
    # Call the non-pure method
    targets_np = nw_dist.compute_update_targets(
        f_vals, grad_f, hess_f, N, z_batch, Lambda_batch
    )
    
    # Call the pure method
    targets_p = nw_dist.compute_update_targets_with_params(
        mu, Psi, kappa, nu, f_vals, grad_f, hess_f, N, z_batch, Lambda_batch
    )
    
    # Verify results match
    for key in targets_np:
        assert jnp.allclose(targets_np[key], targets_p[key], rtol=1e-4), f"Mismatch in {key}"


def test_sample_methods(nw_dist, test_params):
    """Test that pure and non-pure sample methods produce consistent results."""
    mu, Psi, kappa, nu = test_params
    n_samples = 3
    key = random.PRNGKey(42)
    
    # Set the distribution parameters
    nw_dist.mu = mu
    nw_dist.Psi = Psi
    nw_dist.kappa = kappa
    nw_dist.nu = nu
    
    # Call the non-pure method
    z_np, Lambda_np = nw_dist.sample(n_samples=n_samples, key=key)
    
    # Call the pure method
    z_p, Lambda_p = nw_dist.sample_with_params(mu, Psi, kappa, nu, n_samples=n_samples, key=key)
    
    # Since sampling is stochastic but should use the same random seed,
    # the results should be identical
    assert jnp.array_equal(z_np, z_p)
    assert jnp.array_equal(Lambda_np, Lambda_p)

def test_get_params(test_params):
    """Test that get_params returns the correct parameters."""
    mu, Psi, kappa, nu = test_params
    dist = NormalWishartDistribution(dim=3, seed=0)
    params = {
        "mu": mu,
        "Psi": Psi,
        "kappa": kappa,
        "nu": nu
    }
    dist.set_params(params)
    assert jnp.allclose(dist.mu, mu, rtol=1e-4)
    assert jnp.allclose(dist.Psi, Psi, rtol=1e-4)
    assert jnp.allclose(dist.kappa, kappa, rtol=1e-4)
    assert jnp.allclose(dist.nu, nu, rtol=1e-4)

