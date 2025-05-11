import jax
import jax.numpy as jnp
from jax import random, grad
from jax.scipy.special import digamma

from gstmm.vi.vi_distributions.normal_wishart import NormalWishartDistribution


def mvdigamma(t, d):
    """Multivariate digamma function."""
    return jnp.sum(digamma(t + (1 - jnp.arange(1, d + 1)) / 2))


def mvtrigamma(t, d):
    """Multivariate trigamma function."""
    return jnp.sum(jax.scipy.special.polygamma(1, t + (1 - jnp.arange(1, d + 1)) / 2))


def compute_expectation_parameters(mu, Psi, kappa, nu, d):
    """Compute expectation parameters from standard parameters."""
    theta1 = nu * Psi @ mu
    theta2 = nu * Psi
    theta3 = nu * mu @ Psi @ mu + d / kappa
    theta4 = jnp.linalg.slogdet(Psi)[1] + d * jnp.log(2) + mvdigamma(nu / 2, d)
    return theta1, theta2, theta3, theta4


def test_chain_rule():
    """Test the chain rule implementation by comparing with JAX autodiff."""
    # Set up random but well-conditioned parameters
    key = random.PRNGKey(2025)
    d = 5  # Use smaller dimension for test efficiency

    key, subkey = random.split(key)
    mu = random.normal(subkey, (d,))

    key, subkey = random.split(key)
    A = random.normal(subkey, (d, d))
    Psi = jnp.eye(d) + A @ A.T  # Ensure positive definite

    key, subkey = random.split(key)
    kappa = 0.5 + random.uniform(subkey)

    key, subkey = random.split(key)
    nu = d + 1.0 + random.uniform(subkey)

    # Create a NormalWishartDistribution instance
    nw_dist = NormalWishartDistribution(d, mu0=mu, Psi0=Psi, kappa0=kappa, nu0=nu)

    # Compute expectation parameters
    theta1, theta2, theta3, theta4 = nw_dist.compute_expectation_parameters()

    # Define a test function f(θ1, θ2, θ3, θ4)
    def f(t1, t2, t3, t4):
        return jnp.sum(t1**2) + jnp.linalg.slogdet(t2)[1] + jnp.sin(t3) - jnp.cos(t4)

    # Compute θ-space gradients directly with JAX
    g1_fd = grad(lambda t1: f(t1, theta2, theta3, theta4))(theta1)

    # For matrix derivatives, we need to handle it differently
    def f_t2(t2_flat):
        t2_matrix = jnp.reshape(t2_flat, (d, d))
        return f(theta1, t2_matrix, theta3, theta4)

    g2_fd_flat = grad(f_t2)(theta2.reshape(-1))
    g2_fd = jnp.reshape(g2_fd_flat, (d, d))
    g2_fd = 0.5 * (g2_fd + g2_fd.T)  # Symmetrize

    g3_fd = grad(lambda t3: f(theta1, theta2, t3, theta4))(theta3)
    g4_fd = grad(lambda t4: f(theta1, theta2, theta3, t4))(theta4)

    # Define a function that maps standard parameters to expectation parameters and then to f
    def fd_f(mu, Psi, kappa, nu):
        t1, t2, t3, t4 = nw_dist.compute_expectation_parameters(mu, Psi, kappa, nu)
        return f(t1, t2, t3, t4)

    # Compute parameter-space gradients using JAX
    g_mu = grad(lambda mu: fd_f(mu, Psi, kappa, nu))(mu)

    # For matrix derivatives
    def fd_f_Psi(Psi_flat):
        Psi_matrix = jnp.reshape(Psi_flat, (d, d))
        return fd_f(mu, Psi_matrix, kappa, nu)

    g_Psi_flat = grad(fd_f_Psi)(Psi.reshape(-1))
    g_Psi = jnp.reshape(g_Psi_flat, (d, d))

    g_kappa = grad(lambda kappa: fd_f(mu, Psi, kappa, nu))(kappa)
    g_nu = grad(lambda nu: fd_f(mu, Psi, kappa, nu))(nu)

    # Apply the chain rule
    g1_hat, g2_hat, g3_hat, g4_hat = (
        nw_dist.chain_rule_standard_to_expectation_parameters(
            g_mu, g_kappa, g_Psi, g_nu
        )
    )

    # Test that the chain rule produces results that match direct JAX computation
    # Use relaxed tolerance for numerical stability across JAX and Julia
    atol = 1e-4  # Absolute tolerance
    rtol = 1e-4  # Relative tolerance

    # Print detailed diagnostics
    print(f"g1_fd shape: {g1_fd.shape}, g1_hat shape: {g1_hat.shape}")
    print(f"g2_fd shape: {g2_fd.shape}, g2_hat shape: {g2_hat.shape}")

    # Print sample values for comparison
    print("\nSample g2_fd values:")
    print(g2_fd[0:2, 0:2])
    print("\nSample g2_hat values:")
    print(g2_hat[0:2, 0:2])

    # Compute absolute and relative errors
    g1_abs_diff = jnp.max(jnp.abs(g1_hat - g1_fd))
    g2_abs_diff = jnp.max(jnp.abs(g2_hat - g2_fd))
    g3_abs_diff = jnp.abs(g3_hat - g3_fd)
    g4_abs_diff = jnp.abs(g4_hat - g4_fd)

    g2_rel_diff = jnp.max(jnp.abs((g2_hat - g2_fd) / (g2_fd + 1e-10)))

    print(f"\ng1 abs diff: {g1_abs_diff:.8e}")
    print(f"g2 abs diff: {g2_abs_diff:.8e}")
    print(f"g2 rel diff: {g2_rel_diff:.8e}")
    print(f"g3 abs diff: {g3_abs_diff:.8e}")
    print(f"g4 abs diff: {g4_abs_diff:.8e}")

    # Also print parameters
    print("\nParameters:")
    print(f"mu: {mu}")
    print(f"kappa: {kappa}")
    print(f"nu: {nu}")

    # Print the specific values that have the largest difference
    g2_diff = jnp.abs(g2_hat - g2_fd)
    max_diff_idx = jnp.unravel_index(jnp.argmax(g2_diff), g2_diff.shape)
    print(f"\nMax difference at {max_diff_idx}:")
    print(f"g2_fd value: {g2_fd[max_diff_idx]:.10f}")
    print(f"g2_hat value: {g2_hat[max_diff_idx]:.10f}")
    print(f"Absolute diff: {g2_diff[max_diff_idx]:.10f}")

    # Check individual assertions separately to see which ones fail
    g1_close = jnp.allclose(g1_hat, g1_fd, atol=atol, rtol=rtol)
    g2_close = jnp.allclose(g2_hat, g2_fd, atol=atol, rtol=rtol)
    g3_close = jnp.isclose(g3_hat, g3_fd, atol=atol, rtol=rtol)
    g4_close = jnp.isclose(g4_hat, g4_fd, atol=atol, rtol=rtol)

    print(
        f"\nAllclose results: g1={g1_close}, g2={g2_close}, g3={g3_close}, g4={g4_close}"
    )

    # Run assertions
    assert g1_close, f"g1 error: {g1_abs_diff}"
    assert g2_close, f"g2 error: {g2_abs_diff}"
    assert g3_close, f"g3 error: {g3_abs_diff}"
    assert g4_close, f"g4 error: {g4_abs_diff}"


def test_mc_estimators():
    """Test MC estimators against closed-form solution for linear-Gaussian likelihood."""
    import jax.numpy as jnp
    from gstmm.vi.vi_distributions.normal_wishart import NormalWishartDistribution

    # Set up test parameters
    dim = 2
    n_samples = 10_000
    N = 100  # dataset size
    scale = N / n_samples  # 0.1

    # Create variational distribution
    dist = NormalWishartDistribution(dim=dim, seed=42, clip_z=1.0e6)

    # Linear-Gaussian likelihood: f(z) = z^T A z + b^T z + c
    A = jnp.array([[1.0, 0.5], [0.5, 2.0]])  # Hessian is constant 2A
    b = jnp.array([1.0, -1.0])
    c = 0.0

    def f_fn(z):
        return z @ A @ z + b @ z + c

    def f_grad_fn(z):
        return 2 * A @ z + b

    z_batch, Λ_batch = dist.sample(n_samples)          # (S,d), (S,d,d)

    #     f(z) ,  ∇f(z) ,  Hf(z)
    f_vals   = jax.vmap(f_fn)(z_batch)          # (S,)
    grad_f   = jax.vmap(f_grad_fn)(z_batch)                  # (S,d)
    hess_f   = jnp.broadcast_to(2 * A , (n_samples, dim, dim)) 

    # Get MC estimates (likelihood-only)
    targets = dist.compute_update_targets(
        f_vals,
        grad_f,
        hess_f,
        N=N,
        z_batch=z_batch,
        Lambda_batch=Λ_batch,
        add_prior=False,  # Get likelihood-only gradients
    )

    # Compute closed-form solution in standard parameter space
    # For linear-Gaussian likelihood f(z) = z^T A z + b^T z + c,
    # the exact gradients of E_q[f(z)] are:
    # ∇μ = 2Aμ + b
    # ∇κ = -tr(A E_S) / κ²
    # ∇Ψ = -(ν-d-1)/κ * E_S A E_S
    # ∇ν = -tr(A E_S) / κ
    # where E_S = Ψ⁻¹/(ν-d-1)

    # E[Lambda^-1] = Psi^-1 / (nu - dim - 1)
    E_S = jnp.linalg.inv(dist.Psi) / (dist.nu - dim - 1.0)

    # Correct analytic expressions (scaled by N/S)
    expected_g_mu = scale * (2 * A @ dist.mu + b)
    expected_g_kappa = scale * (-jnp.trace(A @ E_S) / dist.kappa**2)
    expected_g_Psi = scale * (-(dist.nu - dim - 1) / dist.kappa * E_S @ A @ E_S)
    expected_g_nu = scale * (-jnp.trace(A @ E_S) / (dist.kappa * (dist.nu - dim - 1.0)))

    # Transform expected gradients to theta space
    expected_g_theta1, expected_g_theta2, expected_g_theta3, expected_g_theta4 = (
        dist.chain_rule_standard_to_expectation_parameters(
            expected_g_mu, expected_g_kappa, expected_g_Psi, expected_g_nu
        )
    )

    # Project to horizontal sub-space, just like compute_update_targets
    expected_g_theta1, expected_g_theta2, expected_g_theta3, expected_g_theta4 = (
        dist.projection_on_horizontal_space(
            expected_g_theta1, expected_g_theta2, expected_g_theta3, expected_g_theta4
        )
    )

    # Compare MC estimates with expected values
    # Use relatively large tolerance due to MC variance
    rtol = 0.06
    atol = 0.06

    # Get gradients from targets (already in theta space)
    g_theta1 = targets["target_theta1"]
    g_theta2 = targets["target_theta2"]
    g_theta3 = targets["target_theta3"]
    g_theta4 = targets["target_theta4"]

    # Print values for debugging
    print("\nMC Estimates vs Expected Values:")
    print(f"g_theta1 MC: {g_theta1}")
    print(f"g_theta1 Expected: {expected_g_theta1}")
    print(f"g_theta2 MC: {g_theta2}")
    print(f"g_theta2 Expected: {expected_g_theta2}")
    print(f"g_theta3 MC: {g_theta3}")
    print(f"g_theta3 Expected: {expected_g_theta3}")
    print(f"g_theta4 MC: {g_theta4}")
    print(f"g_theta4 Expected: {expected_g_theta4}")

    # Print differences
    print("\nDifferences:")
    print(f"g_theta1 diff: {jnp.abs(g_theta1 - expected_g_theta1)}")
    print(f"g_theta2 diff: {jnp.abs(g_theta2 - expected_g_theta2)}")
    print(f"g_theta3 diff: {jnp.abs(g_theta3 - expected_g_theta3)}")
    print(f"g_theta4 diff: {jnp.abs(g_theta4 - expected_g_theta4)}")

    # Check gradients in theta space
    assert jnp.allclose(
        g_theta1, expected_g_theta1, rtol=rtol, atol=atol
    ), "MC estimate of g_theta1 is incorrect"
    assert jnp.allclose(
        g_theta2, expected_g_theta2, rtol=rtol, atol=atol
    ), "MC estimate of g_theta2 is incorrect"
    assert jnp.allclose(
        g_theta3, expected_g_theta3, rtol=rtol, atol=atol
    ), "MC estimate of g_theta3 is incorrect"
    assert jnp.allclose(
        g_theta4, expected_g_theta4, rtol=rtol, atol=atol
    ), "MC estimate of g_theta4 is incorrect"
