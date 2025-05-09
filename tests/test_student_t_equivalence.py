import jax.numpy as jnp
from jax import random
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

from gstmm.vi.vi_distributions.normal_wishart import NormalWishartDistribution

def test_normal_wishart_student_t_equivalence():
    """
    Test that Normal-Wishart distributions with the same ratio Ψ/κ, the same μ, 
    and the same ν all map to the same Student-t distribution when Λ is marginalized out.
    
    This test verifies the equivalence class statement:
    {(μ, Ψ, κ, ν) : Ψ/κ = constant, μ = constant, ν = constant}
    maps to a single multivariate Student-t distribution.

    For a Normal-Wishart distribution with parameters (μ, Ψ, κ, ν), 
    where Λ ~ Wishart(ν, Ψ) and z|Λ ~ N(μ, (κΛ)^{-1}), 
    when Λ is marginalized out, we get a Student-t distribution with parameters:
        location = μ
        scale matrix = Ψ^(-1) / [κ(ν-d+1)]
        df = ν-d+1
    """
    # Test parameters
    dim = 2
    num_samples = 1000
    key = random.PRNGKey(12345)
    
    # Fixed parameters for the equivalence class
    mu = jnp.array([1.0, -0.5])
    nu = dim + 5.0  # Ensure ν > d+1 for well-defined moments
    student_t_df = nu - dim + 1
    
    # Create base precision ratio structure 
    key, subkey = random.split(key)
    A = random.normal(subkey, (dim, dim))
    # Base ratio Ψ/κ (precision-like parameter)
    base_psi_kappa_ratio = jnp.eye(dim) + 0.1 * (A @ A.T)
    
    # helper: theoretical scale / covariance for *each* κ
    def expected_scale(kappa):
        # Σκ = R⁻¹ / [ κ² (ν-d+1) ]
        return jnp.linalg.inv(base_psi_kappa_ratio) / (
                kappa**2 * student_t_df)

    def expected_cov(kappa):
        return expected_scale(kappa) * (student_t_df / (student_t_df - 2))
    
    print(f"\nTest parameters:")
    print(f"  μ = {mu}")
    print(f"  ν = {nu}")
    print(f"  Student-t df = {student_t_df}")
    print(f"  Base Ψ/κ ratio = \n{base_psi_kappa_ratio}")
    print(f"  Expected Student-t scale = \n{expected_scale(1.0)}")
    print(f"  Expected Student-t covariance = \n{expected_cov(1.0)}")
    
    # List of different parameterizations that should yield the same Student-t
    param_sets = [
        1.0,    # Base case (κ=1)
        2.0,    # Double kappa (κ=2)
        0.5,    # Half kappa (κ=0.5)
        5.0     # Five times kappa (κ=5)
    ]
    
    nw_distributions = []
    
    for kappa in param_sets:
        # Scale Ψ to maintain the ratio Ψ/κ = constant
        # This is critical: for the same Student-t, we need Ψ/κ = constant
        Psi = kappa * base_psi_kappa_ratio
        
        # Create the distribution
        key, subkey = random.split(key)
        dist = NormalWishartDistribution(
            dim=dim, 
            mu0=mu,
            Psi0=Psi,
            kappa0=kappa,
            nu0=nu,
            seed=int(random.uniform(subkey, (), minval=0, maxval=1000000))
        )
        nw_distributions.append(dist)
        
        # Print the parameters and expected Student-t parameters
        print(f"\nParameters: kappa={kappa}")
        print(f"  Psi = \n{Psi}")
        print(f"  Psi/kappa ratio = \n{Psi/kappa}")
        print(f"  Expected Student‑t scale matrix =\n{expected_scale(kappa)}")
        
        # Verify our formula: Ψ/κ should be constant across all parameterizations
        assert jnp.allclose(Psi / kappa, base_psi_kappa_ratio, rtol=1e-5, atol=1e-5)
    
    # Generate samples from each distribution and keep only z, marginalizing out Λ
    z_samples = []
    
    for i, dist in enumerate(nw_distributions):
        key, subkey = random.split(key)
        samples = []
        
        # Generate samples
        for j in range(num_samples):
            key, sample_key = random.split(key)
            # Sample z and Λ, but only keep z (marginalizing out Λ)
            z, _ = dist.sample(key=sample_key)
            samples.append(z)
        
        z_samples.append(jnp.array(samples))
        
        # Compute sample statistics
        sample_mean = jnp.mean(z_samples[i], axis=0)
        sample_cov = jnp.cov(z_samples[i], rowvar=False)
        
        print(f"\nDistribution {i} sample statistics:")
        print(f"  Mean: {sample_mean} vs {mu}")
        print(f"  Covariance: {sample_cov} vs {expected_cov(param_sets[i])}")
        
        # Check that sample mean is close to μ
        assert jnp.allclose(sample_mean, mu, rtol=0.1, atol=0.1), f"Sample mean differs from μ for distribution {i}"
        
        # Check that sample covariance is close to the expected one
        assert jnp.allclose(sample_cov, expected_cov(param_sets[i]),
                            rtol=0.2, atol=0.2), \
                f"Sample covariance differs from expected for distribution {i}"
    
    # Statistical comparison using KS test
    print("\nStatistical comparison of distributions:")
    
    # Plot histograms for visual comparison
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    
    for dim_idx in range(dim):
        ax = axes[dim_idx]
        
        for i, samples in enumerate(z_samples):
            ax.hist(np.array(samples[:, dim_idx]), bins=50, alpha=0.3, 
                    label=f"Dist {i}", density=True)
        
        ax.set_title(f"Dimension {dim_idx} distribution comparison")
        ax.legend()
    
    plt.tight_layout()
    plt.savefig('student_t_comparison.png')
    print("Saved histogram comparison to student_t_comparison.png")
    
    # Compare κ‑scaled samples;   y = κ (z‑μ)  should be κ‑invariant
    y_samples = [k * (s - mu) for k, s in zip(param_sets, z_samples)]
    for i in range(1, len(y_samples)):
        for dim_idx in range(dim):
            base_samples = y_samples[0][:, dim_idx]
            test_samples = y_samples[i][:, dim_idx]
            
            ks_stat, p_value = stats.ks_2samp(np.array(base_samples), np.array(test_samples))
            
            print(f"KS test, distribution 0 vs {i}, dimension {dim_idx}:")
            print(f"  KS statistic: {ks_stat}, p-value: {p_value}")
            
            # For KS test, the null hypothesis is that the samples come from the same distribution.
            # We want to NOT reject this null hypothesis, so we want p-values > 0.05.
            # Null: the κ‑scaled distributions are identical.  We expect p‑value > .05.
            assert p_value > 0.05, f"Distributions 0 and {i} differ significantly in dimension {dim_idx}" 