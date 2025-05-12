# This file makes the tests directory a Python package
import jax, jax.numpy as jnp

def random_normal_wishart_params(d, key=jax.random.PRNGKey(0)):
    """Draw a random valid parameter tuple (μ,Ψ,κ,ν)."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    mu     = jax.random.normal(k1, (d,))
    A      = jax.random.normal(k2, (d, d))
    Psi    = A @ A.T + 0.5 * jnp.eye(d)       # SPD
    kappa  = 1 + jax.random.exponential(k3)
    nu     = d + 3.0 + jax.random.normal(k4)
    return mu, Psi, kappa, nu