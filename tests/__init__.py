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

PARAM_REFERENCE = jnp.array([1, -0.6]), jnp.array([[2, 0.5], [0.5, 3]]), 2, 10
JULIA_FISHER_INFO_REFERENCE = jnp.array([[88.5, -7.2, 68.0, -17.5, -17.5, -13.0, 101.32, 3.4],
  [-7.2, 106.3, 17.0, 44.5, 44.5, -78.0, -77.48, -2.6],
  [68.0, 17.0, 80.0, 20.0, 20.0, 5.0, 57.8, 4.0],
  [-17.5, 44.5, 20.0, 120.0, 5.0, 30.0, -44.2, 1.0],
  [-17.5, 44.5, 20.0, 5.0, 120.0, 30.0, -44.2, 1.0],
  [-13.0, -78.0, 5.0, 30.0, 30.0, 180.0, 33.8, 6.0],
  [101.32, -77.48, 57.8, -44.2, -44.2, 33.8, 173.608, 4.96],
  [3.4, -2.6, 4.0, 1.0, 1.0, 6.0, 4.96, 0.470048]])
