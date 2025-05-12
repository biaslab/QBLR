from src.gstmm.vi.vi_distributions.normal_wishart import get_fisher_information, NormalWishartDistribution
import jax.numpy as jnp

def test_get_fisher_information():
    dim = 2
    mu, Psi, kappa, nu = jnp.array([1, -0.6]), jnp.array([[2, 0.5], [0.5, 3]]), 2, 10
    dist = NormalWishartDistribution(dim)
    natural_params = dist.standard_to_natural_parameters(mu, Psi, kappa, nu)
    fisher_info = get_fisher_information(*natural_params)
    print(natural_params)
    print(fisher_info)
    
    julia_reference = jnp.array([[88.5, -7.2, 68.0, -17.5, -17.5, -13.0, 101.32, 3.4],
  [-7.2, 106.3, 17.0, 44.5, 44.5, -78.0, -77.48, -2.6],
  [68.0, 17.0, 80.0, 20.0, 20.0, 5.0, 57.8, 4.0],
  [-17.5, 44.5, 20.0, 120.0, 5.0, 30.0, -44.2, 1.0],
  [-17.5, 44.5, 20.0, 5.0, 120.0, 30.0, -44.2, 1.0],
  [-13.0, -78.0, 5.0, 30.0, 30.0, 180.0, 33.8, 6.0],
  [101.32, -77.48, 57.8, -44.2, -44.2, 33.8, 173.608, 4.96],
  [3.4, -2.6, 4.0, 1.0, 1.0, 6.0, 4.96, 0.470048]])
    
    assert fisher_info.shape == (dim**2 + dim + 2, dim**2 + dim + 2)
    assert jnp.allclose(fisher_info, julia_reference)
    # fisher_info = get_fisher_information(*natural_params)
