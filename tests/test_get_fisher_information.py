from src.gstmm.vi.vi_distributions.normal_wishart import get_fisher_information, NormalWishartDistribution
import jax.numpy as jnp
from tests import PARAM_REFERENCE, JULIA_FISHER_INFO_REFERENCE

def test_get_fisher_information():
    dim = 2
    mu, Psi, kappa, nu = PARAM_REFERENCE
    dist = NormalWishartDistribution(dim)
    natural_params = dist.standard_to_natural_parameters(mu, Psi, kappa, nu)
    fisher_info = get_fisher_information(*natural_params)
    print(natural_params)
    print(fisher_info)
    assert fisher_info.shape == (dim**2 + dim + 2, dim**2 + dim + 2)
    assert jnp.allclose(fisher_info, JULIA_FISHER_INFO_REFERENCE)
    # fisher_info = get_fisher_information(*natural_params)
