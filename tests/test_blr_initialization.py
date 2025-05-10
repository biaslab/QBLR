import pytest
import jax.numpy as jnp
from gstmm.vi.models.logistic import BayesianLogisticRegression
from gstmm.vi.vi_distributions import StudentTDistribution
from gstmm.vi.natgrad import NaturalGradientVI

def test_model_initialization():
    """Test that BayesianLogisticRegression initializes correctly"""
    input_dim = 10
    model = BayesianLogisticRegression(input_dim=input_dim)
    
    # Verify model dimensions
    assert model.input_dim == input_dim
    assert model.param_dim == input_dim + 1  # weights + bias
    
    # Test that prior_a0 is not a valid parameter
    with pytest.raises(TypeError):
        # This should raise TypeError with "unexpected keyword argument"
        BayesianLogisticRegression(input_dim=input_dim, prior_a0=3.0)

def test_var_dist_initialization():
    """Test that StudentTDistribution initializes correctly"""
    dim = 11
    prior_a0 = 3.0
    
    # Verify that prior_a0 is a valid parameter
    var_dist = StudentTDistribution(dim=dim, prior_a0=prior_a0)
    
    # Check that parameters were set correctly
    assert var_dist.dim == dim
    assert var_dist.prior_a0 == prior_a0
    
    # Verify default prior_a0
    var_dist2 = StudentTDistribution(dim=dim)
    assert var_dist2.prior_a0 == 3.0  # Default value

@pytest.mark.parametrize("prior_a0,dim", [
    (1.5, 5),
    (2.0, 10),
    (3.0, 20),
    (5.0, 50),
])
def test_student_t_prior_values(prior_a0, dim):
    """Test StudentTDistribution with different prior_a0 values"""
    # Initialize distribution
    var_dist = StudentTDistribution(dim=dim, prior_a0=prior_a0)
    
    # Verify parameters
    assert var_dist.dim == dim
    assert var_dist.prior_a0 == prior_a0
    
    # Test basic functionality
    params = var_dist.get_params()
    assert 'mu' in params
    assert 'sigma' in params
    assert 'a' in params
    
    # Shape checks
    assert params['mu'].shape == (dim,)
    assert params['sigma'].shape == (dim,)

def test_init_and_natgrad_vi():
    """Test full initialization sequence with Natural Gradient VI"""
    input_dim = 5
    prior_a0 = 2.5
    param_dim = input_dim + 1
    
    # Initialize model and variational distribution
    model = BayesianLogisticRegression(input_dim=input_dim)
    var_dist = StudentTDistribution(dim=param_dim, prior_a0=prior_a0)
    
    # Initialize natural gradient VI - this shouldn't raise any errors
    vi = NaturalGradientVI(model, var_dist)
    
    # Basic sanity checks
    assert vi.model == model
    assert vi.variational_dist == var_dist 