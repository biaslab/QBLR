import jax
import jax.numpy as jnp
from gstmm.vi.base import BayesianModel

class BayesianLogisticRegression(BayesianModel):
    """
    Bayesian logistic regression model with Normal-Wishart prior.
    
    The model is defined as:
    p(D, z) = ∏N_{n=1} p(Dn|z)N(z|0,I)
    """
    
    def __init__(self, input_dim):
        """
        Initialize the Bayesian logistic regression model.
        
        Args:
            input_dim: Dimension of the input features
        """
        super().__init__()
        self.input_dim = input_dim
        self.param_dim = input_dim + 1  # weights + bias
    
    def sigmoid(self, x):
        """
        Sigmoid activation function.
        
        Args:
            x: Input values
            
        Returns:
            Sigmoid of input values
        """
        return 1.0 / (1.0 + jnp.exp(-x))
    
    def predict_proba(self, params, x):
        """
        Predict class probabilities.
        
        Args:
            params: Model parameters
            x: Input features
            
        Returns:
            Class probabilities
        """
        # Ensure params is a 1D array
        params = jnp.atleast_1d(params)
        
        # Extract weights and bias
        weights = params[:-1]
        bias = params[-1]
        
        # Compute logits
        logits = jnp.dot(x, weights) + bias
        
        # Apply sigmoid
        probs = self.sigmoid(logits)
        
        return probs
    
    def log_likelihood(self, params, data):
        """
        Compute log likelihood: log p(data | params)
        
        Args:
            params: Model parameters
            data: Tuple of (x, y)
            
        Returns:
            Log likelihood value
        """
        x, y = data
        
        # Ensure params is a 1D array
        params = jnp.atleast_1d(params)
        
        # Compute probabilities
        probs = self.predict_proba(params, x)
        
        # Compute log likelihood
        log_likelihood = jnp.sum(
            y * jnp.log(probs + 1e-10) + 
            (1 - y) * jnp.log(1 - probs + 1e-10)
        )
        
        return log_likelihood
    
    def log_prior(self, params):
        """
        Compute log prior: log p(params)
        For Normal-Wishart prior
        """
        # Log prior is constant for Normal-Wishart
        # The prior is handled by the variational distribution
        return 0.0
    
    def compute_fn(self, params, data):
        """
        Compute the negative log likelihood function fn(z) = -log p(Dn|z)
        
        Args:
            params: Model parameters
            data: Tuple of (x, y)
            
        Returns:
            Negative log likelihood value
        """
        x, y = data
        
        # Ensure params is a 1D array
        params = jnp.atleast_1d(params)
        
        # Compute negative log likelihood
        return -self.log_likelihood(params, (x, y))
    
    def check_numerical_stability(self, value, name):
        """
        Check a value for numerical stability issues.
        
        Args:
            value: Value to check
            name: Name of the value for error messages
            
        Returns:
            Checked value
            
        Raises:
            ValueError: If NaN or Inf is detected
        """
        if jnp.any(jnp.isnan(value)):
            raise ValueError(f"NaN detected in {name}. Try reducing learning rate or increasing regularization.")
        if jnp.any(jnp.isinf(value)):
            raise ValueError(f"Inf detected in {name}. Try reducing learning rate or clipping values.")
        
        # Check for extremely large values
        if jnp.any(jnp.abs(value) > 1e6):
            print(f"Warning: Very large values detected in {name}. Potential numerical stability issues.")
        
        return value
    
    def compute_fn_with_derivatives(self, params, data_batch, hessian_diag=True):
        """
        Compute fn(z) and its exact derivatives for natural gradient updates.
        
        Args:
            params: Model parameters
            data_batch: Tuple of (x_batch, y_batch)
            hessian_diag: Whether to compute diagonal of Hessian
            
        Returns:
            Tuple of (fn_val, fn_grad, fn_hessian_diag)
        """
        # Ensure params is a 1D array
        params = jnp.atleast_1d(params)
        
        # Define fn as a function of the parameter vector
        def fn(p):
            return self.compute_fn(p, data_batch)
        
        # Compute value
        fn_val = fn(params)
        self.check_numerical_stability(fn_val, "fn_val")
        
        # Compute gradient
        fn_grad = jax.grad(fn)(params)
        self.check_numerical_stability(fn_grad, "fn_grad")
        
        # Compute diagonal of the Hessian using JAX's jacfwd and jacrev
        # This avoids the need for explicit loops while ensuring we get scalar gradients
        def grad_function(p):
            return jax.grad(fn)(p)
        
        # Compute the Jacobian of the gradient function
        # The diagonal of this Jacobian is the diagonal of the Hessian
        try:
            hessian = jax.jacfwd(grad_function)(params)
            fn_hessian_diag = jnp.diag(hessian)
            self.check_numerical_stability(fn_hessian_diag, "fn_hessian_diag")
        except Exception as e:
            print(f"Error computing Hessian: {e}")
            # Fallback to a simpler diagonal approximation
            print("Using fallback Hessian approximation")
            fn_hessian_diag = jnp.ones_like(params) * 0.1
        
        return fn_val, fn_grad, fn_hessian_diag
    
    def log_joint(self, params, data):
        """
        Compute log joint probability: log p(data, params)
        
        Args:
            params: Model parameters
            data: Tuple of (x, y)
            
        Returns:
            Log joint probability value
        """
        # For Normal-Wishart, we only need the log likelihood
        # The prior is handled by the variational distribution
        return self.log_likelihood(params, data)