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
    
    def _split(self, params):
        """
        Split parameters into weights and bias.
        
        Args:
            params: Model parameters
            
        Returns:
            Tuple of (weights, bias)
        """
        return params[:-1], params[-1]
    
    def sigmoid(self, x):
        """
        Sigmoid activation function.
        
        Args:
            x: Input values
            
        Returns:
            Sigmoid of input values
        """
        return jax.nn.sigmoid(x)
    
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
        weights, bias = self._split(params)
        
        # Compute logits
        logits = jnp.dot(x, weights) + bias
        
        # Apply sigmoid
        probs = self.sigmoid(logits)
        
        return probs
    
    def neg_log_lik(self, params, x, y):
        """
        Compute stable negative log likelihood: -log p(y|x,θ) summed over a minibatch.
        
        Args:
            params: Model parameters
            x: Input features
            y: Target values
            
        Returns:
            Negative log likelihood value
        """
        # Ensure params is a 1D array
        params = jnp.atleast_1d(params)
        
        # Extract weights and bias
        weights, bias = self._split(params)
        
        # Compute logits
        logits = jnp.dot(x, weights) + bias
        
        # Use stable form: -y*η + softplus(η)
        neg_log_lik = jnp.sum(jax.nn.softplus(logits) - y * logits)
        
        return neg_log_lik
    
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
        
        # Use negative of the stable negative log likelihood
        return -self.neg_log_lik(params, x, y)
    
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
        
        # Use the stable negative log likelihood
        return self.neg_log_lik(params, x, y)
    
    def stats(self, params, x, y):
        """
        Compute analytical statistics (gradient and Hessian diagonal) for logistic regression.
        
        Args:
            params: Model parameters
            x: Input features
            y: Target values
            
        Returns:
            Tuple of (gradient, Hessian diagonal)
        """
        # Extract weights and bias
        weights, bias = self._split(params)
        
        # Compute logits and probabilities
        logits = jnp.dot(x, weights) + bias
        probs = jax.nn.sigmoid(logits)
        
        # Compute gradient for weights
        # g = x.T @ (p - y)
        grad_weights = x.T @ (probs - y)
        
        # Compute gradient for bias
        # g_b = sum(p - y)
        grad_bias = jnp.sum(probs - y)
        
        # Compute Hessian diagonal for weights
        # h_diag = sum(x^2 * p * (1-p), axis=0)
        # Need to ensure correct broadcasting by reshaping probs
        p_times_1mp = probs * (1 - probs)  # Shape (batch_size,)
        
        # Reshape to allow proper broadcasting with x^2
        p_times_1mp = p_times_1mp[:, jnp.newaxis]  # Shape (batch_size, 1)
        
        # Now multiply element-wise and sum over the batch dimension
        hess_diag_weights = jnp.sum(x**2 * p_times_1mp, axis=0)  # Shape (n_features,)
        
        # Compute Hessian diagonal for bias
        # h_b = sum(p * (1-p))
        hess_diag_bias = jnp.sum(probs * (1 - probs))
        
        # Combine gradients and Hessian diagonals
        gradient = jnp.concatenate([grad_weights, jnp.array([grad_bias])])
        hessian_diag = jnp.concatenate([hess_diag_weights, jnp.array([hess_diag_bias])])
        
        return gradient, hessian_diag
    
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
        
        # Clip parameters for numerical stability
        params = jnp.clip(params, -20.0, 20.0)
        
        x, y = data_batch
        
        # Compute function value using the stable form
        fn_val = self.neg_log_lik(params, x, y)
        self.check_numerical_stability(fn_val, "fn_val")
        
        # Compute gradient and Hessian diagonal using analytical formulas
        fn_grad, fn_hessian_diag = self.stats(params, x, y)
        self.check_numerical_stability(fn_grad, "fn_grad")
        self.check_numerical_stability(fn_hessian_diag, "fn_hessian_diag")
        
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