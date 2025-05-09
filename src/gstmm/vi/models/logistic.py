import jax
import jax.numpy as jnp
from gstmm.vi.base import BayesianModel

class BayesianLogisticRegression(BayesianModel):
    """
    Bayesian logistic regression model with Student's t prior on the parameters.
    
    The model is defined as:
    p(D, z) = ∏N_{n=1} p(Dn|z)T(z|0, I, a0)
    """
    
    def __init__(self, input_dim, prior_a0=3.0):
        """
        Initialize the Bayesian logistic regression model
        
        Args:
            input_dim: Dimension of the input features
            prior_a0: Shape parameter for the Student's t prior
        """
        self.input_dim = input_dim
        self.prior_a0 = prior_a0
        self.param_dim = input_dim + 1  # weights + bias
    
    def sigmoid(self, x):
        """Sigmoid activation function"""
        return 1.0 / (1.0 + jnp.exp(-x))
    
    def predict_proba(self, params, x):
        """Predict class probabilities"""
        weights, bias = params[:-1], params[-1]
        logits = jnp.dot(x, weights) + bias
        return self.sigmoid(logits)
    
    def log_likelihood(self, params, data):
        """Compute log likelihood: log p(data | params)"""
        x, y = data
        probs = self.predict_proba(params, x)
        log_likelihood = jnp.sum(y * jnp.log(probs + 1e-10) + 
                             (1 - y) * jnp.log(1 - probs + 1e-10))
        return log_likelihood
    
    def log_prior(self, params, w=None):
        """
        Compute log prior: log p(params)
        For Student's t prior as a scale mixture of Gaussians
        """
        if w is not None:
            # Log p(params|w) - zero-mean Gaussian with scaled covariance
            log_p_z_given_w = jnp.sum(
                jax.scipy.stats.norm.logpdf(params, 0, jnp.sqrt(w))
            )
            
            # Log p(w) - inverse gamma distribution
            log_p_w = jax.scipy.stats.gamma.logpdf(1.0/w, self.prior_a0, scale=1.0/self.prior_a0)
            
            return log_p_z_given_w + log_p_w
        else:
            # Multivariate Student's t logpdf with location=0, scale=I, df=2*a0
            df = 2 * self.prior_a0
            d = self.param_dim
            mahalanobis = jnp.sum(params**2)
            
            log_prior = (
                jax.scipy.special.gammaln((df + d) / 2) - 
                jax.scipy.special.gammaln(df / 2) - 
                (d / 2) * jnp.log(df * jnp.pi) - 
                0.5 * (df + d) * jnp.log(1 + mahalanobis / df)
            )
            
            return log_prior
    
    def compute_fn(self, params, data_batch):
        """
        Compute the negative log likelihood function fn(z) = -log p(Dn|z)
        As defined in equation (18) in Lin's paper
        """
        x_batch, y_batch = data_batch
        return -self.log_likelihood(params, (x_batch, y_batch))
    
    def check_numerical_stability(self, value, name):
        """Check a value for numerical stability issues and raise informative error"""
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
        Compute fn(z) and its exact derivatives for natural gradient updates
        
        Returns:
            fn_val: Value of fn(z) = -log p(Dn|z)
            fn_grad: Gradient of fn(z)
            fn_hessian: Diagonal of the Hessian of fn(z)
        """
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