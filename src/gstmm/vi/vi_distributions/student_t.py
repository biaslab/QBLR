import jax
import jax.numpy as jnp
from gstmm.vi.base import VariationalDistribution

class StudentTDistribution(VariationalDistribution):
    """
    Student's t variational distribution implemented as scale-mixture of Gaussians
    with specific natural gradient update as per Lin et al.
    """
    
    def __init__(self, dim, prior_a0=3.0, seed=0):
        """
        Initialize Student's t variational distribution
        
        Args:
            dim: Dimension of the parameter space
            prior_a0: Shape parameter for the Student's t prior
            seed: Random seed for reproducibility
        """
        self.dim = dim
        self.prior_a0 = prior_a0
        self.rng = jax.random.PRNGKey(seed)
        
        # Initialize variational parameters
        self._initialize_params()
    
    def _initialize_params(self):
        """Initialize the variational parameters"""
        # Mean vector
        self.rng, mu_key = jax.random.split(self.rng)
        self.mu = jax.random.normal(mu_key, (self.dim,)) * 0.1
        
        # Diagonal covariance matrix (stored as std deviations for numerical stability)
        self.sigma = jnp.ones((self.dim,))
        
        # Shape parameter (must be > 1 to ensure variance exists)
        self.a = 2.0
    
    def get_params(self):
        """Get the current variational parameters"""
        return {
            'mu': self.mu,
            'sigma': self.sigma,
            'a': self.a
        }
    
    def set_params(self, params):
        """Set new variational parameters"""
        self.mu = params['mu']
        self.sigma = params['sigma']
        self.a = params['a']
    
    def sample(self, n_samples=1, key=None):
        """
        Sample from the Student's t variational distribution
        
        Returns:
            (z, w): Parameter samples and mixing weights
        """
        if key is None:
            self.rng, key = jax.random.split(self.rng)
        
        key_w, key_z = jax.random.split(key)
        
        # Sample w from inverse gamma IG(a,a)
        # We sample from gamma and take reciprocal
        w_samples = jax.random.gamma(key_w, self.a, (n_samples,)) / self.a
        w_samples = 1.0 / w_samples
        
        # Sample z from N(μ, w*Σ)
        def sample_one(w_i, key_i):
            noise = jax.random.normal(key_i, (self.dim,))
            return self.mu + jnp.sqrt(w_i) * self.sigma * noise
        
        if n_samples == 1:
            z_samples = sample_one(w_samples[0], key_z)
            w_samples = w_samples[0]
        else:
            keys_z = jax.random.split(key_z, n_samples)
            z_samples = jax.vmap(sample_one)(w_samples, keys_z)
        
        return z_samples, w_samples
    
    def log_prob(self, samples):
        """
        Compute log probability of samples under the variational distribution
        
        Args:
            samples: Tuple of (z, w) samples
            
        Returns:
            Log probability: log q(z,w) = log q(z|w) + log q(w)
        """
        z, w = samples
        
        # Log q(z|w) - Gaussian with scaled covariance
        if z.ndim > 1:  # Multiple samples
            # Handle batch of samples with vmap
            log_q_z_given_w = jax.vmap(lambda z_i, w_i: jnp.sum(
                jax.scipy.stats.norm.logpdf(z_i, self.mu, jnp.sqrt(w_i) * self.sigma)
            ))(z, w)
        else:  # Single sample
            log_q_z_given_w = jnp.sum(
                jax.scipy.stats.norm.logpdf(z, self.mu, jnp.sqrt(w) * self.sigma)
            )
        
        # Log q(w) - inverse gamma distribution
        log_q_w = jax.scipy.stats.gamma.logpdf(1.0/w, self.a, scale=1.0/self.a)
        
        # Total log probability
        return log_q_z_given_w + log_q_w
    
    def natural_gradient_update(self, fn_val, fn_grad, fn_hessian, N, beta, sample=None):
        """
        Update parameters using natural gradient as per Lin et al.
        
        Args:
            fn_val: Value of fn(z) = -log p(Dn|z)
            fn_grad: Gradient of fn(z)
            fn_hessian: Hessian of fn(z) or approximation
            N: Dataset size
            beta: Step size
            sample: Optional (z, w) sample to use
            
        Returns:
            Updated parameters
        """
        # If sample not provided, use a fresh one
        if sample is None:
            z, w = self.sample()
        else:
            z, w = sample
        
        # Compute the pre-multiplier u as defined in the paper
        u = 1.0 / (self.a - 1 + self.dim/2) * (self.a + 0.5 * jnp.sum((z - self.mu)**2 / (self.sigma**2)))
        
        # Compute delta term
        delta = N * w**2 / (2 * (1 - w))
        
        # Update Σ^(-1) - equation (19)
        inv_sigma_sq = 1.0 / (self.sigma**2)
        inv_sigma_sq_new = (1 - beta) * inv_sigma_sq + beta * (u * fn_hessian + 1.0 / N)
        
        # Ensure numerical stability
        inv_sigma_sq_new = jnp.maximum(inv_sigma_sq_new, 1e-5)
        
        # Update μ - equation (20)
        mu_new = self.mu - beta * (self.sigma**2 * (fn_grad + self.mu / N))
        
        # Update a - equation (21)
        hessian_trace = jnp.sum(fn_hessian * (self.sigma**2))
        a_new = (1 - beta) * self.a + beta * (self.prior_a0 - delta * hessian_trace)
        
        # Ensure a > 1 to keep the variance of q(z) finite
        a_new = jnp.maximum(a_new, 1.01)
        
        # Set updated parameters
        self.set_params({
            'mu': mu_new,
            'sigma': jnp.sqrt(1.0 / inv_sigma_sq_new),
            'a': a_new
        })
        
        return self.get_params()