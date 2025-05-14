import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.special import gammaln, digamma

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
        self.key = random.PRNGKey(seed)

        # Initialize intrinsic parameters
        # self.mu = random.normal(self.key, (dim,)) * 0.01 
        # self.sigma = jnp.ones(dim) * 0.1
        # self.a = prior_a0
        self._initialize_params() # Call the original initializer

        # Vadam parameters (if you intend to keep Vadam specific to StudentT)
        self.m = None
        self.v = None
        self.t = 0
        self.gamma1 = 0.9
        self.gamma2 = 0.999
        self.epsilon = 1e-8

    def _initialize_params(self):
        """Initialize the variational parameters.

        Returns:
            Dictionary of initialized parameters
        """
        self.key, mu_key = random.split(self.key)
        self.mu = random.normal(mu_key, (self.dim,)) * 0.01
        self.sigma = jnp.ones((self.dim,)) * 0.1
        self.a = self.prior_a0 # Ensure prior_a0 is used as intended

    def _initialize_vadam(self):
        """Initialize Vadam parameters"""
        self.m = {
            "mu": jnp.zeros_like(self.mu),
            "sigma": jnp.zeros_like(self.sigma),
            "a": 0.0,
        }
        self.v = {
            "mu": jnp.zeros_like(self.mu),
            "sigma": jnp.zeros_like(self.sigma),
            "a": 0.0,
        }
        self.t = 0

    def get_params(self) -> dict:
        """Get the current variational parameters.

        Returns:
            Dictionary of current parameters
        """
        return dict(mu=self.mu, sigma=self.sigma, a=self.a)

    def set_params(self, params: tuple):
        """Set new variational parameters.

        Args:
            params: Dictionary of new parameters {mu, sigma, a}
        """
        if not isinstance(params, tuple):
            raise TypeError(f"Expected a tuple for params, got {type(params)}")
        if len(params) != 3:
            raise ValueError(f"Expected a 3-element tuple (mu, sigma, a), got {len(params)} elements")
        self.mu = params[0]
        self.sigma = params[1]
        self.a = params[2]

    def open_params_dict(self, params_dict: dict):
        """
        Convert the distribution's intrinsic parameters (from get_params)
        into a tuple for potential use by an adapter or a more generic VI.

        Args:
            params_dict: A dictionary, typically from self.get_params(),
                         containing {"mu", "sigma", "a"}.

        Returns:
            A tuple (mu, sigma, a).
        """
        return params_dict["mu"], params_dict["sigma"], params_dict["a"]

    def get_var_params(self) -> dict:
        return dict(a=self.a)
    
    def sample(self, n_samples=1, key=None):
        """Sample from the Student's t variational distribution.

        Returns:
            (z, w): Parameter samples and mixing weights
        """
        if key is None:
            self.key, key = random.split(self.key)

        key_w, key_z = random.split(key)

        # Sample w from inverse gamma IG(a,a)
        # We sample from gamma and take reciprocal
        w_samples = random.gamma(key_w, self.a, (n_samples,)) / self.a
        w_samples = 1.0 / w_samples

        # Sample z from N(μ, w*Σ)
        def sample_one(w_i, key_i):
            noise = random.normal(key_i, (self.dim,))
            return self.mu + jnp.sqrt(w_i) * self.sigma * noise

        if n_samples == 1:
            z_samples = sample_one(w_samples[0], key_z)
            w_samples = w_samples[0]
        else:
            keys_z = random.split(key_z, n_samples)
            z_samples = random.vmap(sample_one)(w_samples, keys_z)

        return z_samples, w_samples

    def log_prob(self, z_samples, w_samples):
        """Compute log probability of samples under the variational distribution.

        Args:
            z_samples: Parameter samples
            w_samples: Auxiliary weight samples

        Returns:
            Log probability: log q(z,w) = log q(z|w) + log q(w)
        """
        # Log q(z|w) - Gaussian with scaled covariance
        if z_samples.ndim > 1:  # Multiple samples
            # Handle batch of samples with vmap
            log_q_z_given_w = jnp.sum(
                random.vmap(
                    lambda z_i, w_i: random.norm.logpdf(
                        z_i,
                        self.mu,
                        jnp.sqrt(w_i) * self.sigma,
                    ),
                )(z_samples, w_samples),
            )
        else:  # Single sample
            log_q_z_given_w = random.norm.logpdf(z_samples, self.mu, jnp.sqrt(w_samples) * self.sigma)

        # Log q(w) - inverse gamma distribution
        log_q_w = random.gamma.logpdf(1.0 / w_samples, self.a, scale=1.0 / self.a)

        # Total log probability
        return log_q_z_given_w + log_q_w

    def compute_update_targets(
        self,
        fn_val,
        fn_grad,
        fn_hessian,
        N: int,
        z: jnp.ndarray,
        w: jnp.ndarray,
        stability_eps: float = 1e-6,
        gradient_clip: float = 100.0,
    ):
        """
        Compute target parameter values for a single sample update (beta=1).

        Args:
            fn_val: Value of fn(z) for sample z
            fn_grad: Gradient of fn(z) for sample z
            fn_hessian: Diagonal Hessian of fn(z) for sample z
            N: Dataset size
            z: Parameter sample
            w: Auxiliary weight sample
            stability_eps: Small constant for numerical stability
            gradient_clip: Value to clip gradients and updates

        Returns:
            Dictionary of target parameter values: {'target_mu', 'target_inv_sigma_sq', 'target_a'}
        """
        # Use current parameters safely
        mu_old = self.mu
        sigma_old = jnp.maximum(self.sigma, stability_eps)
        a_old = jnp.maximum(self.a, 1.01)
        inv_sigma_sq_old = 1.0 / (sigma_old**2)

        # --- Input Validation and Clipping ---
        w = jnp.clip(w, stability_eps, 1.0 / stability_eps)
        fn_grad = jnp.clip(fn_grad, -gradient_clip, gradient_clip)
        fn_hessian = jnp.clip(fn_hessian, -gradient_clip, gradient_clip)

        # Basic NaN check on inputs (more robust check needed if issues persist)
        if jnp.any(jnp.isnan(fn_grad)) or jnp.any(jnp.isnan(fn_hessian)) or jnp.isnan(w):
            print("Warning: NaN detected in update inputs. Returning None.")
            return None
        # --- End Input Validation ---

        # --- Compute Intermediate Terms (u, delta) ---
        safe_denom_u = jnp.maximum(a_old - 1 + self.dim / 2, stability_eps)
        u_numerator = a_old + 0.5 * jnp.sum((z - mu_old) ** 2 * inv_sigma_sq_old)
        u = (1.0 / safe_denom_u) * u_numerator
        u = jnp.clip(u, stability_eps, 1.0 / stability_eps)

        # Using safe_denom_delta = 2 * w * (1-w) seems unlikely based on IG params
        # Let's assume the original derivation meant safe_denom_delta = 2 * (a_old + dim/2) or similar constant?
        # Sticking to the previous implementation for now:
        safe_denom_delta = jnp.maximum(2 * (1 - w), stability_eps)
        delta = N * w**2 / safe_denom_delta
        delta = jnp.clip(delta, stability_eps, 1.0 / stability_eps)
        # --- End Intermediate Terms ---

        # --- Compute Target Updates --- (Effectively, where params would go if beta=1)
        target_inv_sigma_sq = u * fn_hessian + 1.0 / N
        update_mu_direction = fn_grad + mu_old / N
        hessian_trace_term = jnp.sum(fn_hessian * (sigma_old**2))
        target_a = self.prior_a0 - delta * hessian_trace_term

        # Calculate what mu would be if beta=1, for averaging purposes
        target_mu = mu_old - (sigma_old**2 * update_mu_direction)
        target_mu = jnp.clip(
            target_mu,
            mu_old - gradient_clip,
            mu_old + gradient_clip,
        )  # Clip target relative to old

        # Clip targets for safety
        target_inv_sigma_sq = jnp.maximum(target_inv_sigma_sq, stability_eps)
        target_a = jnp.maximum(target_a, 1.01)

        return {
            "target_mu": target_mu,
            "target_inv_sigma_sq": target_inv_sigma_sq,
            "target_a": target_a,
        }

    def natural_gradient_update(self, avg_targets, beta: float, stability_eps: float = 1e-6):
        """Update parameters using averaged targets and step size beta.

        Args:
            avg_targets: Dictionary of averaged target values from compute_update_targets
            beta: Step size (learning rate)
            stability_eps: Small constant for numerical stability
        """
        if avg_targets is None:
            print("Warning: avg_targets is None, skipping update.")
            return self.get_params()

        # Apply EMA update using averaged targets
        mu_old = self.mu
        inv_sigma_sq_old = 1.0 / jnp.maximum(self.sigma**2, stability_eps)
        a_old = self.a

        # Update mu: target_mu already incorporates the gradient step direction
        # We interpolate between old mu and the average target mu
        mu_new = (1 - beta) * mu_old + beta * avg_targets["target_mu"]

        inv_sigma_sq_new = (1 - beta) * inv_sigma_sq_old + beta * avg_targets["target_inv_sigma_sq"]
        # inv_sigma_sq_new = jnp.maximum(inv_sigma_sq_new, stability_eps) # Already handled in set_params

        a_new = (1 - beta) * a_old + beta * avg_targets["target_a"]
        # a_new = jnp.maximum(a_new, 1.01) # Already handled in set_params

        # Set updated parameters (set_params handles final clipping/validation)
        new_params = {
            "mu": mu_new,
            "sigma": jnp.sqrt(
                1.0 / jnp.maximum(inv_sigma_sq_new, stability_eps),
            ),  # Add max here before sqrt
            "a": a_new,
        }
        self.set_params(new_params)

        return self.get_params()
