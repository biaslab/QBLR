from functools import partial
import jax
import jax.numpy as jnp
import jax.scipy.stats
from jax import random, lax
from jax.scipy.special import digamma, gammaln

from gstmm.vi.base import VariationalDistribution


class StudentTDistribution(VariationalDistribution):
    """
    Student's t variational distribution implemented as scale-mixture of Gaussians
    with specific natural gradient update as per Lin et al.
    """

    grad_sign = +1  # Use positive gradient/Hessian for NG updates
    kl_sign = 1  # Use negative KL divergence for NG updates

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
        self._initialize_params()  # Call the original initializer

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
        self.a = jnp.maximum(self.prior_a0, 1.1)  # Ensure a >= 1.1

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
            raise ValueError(
                f"Expected a 3-element tuple (mu, sigma, a), got {len(params)} elements"
            )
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

    def pack_params_dict(self, params_tuple: tuple) -> dict:
        """
        Convert a tuple of parameters (mu, sigma, a) into a dictionary.

        Args:
            params_tuple: A tuple (mu, sigma, a).

        Returns:
            A dictionary {"mu": mu, "sigma": sigma, "a": a}.
        """
        if not isinstance(params_tuple, tuple) or len(params_tuple) != 3:
            raise ValueError("Expected a 3-element tuple (mu, sigma, a) for pack_params_dict")
        return {"mu": params_tuple[0], "sigma": params_tuple[1], "a": params_tuple[2]}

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
        # w_samples = random.gamma(key_w, self.a, (n_samples,)) / self.a
        # w_samples = 1.0 / w_samples
        # Corrected: w ~ Gamma(a,1)
        w_samples = random.gamma(key_w, self.a, shape=(n_samples,))

        # Sample z from N(μ, w*Σ)
        def sample_one(w_i, key_i):
            noise = random.normal(key_i, (self.dim,))
            # return self.mu + jnp.sqrt(w_i) * self.sigma * noise # Original incorrect scaling
            # Corrected scaling: variance = Sigma / w
            return self.mu + (self.sigma / jnp.sqrt(jnp.maximum(w_i, 1e-8))) * noise

        if n_samples == 1:
            z_samples = sample_one(w_samples[0], key_z)
            w_samples = w_samples[0]
        else:
            keys_z = random.split(key_z, n_samples)
            z_samples = jax.vmap(sample_one)(w_samples, keys_z)

        return z_samples, w_samples

    @partial(jax.jit, static_argnums=(0, 4))  # JIT with static n_samples for optimal performance
    def sample_with_params(
        self,
        mu: jnp.ndarray,
        sigma: jnp.ndarray,
        a: float,
        n_samples: int = 1,
        key: random.PRNGKey = None,
    ):
        """
        Sample from the Student's t distribution with given parameters.
        Pure function optimized for JAX with consistent shapes.

        Args:
            mu: Mean parameter
            sigma: Scale parameter (std dev)
            a: Shape parameter
            n_samples: Number of samples to generate (static for JIT)
            key: PRNG key for sampling

        Returns:
            Tuple of (z_samples, w_samples)
            - z_samples: Parameter samples of shape (n_samples, dim) - ALWAYS leading axis
            - w_samples: Auxiliary weight samples of shape (n_samples,) - ALWAYS leading axis
        """
        if key is None:
            raise ValueError("PRNGKey must be provided for sample_with_params")

        key_w, key_z = random.split(key)
        dim = mu.shape[0]

        # FIXED: Always keep leading sample axis - no branching on n_samples!
        # Sample w from Gamma(a,1) - shape always (n_samples,)
        w_samples = random.gamma(key_w, a, shape=(n_samples,))
        
        # ADVANCED OPTIMIZATION: Stability tricks for better performance
        # 1. Clip once outside the computation (avoid repeated jnp.maximum)
        w_safe = jnp.maximum(w_samples, 1e-8)
        # 2. Use lax.rsqrt for better numerical stability and performance
        rsqrt_w = jax.lax.rsqrt(w_safe)  # More efficient than 1/sqrt
        
        # Sample z using optimized vectorized approach - shape always (n_samples, dim)
        eps = random.normal(key_z, (n_samples, dim))  # Vectorized noise
        z_samples = mu[None, :] + (sigma[None, :] * rsqrt_w[:, None]) * eps
        
        return z_samples, w_samples

    def log_prob(self, z_samples, w_samples):
        """
        Compute the log probability log q(z, w) = log q(z|w) + log q(w).

        Args:
            z_samples: Samples of z, shape (n_samples, dim) or (dim,)
            w_samples: Samples of w, shape (n_samples,) or scalar

        Returns:
            Log probability of the samples.
        """
        # Ensure w_samples is at least 1D for vmap compatibility if needed
        # if isinstance(w_samples, (float, int)) or (hasattr(w_samples, 'ndim') and w_samples.ndim == 0):
        #     w_samples = jnp.array([w_samples])

        # Log q(z|w) - Gaussian with scaled covariance
        if z_samples.ndim > 1:  # Multiple samples
            log_q_z_given_w = jnp.sum(
                jax.vmap(
                    lambda z_i, w_i: jax.scipy.stats.multivariate_normal.logpdf(
                        z_i,
                        self.mu,
                        jnp.diag(
                            self.sigma**2 / w_i
                        ),  # Covariance matrix for N(z_i | mu, sigma^2/w_i * I)
                    ),
                )(z_samples, w_samples),
            )
        else:  # Single sample
            log_q_z_given_w = jnp.sum(
                jax.scipy.stats.multivariate_normal.logpdf(
                    z_samples,
                    self.mu,
                    jnp.diag(
                        self.sigma**2 / w_samples
                    ),  # Covariance matrix for N(z | mu, sigma^2/w * I)
                ),
            )

        # Log q(w) - inverse gamma distribution
        # Inverse Gamma IG(a,b) is equivalent to Gamma(a, 1/b) for 1/w
        # So w ~ IG(a,b) means 1/w ~ Gamma(a, 1/b)
        # Here, our 'a' parameter for Student-T is nu/2, and 'b' is also nu/2 for standard Student-T.
        # The pdf of w ~ IG(nu/2, nu/2) is w^-(nu/2 -1) * exp(-nu/(2w))
        # The pdf of 1/w ~ Gamma(nu/2, nu/2)
        # jax.scipy.stats.gamma.logpdf(x, a, loc=0, scale=1) takes 'a' as shape, 'scale' as 1/rate
        # So for 1/w ~ Gamma(self.a, self.a), we use shape=self.a, scale=1/self.a
        # Corrected: w ~ Gamma(a,1), so scale=1.0 for jax.scipy.stats.gamma
        log_q_w = jax.scipy.stats.gamma.logpdf(w_samples, a=self.a, scale=1.0)

        # Sum over samples if w_samples was a batch
        if hasattr(w_samples, "ndim") and w_samples.ndim > 0 and w_samples.shape[0] > 1:
            log_q_w = jnp.sum(log_q_w)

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
        a_old = jnp.maximum(self.a, 1.1)  # Ensure a_old >= 1.1
        inv_sigma_sq_old = 1.0 / (sigma_old**2)

        # --- Input Validation and Clipping ---
        w = jnp.clip(w, 1e-6, 1e2)  # Corrected clipping for w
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
        # safe_denom_delta = jnp.maximum(2 * (1 - w), stability_eps)
        # Corrected as per user suggestion:
        safe_denom_delta = jnp.maximum(2 * w * (1.0 - w), stability_eps)
        delta = N * w**2 / safe_denom_delta  # Effectively N * w / (2 * (1-w))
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
        target_a = jnp.maximum(target_a, 1.1)  # Corrected clipping for target_a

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
        a_old = jnp.maximum(self.a, 1.1)  # Ensure a_old >= 1.1

        # Update mu: target_mu already incorporates the gradient step direction
        # We interpolate between old mu and the average target mu
        mu_new = (1 - beta) * mu_old + beta * avg_targets["target_mu"]

        inv_sigma_sq_new = (1 - beta) * inv_sigma_sq_old + beta * avg_targets["target_inv_sigma_sq"]
        # inv_sigma_sq_new = jnp.maximum(inv_sigma_sq_new, stability_eps) # Already handled in set_params

        a_new = (1 - beta) * a_old + beta * avg_targets["target_a"]
        # a_new = jnp.maximum(a_new, 1.01) # Already handled in set_params -> now handled before set_params
        a_new = jnp.maximum(a_new, 1.1)  # Ensure a_new >= 1.1

        # Set updated parameters (set_params handles final clipping/validation)
        new_params_dict = {
            "mu": mu_new,
            "sigma": jnp.sqrt(
                1.0 / jnp.maximum(inv_sigma_sq_new, stability_eps),
            ),  # Add max here before sqrt
            "a": a_new,
        }
        # self.set_params(new_params) # Original call with dict
        # Corrected: set_params expects a tuple
        self.set_params((new_params_dict["mu"], new_params_dict["sigma"], new_params_dict["a"]))

        return self.get_params()

    @partial(jax.jit, static_argnums=(0,))  # JIT compile for hot path speedup! (only self is static)
    def compute_update_targets_with_params(
        self,
        mu_curr: jnp.ndarray,  # Current mu
        sigma_curr: jnp.ndarray,  # Current sigma
        a_curr: float,  # Current a
        f_vals: jnp.ndarray,  # fn(z) for a batch of S samples (S,)
        grad_f: jnp.ndarray,  # Gradient of fn(z) for each sample (S, D)
        hess_f: jnp.ndarray,  # Diagonal Hessian of fn(z) for each sample (S, D)
        N: int,  # Total dataset size
        z_batch: jnp.ndarray,  # Parameter samples (S, D)
        Lambda_batch: jnp.ndarray,  # Auxiliary data from sampling, will be w_samples (S,)
        stability_eps: float = 1e-6,
        gradient_clip: float = 100.0,
    ):
        """
        Compute target parameter values for natural gradient update, JIT-compatible version.
        This method is designed to be vmapped if called with batches of z_batch and Lambda_batch.
        However, the NaturalGradientVI vmaps the call to model.compute_fn_with_derivatives,
        so this function will receive batches for f_vals, grad_f, hess_f, z_batch, Lambda_batch.
        The targets should be calculated based on these batches (e.g. by taking means).

        Args:
            mu_curr: Current mean parameter
            sigma_curr: Current sigma parameter
            a_curr: Current a parameter
            f_vals: Values of fn(z) for each sample in the batch (S,)
            grad_f: Gradients of fn(z) for each sample (S, D)
            hess_f: Diagonal Hessians of fn(z) for each sample (S, D)
            N: Total dataset size
            z_batch: Batch of parameter samples z (S, D)
            Lambda_batch: Batch of auxiliary weight samples w (S,). Renamed for generic VI interface.
            stability_eps: Small constant for numerical stability
            gradient_clip: Value to clip gradients and updates

        Returns:
            Dictionary of target parameter values: {'target_mu', 'target_inv_sigma_sq', 'target_a'}
        """
        w_batch = Lambda_batch  # For clarity, as Lambda_batch is w_samples for StudentT

        # Ensure current parameters are stable
        mu_stable = mu_curr  # mu is generally stable
        sigma_stable = jnp.maximum(sigma_curr, stability_eps)
        a_stable = jnp.maximum(a_curr, 1.1)  # Ensure a_stable >= 1.1
        inv_sigma_sq_stable = 1.0 / (sigma_stable**2)

        # --- Input Validation and Clipping for batch data ---
        w_batch = jnp.clip(w_batch, 1e-6, 1e2)  # Corrected clipping for w_batch
        grad_f = jnp.clip(grad_f, -gradient_clip, gradient_clip)  # (S,D)
        hess_f = jnp.clip(hess_f, -gradient_clip, gradient_clip)  # (S,D)

        # --- Compute Averaged Intermediate Terms (u, delta) over the batch ---
        # u_s = (1/ (a-1+D/2)) * (a + 0.5 * sum_d ((z_sd - mu_d)/sigma_d)^2)
        # E_q[u] is needed for some updates.
        # The natural gradient paper by Lin (A.30) uses E_q[1/w] and E_q[z_i/w_i]
        # This corresponds to taking expectations over q(w) and q(z|w).
        # The terms here match the original single-sample `compute_update_targets`.
        # We need to average the effect of these terms over the S samples.

        # OPTIMIZED: Compute reciprocal ONCE, then use multiplication (faster than division)
        # This replaces 3 separate division operations with 1 reciprocal + multiplications
        inv_w_batch = 1.0 / w_batch  # Single reciprocal computation: (S,)
        inv_w_expanded = inv_w_batch[:, None]  # Broadcast shape: (S,1)
        
        # For target_inv_sigma_sq: E_q[ (fn_hessian_d / w_s) ] + 1/N (element-wise for d)
        # Use multiplication instead of division (OPTIMIZED)
        avg_hess_div_w = jnp.mean(hess_f * inv_w_expanded, axis=0)  # (S,D) * (S,1) -> (S,D) -> (D,)
        target_inv_sigma_sq = avg_hess_div_w + (
            self.prior_a0 / (N * a_stable)
        )  # Regularizer from Lin A.30 for 1/sigma^2
        
        # For target_mu: E_q[ (fn_grad_d / w_s) ] + mu_d / (N * w_s)
        # Lin A.30: E_q[1/w_s grad_d] + E_q[1/w_s] mu_d/N
        # Use multiplication instead of division (OPTIMIZED)
        avg_grad_div_w = jnp.mean(grad_f * inv_w_expanded, axis=0)  # (S,D) * (S,1) -> (S,D) -> (D,)
        avg_inv_w = jnp.mean(inv_w_batch, axis=0)  # (S,) -> scalar
        # Original code: update_mu_direction = fn_grad + mu_old / N. Averaged: avg(fn_grad) + mu_curr/N.
        # Lin (A.30): target_mu_d = mu_d - sigma_d^2 * ( E[grad_d/w] + E[1/w] * mu_d / N )
        # This is a target for mu, not an update direction for d_mu.
        target_mu = mu_stable - sigma_stable**2 * (avg_grad_div_w + avg_inv_w * mu_stable / N)

        # For target_a (alpha in Lin's paper)
        # Lin A.30: target_alpha = alpha_0/N + (1 - 1/N)alpha - (1/2)E_q[sum_d H_dd sigma_d^2]
        # This is a direct update to 'a'.
        # hess_f is diagonal, sum_d H_dd sigma_d^2 is sum(hess_f * sigma_stable**2, axis=1) which is (S,)
        sum_H_ss_sigmasq = jnp.sum(hess_f * sigma_stable[None, :] ** 2, axis=1)  # (S,)
        avg_sum_H_ss_sigmasq = jnp.mean(sum_H_ss_sigmasq, axis=0)  # scalar
        target_a = self.prior_a0 / N + (1 - 1 / N) * a_stable - 0.5 * avg_sum_H_ss_sigmasq

        # Clipping targets for stability
        target_mu = jnp.clip(target_mu, mu_stable - gradient_clip, mu_stable + gradient_clip)
        target_inv_sigma_sq = jnp.maximum(target_inv_sigma_sq, stability_eps)
        target_a = jnp.maximum(target_a, 1.1)  # Ensure target_a >= 1.1

        return {
            "target_mu": target_mu,
            "target_inv_sigma_sq": target_inv_sigma_sq,  # This is target for 1/sigma^2
            "target_a": target_a,
        }

    @partial(jax.jit, static_argnums=(0,))  # JIT compile for hot path speedup!
    def compute_updated_params(
        self,
        mu_curr: jnp.ndarray,  # Current mu
        sigma_curr: jnp.ndarray,  # Current sigma
        a_curr: float,  # Current a
        targets: dict,  # Dictionary from compute_update_targets_with_params
        beta: float,  # Learning rate
        stability_eps: float = 1e-6,
    ):
        """
        Compute updated parameters based on targets and learning rate (beta).
        This is a JIT-compatible pure function.

        Args:
            mu_curr: Current mean parameter
            sigma_curr: Current sigma parameter
            a_curr: Current a parameter
            targets: Dictionary containing target values:
                     {'target_mu', 'target_inv_sigma_sq', 'target_a'}
            beta: Learning rate / step size
            stability_eps: Small constant for numerical stability

        Returns:
            Tuple of updated parameters: (mu_new, sigma_new, a_new)
        """
        # Extract targets
        target_mu = targets["target_mu"]
        target_inv_sigma_sq = targets["target_inv_sigma_sq"]
        target_a = targets["target_a"]

        # Ensure current parameters are stable for update calculation
        mu_stable = mu_curr
        sigma_stable = jnp.maximum(sigma_curr, stability_eps)
        a_stable = jnp.maximum(a_curr, 1.1)  # Ensure a_stable >= 1.1
        inv_sigma_sq_stable = 1.0 / (sigma_stable**2)

        # Update mu: standard gradient descent step towards target_mu
        # target_mu is already the direct target, not a gradient.
        mu_new = (1 - beta) * mu_stable + beta * target_mu

        # Update sigma (via 1/sigma^2)
        # target_inv_sigma_sq is the target for 1/sigma^2
        inv_sigma_sq_new = (1 - beta) * inv_sigma_sq_stable + beta * target_inv_sigma_sq
        inv_sigma_sq_new = jnp.maximum(inv_sigma_sq_new, stability_eps)  # Ensure positivity
        sigma_new = 1.0 / jnp.sqrt(inv_sigma_sq_new)

        # Update a: standard gradient descent step towards target_a
        # target_a is already the direct target for 'a'
        a_new = (1 - beta) * a_stable + beta * target_a
        a_new = jnp.clip(a_new, 1.1, None)  # Ensure a_new >= 1.1 and no upper bound

        # Clip for final parameter stability (optional, as targets were also clipped)
        # mu_new = jnp.clip(mu_new, -100.0, 100.0) # Example clip range
        # sigma_new = jnp.clip(sigma_new, stability_eps, 100.0)
        # a_new = jnp.clip(a_new, stability_eps, 100.0)

        return mu_new, sigma_new, a_new
