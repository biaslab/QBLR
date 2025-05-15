import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.special import digamma  # trigamma via jax.scipy.special.polygamma(1, x)

from gstmm.vi.base import VariationalDistribution
from gstmm.vi.vi_distributions.utils import _F_times, pack, unpack


def mvdigamma(t, d):
    """
    Multivariate digamma function.

    Computes the sum of digamma(t + (1-i)/2) for i in 1:d.
    """
    return jnp.sum(digamma(t + (1 - jnp.arange(1, d + 1)) / 2))


def mvtrigamma(t, d):
    """
    Multivariate trigamma function.

    Computes the sum of trigamma(t + (1-i)/2) for i in 1:d.
    """
    return jnp.sum(jax.scipy.special.polygamma(1, t + (1 - jnp.arange(1, d + 1)) / 2))


class NormalWishartDistribution(VariationalDistribution):
    """
    Normal-Wishart variational distribution.

    The distribution is defined as:
    q(μ,Λ) = N(μ|m,(κΛ)^(-1)) * W(Λ|ν,Ψ)
    """

    grad_sign = 1  # Use negative gradient/Hessian for NG updates
    kl_sign = -1  # Use negative KL divergence for NG updates

    def __init__(
        self,
        dim,
        mu0=None,
        Psi0=None,
        kappa0=0.01,
        nu0=None,
        seed=0,
        clip_z=15.0,
        skip_horizontal_space_projection=False,
    ):
        """
        Initialize the Normal-Wishart distribution.

        Args:
            dim: Dimension of the parameter space
            mu0: Initial mean vector (default: zeros)
            Psi0: Initial scale matrix (default: identity)
            kappa0: Initial kappa value (default: 0.01)
            nu0: Initial nu value (default: dim + 3)
            seed: Random seed for PRNG (default: 0)
        """
        super().__init__()
        self.dim = dim
        self.kappa0 = kappa0
        self.nu0 = nu0 if nu0 is not None else dim + 3

        # Initialize parameters
        self.mu = mu0 if mu0 is not None else jnp.zeros(dim)
        self.Psi = Psi0 if Psi0 is not None else jnp.eye(dim)
        self.kappa = kappa0
        self.nu = self.nu0
        self.clip_z = clip_z
        self.skip_horizontal_space_projection = skip_horizontal_space_projection

        print(
            f"NormalWishartDistribution skip_horizontal_space_projection: {self.skip_horizontal_space_projection}"
        )

        # Initialize PRNG key
        self.prng = random.PRNGKey(seed)

        # Cache digamma values
        self._digamma_cache = digamma((self.nu + 1 - jnp.arange(1, dim + 1)) / 2)

    def sample(self, n_samples=1, key=None):
        """
        Sample from the Normal-Wishart distribution.

        Args:
            n_samples: Number of samples to generate
            key: PRNG key for sampling

        Returns:
            Tuple of (z, Lambda) samples, where:
            - z is of shape (n_samples, dim)
            - Lambda is of shape (n_samples, dim, dim)
        """
        # Get PRNG key
        if key is None:
            key = self.prng

        # Ensure key is a proper PRNGKey
        if hasattr(key, "shape") and key.shape != (2,):
            # If key is not a proper shape, generate a new one
            raise ValueError("Invalid key shape")

        key, sample_key = random.split(key)

        # Handle n_samples if it's a JAX array
        if isinstance(n_samples, jnp.ndarray):
            n_samples = int(n_samples.item())

        # Define function for single sample
        def single_sample(key):
            # Split key for Wishart and Normal sampling
            key1, key2, key3 = random.split(key, 3)

            # Sample from Wishart distribution
            Lambda = _wishart(key1, self.nu, self.Psi)

            # Add a tiny jitter *before* the inversion
            cov = jnp.linalg.inv(self.kappa * Lambda) + 1e-6 * jnp.eye(self.dim)

            # Sample from multivariate normal
            z = random.multivariate_normal(key2, mean=self.mu, cov=cov)

            # If the draw is bad (NaN/Inf) – resample once
            bad = jnp.isnan(z).any() | jnp.isinf(z).any()
            z = jax.lax.cond(
                bad,
                lambda _: random.normal(key3, (self.dim,)) * 0.01,  # tiny back-up draw
                lambda _: z,
                operand=None,
            )

            # Clip parameters to prevent extremely large values
            z = jnp.clip(z, -self.clip_z, self.clip_z)

            return z, Lambda

        # Handle single sample case
        if n_samples == 1:
            z, Lambda = single_sample(sample_key)
            # Add the missing sample dimension
            z = z[None, ...]  # (1, d)
            Lambda = Lambda[None, ...]  # (1, d, d)
            return z, Lambda

        # Handle multiple samples using vmap
        keys = random.split(sample_key, n_samples)
        z_samples, Lambda_samples = jax.vmap(single_sample)(keys)

        return z_samples, Lambda_samples

    def log_prob(self, samples):
        """Return log q(μ,Λ).  `samples` is tuple (mu, Lambda)."""
        mu, Lambda = samples
        d = self.dim

        # Handle both single and batch samples
        if mu.ndim == 1:  # Single sample
            # log Wishart density (up to constant)
            log_W = (
                0.5 * (self.nu - d - 1) * jnp.linalg.slogdet(Lambda)[1]
                - 0.5 * jnp.trace(self.Psi @ Lambda)
                - 0.5 * self.nu * _logdet_and_const(self.Psi, d)
            )
            # log Gaussian given Λ
            log_N = (
                -0.5 * d * jnp.log(2 * jnp.pi)
                + 0.5 * jnp.linalg.slogdet(self.kappa * Lambda)[1]
                - 0.5 * (mu - self.mu) @ (self.kappa * Lambda) @ (mu - self.mu)
            )
            return log_W + log_N
        else:  # Batch samples
            S = mu.shape[0]

            logdet_L = jnp.linalg.slogdet(Lambda)[1]  # (S,)

            # trace(Ψ Λ_s)  for every sample  s = 1 … S
            #   shape: Ψ (d,d)  with Λ (S,d,d)  →  (S,)
            trace_Psi_L = jnp.einsum("ij,sji->s", self.Psi, Lambda)

            log_W = (
                0.5 * (self.nu - d - 1) * logdet_L
                - 0.5 * trace_Psi_L
                - 0.5 * self.nu * _logdet_and_const(self.Psi, d)
            )

            diff = mu - self.mu  # (S,d)
            quad = jnp.einsum("si,sij,sj->s", diff, self.kappa * Lambda, diff)

            log_N = (
                -0.5 * d * jnp.log(2 * jnp.pi)
                + 0.5 * logdet_L
                + d * 0.5 * jnp.log(self.kappa)  # since Λ → κΛ
                - 0.5 * quad
            )

            return log_W + log_N  # (S,)

    def get_params(self) -> dict:
        return dict(mu=self.mu, Psi=self.Psi, kappa=self.kappa, nu=self.nu)

    def set_params(self, params: tuple):
        """Set new variational parameters.

        Args:
            params: Tuple of new parameters (mu, Psi, kappa, nu).
        """
        if not isinstance(params, tuple):
            raise TypeError(f"Expected a tuple for params, got {type(params)}")
        if len(params) != 4:
            raise ValueError(
                f"Expected a 4-element tuple (mu, Psi, kappa, nu), got {len(params)} elements"
            )

        self.mu = params[0]
        self.Psi = params[1]
        self.kappa = params[2]
        self.nu = params[3]

    def get_var_params(self) -> dict:
        return dict(kappa=self.kappa, nu=self.nu)

    def get_params_for_save(self):
        return dict(kappa=self.kappa, nu=self.nu)

    def open_params_dict(self, params):
        if isinstance(params, tuple):
            # If params is already a tuple (e.g., from self.get_params()), return it directly
            # Assuming it's in the correct order (mu, Psi, kappa, nu)
            if len(params) == 4:
                return params
            else:
                # This case should ideally not happen if get_params() is consistent
                raise ValueError("Input tuple to open_params_dict has incorrect length.")
        elif isinstance(params, dict):
            # If params is a dictionary, extract in the correct order
            return params["mu"], params["Psi"], params["kappa"], params["nu"]
        else:
            raise TypeError(f"Unsupported params type for open_params_dict: {type(params)}")

    def pack_params_dict(self, params):
        return dict(mu=params[0], Psi=params[1], kappa=params[2], nu=params[3])

    def compute_update_targets(
        self,
        f_vals,
        grad_f,
        hess_f,
        N,
        z_batch,
        Lambda_batch,
        add_prior=True,
    ):
        """Compute target parameter values for natural gradient update.

        Parameters
        ----------
        f_vals : array of shape (n_samples,)
            Function values at samples
        grad_f : array of shape (n_samples, dim)
            Gradients of function at samples
        hess_f : array of shape (n_samples, dim, dim)
            Hessians of function at samples
        N : int
            Total dataset size (for minibatch scaling)
        z_batch : array of shape (n_samples, dim)
            Batch of samples
        Lambda_batch : array of shape (n_samples, dim, dim)
            Batch of Lambda matrices
        key : PRNGKey, optional
            Random key for sampling. If None, uses self.prng
        add_prior : bool, optional
            Whether to add prior terms to the gradients, by default True

        Returns
        -------
        dict
            Dictionary containing:
                target_theta1: array of shape (dim,)
                target_theta2: array of shape (dim, dim)
                target_theta3: scalar
                target_theta4: scalar
        """
        S = z_batch.shape[0]
        d = self.dim
        scale = N / S

        # ---- 2. likelihood parts (vectorised, exactly like before) ----
        g_mu_data = scale * jnp.mean(grad_f, axis=0)

        S_mats = jax.vmap(jnp.linalg.inv)(Lambda_batch)
        trSH = jnp.einsum("sij,sji->s", S_mats, hess_f)
        g_kappa_data = scale * (-0.5 / self.kappa**2) * jnp.mean(trSH)

        Psi_inv = jnp.linalg.inv(self.Psi)
        score_Psi = (
            0.5 * jnp.einsum("ij,sjk,kl->sil", Psi_inv, Lambda_batch, Psi_inv)
            - 0.5 * self.nu * Psi_inv
        )
        g_Psi_data = scale * jnp.mean(f_vals[:, None, None] * score_Psi, axis=0)
        g_Psi_data = 0.5 * (g_Psi_data + g_Psi_data.T)

        logdet_L = jnp.linalg.slogdet(Lambda_batch)[1]
        digamma_sum = jnp.sum(self._digamma_cache)
        score_nu = 0.5 * (
            logdet_L - d * jnp.log(2.0) - jnp.linalg.slogdet(self.Psi)[1] - digamma_sum
        )
        g_nu_data = scale * jnp.mean(f_vals * score_nu)

        # ---- 3. prior terms ------------------------------------------------
        if add_prior:
            g_mu = g_mu_data - self.nu * self.Psi @ self.mu
            g_kappa = g_kappa_data - 0.5 * d * (self.kappa - 1.0) / self.kappa
            g_Psi = g_Psi_data + 0.5 * self.nu * (
                jnp.linalg.inv(self.Psi) - jnp.outer(self.mu, self.mu)
            )
            trigamma_d = mvtrigamma(self.nu / 2.0, d)
            g_nu = (
                g_nu_data
                + 0.5 * d
                - 0.5 * self.mu @ (self.Psi @ self.mu)
                - 0.25 * (self.nu - d - 1.0) * trigamma_d
            )
        else:
            g_mu, g_kappa, g_Psi, g_nu = g_mu_data, g_kappa_data, g_Psi_data, g_nu_data

        # ---- 4. chain‑rule + horizontal projection ------------------------
        gθ1, gθ2, gθ3, gθ4 = self.chain_rule_standard_to_expectation_parameters(
            g_mu,
            g_kappa,
            g_Psi,
            g_nu,
        )
        if not self.skip_horizontal_space_projection:
            print("Projection on horizontal space")
            gθ1, gθ2, gθ3, gθ4 = self.projection_on_horizontal_space(
                gθ1,
                gθ2,
                gθ3,
                gθ4,
            )
        return dict(
            target_theta1=gθ1,
            target_theta2=gθ2,
            target_theta3=gθ3,
            target_theta4=gθ4,
        )

    # -------------------------------------------------------------------
    # (1) one-dimensional vertical basis  k(λ)
    # -------------------------------------------------------------------
    def _vertical_vec(self, lam_flat):
        """
        Vector in ker Dπ:  (λ₁, vec_F(λ₂), λ₃, 0).
        """
        d = self.dim
        idx1, idx2 = d, d + d * d
        return lam_flat.at[-1].set(0.0)  # overwrite only λ₄

    # -------------------------------------------------------------------
    # (2) fast Fisher·v  (already available as _F_times)
    # -------------------------------------------------------------------
    @staticmethod
    def _fisher_times(lam_flat, v_flat, dim):
        """
        Wrapper so we can call inside methods that don't import utils.

        Args:
            lam_flat: Flattened natural parameters
            v_flat: Flattened direction vector
            dim: Dimension of the space (must be provided as a static int)
        """
        # Ensure both arrays have the same dtype
        dtype = lam_flat.dtype
        v_flat = v_flat.astype(dtype)

        return _F_times(
            lambda lf: natural_flatten_to_expectation_params_nw(lf, dim),
            lam_flat,
            v_flat,
        )

    # -------------------------------------------------------------------
    # (3) new projection in Fisher metric
    # -------------------------------------------------------------------
    def projection_on_horizontal_space(
        self,
        g1,
        g2,
        g3,
        g4,
        *,
        eps=1e-12,
    ):
        """
        Fisher–Rao orthogonal projection of the natural gradient
        (g₁ … g₄) onto the horizontal space.
        """
        # ------------- pack λ and g into flat vectors ------------------
        lam_flat = pack(
            *self.standard_to_natural_parameters(
                self.mu,
                self.Psi,
                self.kappa,
                self.nu,
            )
        ).astype(jnp.float32)

        g_flat = pack(g1, g2, g3, g4).astype(jnp.float32)  # Ensure same dtype as lam_flat

        # ------------- vertical direction & Fisher dot-products --------
        k = self._vertical_vec(lam_flat)
        Fk = self._fisher_times(lam_flat, k, self.dim)
        Fg = self._fisher_times(lam_flat, g_flat, self.dim)

        alpha = (k @ Fg) / (k @ Fk + eps)  # scalar

        g_horiz = g_flat - alpha * k  # remove vertical part

        # ------------- unpack and keep symmetry ------------------------
        gh1, gh2, gh3, gh4 = unpack(g_horiz, self.dim)
        gh2 = 0.5 * (gh2 + gh2.T)
        return gh1, gh2, gh3, gh4

    def chain_rule_standard_to_expectation_parameters(self, g_mu, g_kappa, g_Psi, g_nu):
        """Chain rule from standard parameters to expectation parameters.

        Maps gradients with respect to standard parameters (mu, kappa, Psi, nu)
        to gradients with respect to expectation parameters (theta1, theta2, theta3, theta4).

        Parameters
        ----------
        g_mu : array-like of shape (dim,)
            Gradient with respect to mu
        g_kappa : float
            Gradient with respect to kappa
        g_Psi : array-like of shape (dim, dim)
            Gradient with respect to Psi
        g_nu : float
            Gradient with respect to nu

        Returns
        -------
        tuple
            (g_theta1, g_theta2, g_theta3, g_theta4) where:
                g_theta1: array of shape (dim,)
                g_theta2: array of shape (dim, dim)
                g_theta3: float
                g_theta4: float
        """
        d = self.dim
        mu, Psi, kappa, nu = self.mu, self.Psi, self.kappa, self.nu

        # Calculate multivariate trigamma function using our helper function
        trig_d = mvtrigamma(nu / 2, d)

        # Compute gradients in expectation parameter space
        # g3 = -(κ^2/d) * ∇κ
        g_theta3 = -(kappa**2 / d) * g_kappa

        # g1 = (Ψ \ ∇μ) / ν  -  2g3*μ
        # Using solve instead of inverse for numerical stability
        g_theta1 = jnp.linalg.solve(Psi, g_mu) / nu - 2 * g_theta3 * mu

        # denom = d - 0.5*ν*trigamma_d(ν/2, d)
        denom = d - 0.5 * nu * trig_d

        # g4 = (tr(Ψ*∇Ψ) - ν*∇ν) / denom
        g_theta4 = (jnp.trace(Psi @ g_Psi) - nu * g_nu) / denom

        # G2 = (∇Ψ - ν*g1*μ' - ν*g3*μ*μ' - g4*inv(Ψ)) / ν
        Psi_inv = jnp.linalg.inv(Psi)  # Calculate inverse once
        g_theta2 = (
            g_Psi
            - nu * jnp.outer(g_theta1, mu)
            - nu * g_theta3 * jnp.outer(mu, mu)
            - g_theta4 * Psi_inv
        ) / nu

        # G2 = 0.5*(G2 + G2')  # Symmetrize
        g_theta2 = 0.5 * (g_theta2 + g_theta2.T)

        return g_theta1, g_theta2, g_theta3, g_theta4

    def natural_to_standard_parameters(self, theta1, theta2, theta3, theta4):
        """Map natural parameters to standard parameters.

        Parameters
        ----------
        theta1 : array-like of shape (dim,)
            First natural parameter
        theta2 : array-like of shape (dim, dim)
            Second natural parameter (matrix)
        theta3 : float
            Third natural parameter (scalar)
        theta4 : float
            Fourth natural parameter (scalar)

        Returns
        -------
        tuple
            (mu, Psi, kappa, nu) where:
                mu: array of shape (dim,)
                Psi: array of shape (dim, dim)
                kappa: float
                nu: float
        """
        # Following the Julia implementation:
        # (-(1/2) * η1/η3, cholinv(-2*η2 + (1/2)*η1*η1'/(η3)), -2*η3, length(η1) + 2*η4)
        d = theta1.shape[0]  # dimensionality

        # Calculate mu
        mu = -(1 / 2) * theta1 / theta3

        # Calculate Psi
        kronecker_term = jnp.outer(theta1, theta1) / (2 * theta3)
        Psi = jnp.linalg.inv(-2 * theta2 + kronecker_term)

        # Calculate kappa and nu
        kappa = -2 * theta3
        nu = d + 2 * theta4

        return mu, Psi, kappa, nu

    def standard_to_natural_parameters(self, mu, Psi, kappa, nu):
        """Map standard parameters to natural parameters.

        Parameters
        ----------
        mu : array-like of shape (dim,)
            Mean vector
        Psi : array-like of shape (dim, dim)
            Scale matrix
        kappa : float
            Precision scaling
        nu : float
            Degrees of freedom

        Returns
        -------
        tuple
            (theta1, theta2, theta3, theta4) where:
                theta1: array of shape (dim,)
                theta2: array of shape (dim, dim)
                theta3: float
                theta4: float
        """
        # Following the Julia implementation:
        # (λ*μ, (-1/2)*(cholinv(S) + λ*μ*μ'), -λ/2, (ν-length(μ))/2)
        d = mu.shape[0]  # dimensionality

        # Calculate theta1
        theta1 = kappa * mu

        # Calculate theta2
        Psi_inv = jnp.linalg.inv(Psi)
        outer_term = kappa * jnp.outer(mu, mu)
        theta2 = (-1 / 2) * (Psi_inv + outer_term)

        # Calculate theta3 and theta4
        theta3 = -kappa / 2
        theta4 = (nu - d) / 2

        return theta1, theta2, theta3, theta4

    def _trust_region(self, gθ1, gθ2, gθ3, gθ4, max_norm=30.0):
        """Apply trust region constraint to natural gradient updates.

        This prevents unbounded natural gradient steps by scaling the updates
        when their norm exceeds a threshold.

        Parameters
        ----------
        gθ1, gθ2, gθ3, gθ4 : array-like
            Natural gradient components
        max_norm : float
            Maximum allowed norm for the combined gradient

        Returns
        -------
        tuple
            Scaled gradient components
        """
        # Compute the norm of the combined gradient
        norm_sq = jnp.sum(gθ1**2) + jnp.sum(gθ2**2) + gθ3**2 + gθ4**2
        norm = jnp.sqrt(norm_sq)

        # Compute scaling factor (min(1, max_norm/norm))
        scale = jnp.minimum(1.0, max_norm / (norm + 1e-9))

        # Apply scaling
        return gθ1 * scale, gθ2 * scale, gθ3 * scale, gθ4 * scale

    def natural_gradient_update(self, targets, beta):
        """
        Update parameters using natural gradient in theta space.

        Args:
            targets: Dictionary containing theta-space gradient targets
                'target_theta1': First natural parameter gradient
                'target_theta2': Second natural parameter gradient (matrix)
                'target_theta3': Third natural parameter gradient (scalar)
                'target_theta4': Fourth natural parameter gradient (scalar)
            beta: Step size

        Returns:
            Updated parameters
        """
        # Get current natural parameters
        lambda1, lambda2, lambda3, lambda4 = self.standard_to_natural_parameters(
            self.mu,
            self.Psi,
            self.kappa,
            self.nu,
        )

        # Extract gradients
        gθ1 = targets["target_theta1"]
        gθ2 = targets["target_theta2"]
        gθ3 = targets["target_theta3"]
        gθ4 = targets["target_theta4"]

        # Apply trust-region constraint
        gθ1, gθ2, gθ3, gθ4 = self._trust_region(gθ1, gθ2, gθ3, gθ4)

        # Update natural parameters with trust-region constrained gradients
        # Multiply by beta to control step size
        lambda1 += beta * gθ1
        lambda2 += beta * gθ2
        lambda3 += beta * gθ3
        lambda4 += beta * gθ4

        # Convert back to standard parameters
        mu_new, Psi_new, kappa_new, nu_new = self.natural_to_standard_parameters(
            lambda1,
            lambda2,
            lambda3,
            lambda4,
        )

        # Clip parameters for stability
        mu_new = jnp.clip(mu_new, -100.0, 100.0)
        kappa_new = jnp.clip(kappa_new, 0.01, 1000.0)
        nu_new = jnp.clip(nu_new, self.dim - 1 + 1e-6, 1000.0)

        # Update parameters
        self.mu = mu_new
        self.kappa = kappa_new
        self.Psi = Psi_new
        self.nu = nu_new

        # Update digamma cache
        self._digamma_cache = digamma((self.nu + 1 - jnp.arange(1, self.dim + 1)) / 2)

        return self.get_params()

    def compute_expectation_parameters(self, mu=None, Psi=None, kappa=None, nu=None):
        """Compute expectation parameters from standard parameters.

        Parameters
        ----------
        mu : array-like, optional
            Mean parameter. If None, uses self.mu.
        Psi : array-like, optional
            Scale matrix. If None, uses self.Psi.
        kappa : float, optional
            Precision scaling. If None, uses self.kappa.
        nu : float, optional
            Degrees of freedom. If None, uses self.nu.

        Returns
        -------
        Tuple of (theta1, theta2, theta3, theta4) expectation parameters.
        """
        d = self.dim
        mu = self.mu if mu is None else mu
        Psi = self.Psi if Psi is None else Psi
        kappa = self.kappa if kappa is None else kappa
        nu = self.nu if nu is None else nu

        # Compute expectation parameters
        theta1 = nu * Psi @ mu
        theta2 = nu * Psi
        theta3 = nu * mu @ Psi @ mu + d / kappa

        # Multivariate digamma for theta4
        mvdigamma_val = mvdigamma(nu / 2, d)
        theta4 = jnp.linalg.slogdet(Psi)[1] + d * jnp.log(2) + mvdigamma_val

        return theta1, theta2, theta3, theta4

    def marginal_mean_std(self):
        """
        Compute the marginal mean and standard deviation of the parameters.

        Returns:
            (mean, std): Tuple containing
                - mean: array of shape (dim,) - marginal mean (same as self.mu)
                - std: array of shape (dim,) - marginal standard deviation
        """
        # Marginal distribution of the mean μ is a multivariate t-distribution
        # with mean = self.mu, scale = (self.Psi * (self.kappa + 1)) / (self.kappa * (self.nu - self.dim + 1)),
        # and degrees of freedom = self.nu - self.dim + 1

        # Compute effective degrees of freedom (df)
        df = self.nu - self.dim - 1

        # Ensure df is positive (a requirement for a valid t-distribution)
        df = jnp.maximum(df, 1e-6)

        # Compute scale matrix
        scale_matrix = jnp.linalg.inv(self.Psi) / (self.kappa * df)
        std = jnp.sqrt(jnp.diag(scale_matrix))

        return self.mu, std

    # ------------------------------------------------------------------
    # JAX-compatible pure functions that don't modify state -------------
    # ------------------------------------------------------------------

    def sample_with_params(self, mu, Psi, kappa, nu, n_samples=1, key=None):
        """
        Sample from the Normal-Wishart distribution with given parameters.
        Pure function that doesn't access or modify instance state.

        Args:
            mu: Mean parameter
            Psi: Scale matrix
            kappa: Precision scaling
            nu: Degrees of freedom
            n_samples: Number of samples to generate
            key: PRNG key for sampling

        Returns:
            Tuple of (z, Lambda) samples
        """
        # Get PRNG key
        if key is None:
            raise ValueError("Key must be provided for sample_with_params")

        # Ensure key is a proper PRNGKey
        if hasattr(key, "shape") and key.shape != (2,):
            # If key is not a proper shape, generate a new one
            raise ValueError("Invalid key shape")

        key, sample_key = random.split(key)

        # Handle n_samples if it's a JAX array
        if isinstance(n_samples, jnp.ndarray):
            n_samples = int(n_samples.item())

        # Create local digamma cache for this function call
        digamma_cache = digamma((nu + 1 - jnp.arange(1, self.dim + 1)) / 2)

        # Define function for single sample
        def single_sample(key):
            # Split key for Wishart and Normal sampling
            key1, key2, key3 = random.split(key, 3)

            # Sample from Wishart distribution
            Lambda = _wishart(key1, nu, Psi)

            # Add a tiny jitter *before* the inversion
            cov = jnp.linalg.inv(kappa * Lambda) + 1e-6 * jnp.eye(self.dim)

            # Sample from multivariate normal
            z = random.multivariate_normal(key2, mean=mu, cov=cov)

            # If the draw is bad (NaN/Inf) – resample once
            bad = jnp.isnan(z).any() | jnp.isinf(z).any()
            z = jax.lax.cond(
                bad,
                lambda _: random.normal(key3, (self.dim,)) * 0.01,  # tiny back-up draw
                lambda _: z,
                operand=None,
            )

            # Clip parameters to prevent extremely large values
            z = jnp.clip(z, -self.clip_z, self.clip_z)

            return z, Lambda

        # Handle single sample case
        if n_samples == 1:
            z, Lambda = single_sample(sample_key)
            # Add the missing sample dimension
            z = z[None, ...]  # (1, d)
            Lambda = Lambda[None, ...]  # (1, d, d)
            return z, Lambda

        # Handle multiple samples using vmap
        keys = random.split(sample_key, n_samples)
        z_samples, Lambda_samples = jax.vmap(single_sample)(keys)

        return z_samples, Lambda_samples

    def compute_update_targets_with_params(
        self,
        mu,
        Psi,
        kappa,
        nu,
        f_vals,
        grad_f,
        hess_f,
        N,
        z_batch,
        Lambda_batch,
        add_prior=True,
    ):
        """
        Pure version of compute_update_targets that doesn't access or modify instance state.

        Args:
            mu: Mean parameter
            Psi: Scale matrix
            kappa: Precision scaling
            nu: Degrees of freedom
            f_vals: function values at z_batch (S,)
            grad_f: gradients at z_batch (S,d)
            hess_f: Hessians at z_batch (S,d,d) - EXPECTED FULL HESSIAN
            N: Total dataset size
            z_batch: samples of z (S,d)
            Lambda_batch: samples of Lambda (S,d,d)
            add_prior: bool, optional

        Returns:
            Dictionary of target parameter values
        """
        d = self.dim
        S = z_batch.shape[0]
        scale = N / S

        # Create local digamma cache for this function call
        digamma_cache = digamma((nu + 1 - jnp.arange(1, d + 1)) / 2)

        # ---- Likelihood parts ----
        g_mu_data = scale * jnp.mean(grad_f, axis=0)  # E[grad_f]

        # S_mats here represents E_q[(z-mu)(z-mu)^T | Lambda_s] = (kappa * Lambda_s)^-1
        # Lambda_batch has shape (S,d,d)
        # kappa is a scalar
        # We need to compute inv(kappa * L_s) for each L_s in Lambda_batch
        # Add small epsilon for numerical stability before inversion
        S_mats = jax.vmap(jnp.linalg.inv)(Lambda_batch)

        # trSH: E_q[ Tr( S_mats * hess_f ) ], where hess_f is (S,d,d)
        # Original einsum for full Hessian: "sij,sji->s" means sum_{i,j} S_mats[s,i,j] * hess_f[s,j,i]
        # This is Trace(S_mats @ hess_f.T) per sample, or Trace(S_mats @ hess_f) if hess_f is symmetric.
        # If hess_f is H_fn, then we need Trace( (kL)^-1 @ H_fn ).
        trSH = jnp.einsum("sij,sji->s", S_mats, hess_f)  # Reverted to expect full hess_f

        g_kappa_data = scale * (-0.5 / kappa**2) * jnp.mean(trSH)

        Psi_inv = jnp.linalg.inv(Psi)
        # score_Psi involves Lambda_batch and f_vals.
        # Original: 0.5 * jnp.einsum("ij,sjk,kl->sil", Psi_inv, Lambda_batch, Psi_inv) - 0.5 * nu * Psi_inv
        # This computes Psi_inv @ Lambda_s @ Psi_inv for each sample s.
        term_lambda_psi = jnp.einsum("ij,sjk,kl->sil", Psi_inv, Lambda_batch, Psi_inv)
        score_Psi = (
            0.5 * term_lambda_psi - 0.5 * nu * Psi_inv
        )  # score_Psi is (S,d,d) if term_lambda_psi is (S,d,d)

        # g_Psi_data = E_q[ f_vals * score_Psi ]
        # f_vals is (S,), score_Psi is (S,d,d). We need to average over S.
        g_Psi_data = scale * jnp.mean(f_vals[:, None, None] * score_Psi, axis=0)  # (d,d)
        g_Psi_data = 0.5 * (g_Psi_data + g_Psi_data.T)  # Symmetrize

        logdet_L = jnp.linalg.slogdet(Lambda_batch)[1]  # (S,)
        digamma_sum = jnp.sum(digamma_cache)  # scalar
        # score_nu = E_q[ 0.5 * (logdet(Lambda) - d*log(2) - logdet(Psi) - sum(digamma_nu_terms)) ]
        score_nu = 0.5 * (
            logdet_L - d * jnp.log(2.0) - jnp.linalg.slogdet(Psi)[1] - digamma_sum
        )  # (S,)
        # g_nu_data = E_q[ f_vals * score_nu ]
        g_nu_data = scale * jnp.mean(f_vals * score_nu)  # scalar

        # ---- 3. prior terms ------------------------------------------------
        if add_prior:
            g_mu = g_mu_data - nu * Psi @ mu
            g_kappa = g_kappa_data - 0.5 * d * (kappa - 1.0) / kappa
            g_Psi = g_Psi_data + 0.5 * nu * (jnp.linalg.inv(Psi) - jnp.outer(mu, mu))
            trigamma_d = mvtrigamma(nu / 2.0, d)
            g_nu = g_nu_data + 0.5 * d - 0.5 * mu @ (Psi @ mu) - 0.25 * (nu - d - 1.0) * trigamma_d
        else:
            g_mu, g_kappa, g_Psi, g_nu = g_mu_data, g_kappa_data, g_Psi_data, g_nu_data

        # ---- 4. chain‑rule + horizontal projection ------------------------
        # Use pure versions of these functions
        theta1, theta2, theta3, theta4 = self.standard_to_natural_parameters(mu, Psi, kappa, nu)

        gθ1, gθ2, gθ3, gθ4 = self._chain_rule_standard_to_expectation_parameters_pure(
            g_mu,
            g_kappa,
            g_Psi,
            g_nu,
            mu,
            Psi,
            kappa,
            nu,
        )
        if not self.skip_horizontal_space_projection:
            gθ1, gθ2, gθ3, gθ4 = self._projection_on_horizontal_space_pure(
                gθ1,
                gθ2,
                gθ3,
                gθ4,
                theta1,
                theta2,
                theta3,
                theta4,
            )

        return dict(
            target_theta1=gθ1,
            target_theta2=gθ2,
            target_theta3=gθ3,
            target_theta4=gθ4,
        )

    def _chain_rule_standard_to_expectation_parameters_pure(
        self,
        g_mu,
        g_kappa,
        g_Psi,
        g_nu,
        mu,
        Psi,
        kappa,
        nu,
    ):
        """Pure version of chain_rule_standard_to_expectation_parameters"""
        d = self.dim

        # Calculate multivariate trigamma function using our helper function
        trig_d = mvtrigamma(nu / 2, d)

        # Compute gradients in expectation parameter space
        # g3 = -(κ^2/d) * ∇κ
        g_theta3 = -(kappa**2 / d) * g_kappa

        # g1 = (Ψ \ ∇μ) / ν  -  2g3*μ
        # Using solve instead of inverse for numerical stability
        g_theta1 = jnp.linalg.solve(Psi, g_mu) / nu - 2 * g_theta3 * mu

        # denom = d - 0.5*ν*trigamma_d(ν/2, d)
        denom = d - 0.5 * nu * trig_d

        # g4 = (tr(Ψ*∇Ψ) - ν*∇ν) / denom
        g_theta4 = (jnp.trace(Psi @ g_Psi) - nu * g_nu) / denom

        # G2 = (∇Ψ - ν*g1*μ' - ν*g3*μ*μ' - g4*inv(Ψ)) / ν
        Psi_inv = jnp.linalg.inv(Psi)  # Calculate inverse once
        g_theta2 = (
            g_Psi
            - nu * jnp.outer(g_theta1, mu)
            - nu * g_theta3 * jnp.outer(mu, mu)
            - g_theta4 * Psi_inv
        ) / nu

        # G2 = 0.5*(G2 + G2')  # Symmetrize
        g_theta2 = 0.5 * (g_theta2 + g_theta2.T)

        return g_theta1, g_theta2, g_theta3, g_theta4

    def _projection_on_horizontal_space_pure(
        self,
        g_theta1,
        g_theta2,
        g_theta3,
        g_theta4,
        lam1,
        lam2,
        lam3,
        lam4,
        eps=1e-12,
    ):
        """Pure version of projection_on_horizontal_space"""
        # ------------- pack λ and g into flat vectors ------------------
        lam_flat = pack(lam1, lam2, lam3, lam4).astype(jnp.float32)
        g_flat = pack(g_theta1, g_theta2, g_theta3, g_theta4).astype(jnp.float32)

        # ------------- vertical direction & Fisher dot-products --------
        k = self._vertical_vec(lam_flat)
        Fk = self._fisher_times(lam_flat, k, self.dim)
        Fg = self._fisher_times(lam_flat, g_flat, self.dim)

        alpha = (k @ Fg) / (k @ Fk + eps)  # scalar

        g_horiz = g_flat - alpha * k  # remove vertical part

        # ------------- unpack and keep symmetry ------------------------
        gh1, gh2, gh3, gh4 = unpack(g_horiz, self.dim)
        gh2 = 0.5 * (gh2 + gh2.T)
        return gh1, gh2, gh3, gh4

    def compute_updated_params(self, mu, Psi, kappa, nu, targets, beta):
        """
        Pure version of natural_gradient_update that doesn't modify state.

        Args:
            mu: Mean parameter
            Psi: Scale matrix
            kappa: Precision scaling
            nu: Degrees of freedom
            targets: Dictionary containing theta-space gradient targets
            beta: Step size

        Returns:
            Dictionary of updated parameters
        """
        # Get current natural parameters
        lambda1, lambda2, lambda3, lambda4 = self.standard_to_natural_parameters(
            mu,
            Psi,
            kappa,
            nu,
        )

        # Extract gradients
        gθ1 = targets["target_theta1"]
        gθ2 = targets["target_theta2"]
        gθ3 = targets["target_theta3"]
        gθ4 = targets["target_theta4"]

        # Apply trust-region constraint
        gθ1, gθ2, gθ3, gθ4 = self._trust_region(gθ1, gθ2, gθ3, gθ4)

        # Update natural parameters with trust-region constrained gradients
        # Multiply by beta to control step size
        lambda1 += beta * gθ1
        lambda2 += beta * gθ2
        lambda3 += beta * gθ3
        lambda4 += beta * gθ4

        # Convert back to standard parameters
        mu_new, Psi_new, kappa_new, nu_new = self.natural_to_standard_parameters(
            lambda1,
            lambda2,
            lambda3,
            lambda4,
        )

        # Clip parameters for stability
        mu_new = jnp.clip(mu_new, -100.0, 100.0)
        kappa_new = jnp.clip(kappa_new, 0.01, 1000.0)
        nu_new = jnp.clip(nu_new, self.dim - 1 + 1e-6, 1000.0)

        return mu_new, Psi_new, kappa_new, nu_new


def natural_flatten_to_expectation_params_nw(lam_flat, d):
    """
    Convert flattened natural parameters to expectation parameters.

    Args:
        lam_flat: Flattened natural parameters
        d: Dimension (provided as a static integer)

    Returns:
        Flattened expectation parameters
    """
    l1, l2, l3, l4 = unpack(lam_flat, d)
    mu = -(0.5) * l1 / l3
    Psi = jnp.linalg.inv(-2 * l2 + jnp.outer(l1, l1) / (2 * l3))
    kappa, nu = -2 * l3, d + 2 * l4
    t1 = nu * Psi @ mu
    t2 = nu * Psi
    t3 = nu * mu @ Psi @ mu + d / kappa
    t4 = jnp.linalg.slogdet(Psi)[1] + d * jnp.log(2.0) + mvdigamma(nu / 2.0, d)
    return pack(t1, t2, t3, t4)


# ---------------------------------------------------------------------
# Internal helper – Bartlett decomposition
# ---------------------------------------------------------------------
def _wishart(key, nu, scale):
    """
    Draw a sample from a Wishart distribution.

    Args:
        key: PRNG key
        nu: Degrees of freedom
        scale: Scale matrix

    Returns:
        Sample from Wishart(ν, Ψ) distribution
    """
    d = scale.shape[0]
    key, k_chi, k_norm = random.split(key, 3)

    # 1. diagonal ~ √χ²(ν-i+1)
    chi_sq = random.chisquare(k_chi, df=nu - jnp.arange(d))
    A = jnp.diag(jnp.sqrt(chi_sq))

    # 2. strictly lower-triangular ~ N(0,1)
    A += jnp.tril(random.normal(k_norm, (d, d)), k=-1)

    # 3. scale transformation
    L = jnp.linalg.cholesky(scale)
    return L @ A @ A.T @ L.T  # Wishart(ν, Ψ) with E[Λ]=νΨ


def _logdet_and_const(Psi, d):
    return jnp.linalg.slogdet(Psi)[1] + d * jnp.log(2)


def get_fisher_information(theta1, theta2, theta3, theta4):
    """
    Computes the Fisher information matrix for the Normal-Wishart distribution
    in the natural parameter space.

    Parameters
    ----------
    theta1 : array-like of shape (dim,)
        First natural parameter (η1)
    theta2 : array-like of shape (dim, dim)
        Second natural parameter (η2)
    theta3 : float
        Third natural parameter (η3)
    theta4 : float
        Fourth natural parameter (η4)

    Returns
    -------
    array-like of shape (dim^2 + dim + 2, dim^2 + dim + 2)
        Fisher information matrix
    """
    d = theta1.shape[0]

    # Compute phi = -2*η2 + kronecker(η1, η1')/(2*η3)
    phi = -2 * theta2 + jnp.outer(theta1, theta1) / (2 * theta3)
    inv_phi = jnp.linalg.inv(phi)

    # Get a flattened copy of inv_phi
    vec_inv_phi = inv_phi.flatten()

    # Create the kronecker product of inv_phi with itself
    kron_inv = jnp.kron(inv_phi, inv_phi)

    # Create kronecker products that match Julia's kron(Eye(d), η1) and kron(η1, Eye(d))
    # Creates a block diagonal matrix with η1 on the diagonal
    kron_right = jnp.zeros((d * d, d))
    for i in range(d):
        kron_right = kron_right.at[i * d : (i + 1) * d, i].set(theta1)
    kron_right = kron_right / (2 * theta3)

    # Creates a matrix where each row has η1 repeated with zeros
    kron_left = jnp.zeros((d * d, d))
    for i in range(d):
        for j in range(d):
            kron_left = kron_left.at[i * d + j, j].set(theta1[i])
    kron_left = kron_left / (2 * theta3)

    # Constant term (matches Julia's -(d + 2η4) / 2)
    constant = -(d + 2 * theta4) / 2

    # Create kronecker product of η1 with itself (matches Julia's vec(kron(η1, η1')))
    kron_theta1 = jnp.kron(theta1, theta1)

    # Initialize Fisher information matrix
    fi_matrix = jnp.zeros((d**2 + d + 2, d**2 + d + 2))

    # The sum of the left and right kronecker products
    kron_sum = kron_left + kron_right

    # Diagonals

    # fimatrix[1:d, 1:d] = -constant * ((kroninv * (kronright + kronleft))' * (kronleft + kronright)) + constant * invϕ / η3
    # First calculate kroninv * (kronright + kronleft)
    temp1 = kron_inv @ kron_sum  # Shape: (d*d, d)
    # Then multiply by its transpose to get the quadratic form
    block_1d_1d = -constant * (temp1.T @ kron_sum) + constant * inv_phi / theta3
    fi_matrix = fi_matrix.at[:d, :d].set(block_1d_1d)

    # fimatrix[d+1:d^2+d, d+1:d^2+d] = -4 * constant * kroninv
    fi_matrix = fi_matrix.at[d : d + d**2, d : d + d**2].set(-4 * constant * kron_inv)

    # fimatrix[d^2+d+1, d^2+d+1] = constant * vinvϕ' * (kronη1) / η3^3 - (constant / (4 * η3^4)) * (kroninv * kronη1)' * kronη1 + d / (2η3^2)
    term1 = constant * jnp.dot(vec_inv_phi, kron_theta1) / (theta3**3)
    term2 = (constant / (4 * theta3**4)) * jnp.dot(kron_inv @ kron_theta1, kron_theta1)
    term3 = d / (2 * theta3**2)
    fi_matrix = fi_matrix.at[d + d**2, d + d**2].set(term1 - term2 + term3)

    # fimatrix[d^2+d+2, d^2+d+2] = mvtrigamma(d, -constant)
    fi_matrix = fi_matrix.at[d + d**2 + 1, d + d**2 + 1].set(mvtrigamma(-constant, d))

    # Off-diagonals

    # fimatrix[1:d, d+1:d^2+d] = 2constant * (kroninv * (kronright + kronleft))'
    block_1d_d1d2d = 2 * constant * temp1.T
    fi_matrix = fi_matrix.at[:d, d : d + d**2].set(block_1d_d1d2d)

    # fimatrix[d+1:d^2+d, 1:d] = fimatrix[1:d, d+1:d^2+d]'
    fi_matrix = fi_matrix.at[d : d + d**2, :d].set(block_1d_d1d2d.T)

    # fimatrix[1:d, d^2+d+1] = (constant) * ((kroninv * (kronleft + kronright))' * kronη1 / (2 * η3^2) - (kronleft + kronright)' * vinvϕ / η3)
    term1 = jnp.dot(temp1.T, kron_theta1) / (2 * theta3**2)
    term2 = jnp.dot(kron_sum.T, vec_inv_phi) / theta3
    block_1d_d2d1 = constant * (term1 - term2)
    fi_matrix = fi_matrix.at[:d, d + d**2].set(block_1d_d2d1)

    # fimatrix[d^2+d+1, 1:d] = fimatrix[1:d, d^2+d+1]'
    fi_matrix = fi_matrix.at[d + d**2, :d].set(block_1d_d2d1)

    # fimatrix[1:d, end] = -vinvϕ' * (kronleft + kronright)
    block_1d_end = -jnp.dot(vec_inv_phi, kron_sum)
    fi_matrix = fi_matrix.at[:d, -1].set(block_1d_end)

    # fimatrix[end, 1:d] = fimatrix[1:d, end]'
    fi_matrix = fi_matrix.at[-1, :d].set(block_1d_end)

    # fimatrix[d+1:d^2+d, d^2+d+1] = -constant / (η3^2) * kroninv * kronη1
    block_d1d2d_d2d1 = -constant / (theta3**2) * (kron_inv @ kron_theta1)
    fi_matrix = fi_matrix.at[d : d + d**2, d + d**2].set(block_d1d2d_d2d1)

    # fimatrix[d^2+d+1, d+1:d^2+d] = fimatrix[d+1:d^2+d, d^2+d+1]'
    fi_matrix = fi_matrix.at[d + d**2, d : d + d**2].set(block_d1d2d_d2d1.T)

    # fimatrix[d+1:d^2+d, d^2+d+2] = 2vinvϕ
    fi_matrix = fi_matrix.at[d : d + d**2, -1].set(2 * vec_inv_phi)

    # fimatrix[d^2+d+2, d+1:d^2+d] = fimatrix[d+1:d^2+d, d^2+d+2]'
    fi_matrix = fi_matrix.at[-1, d : d + d**2].set(2 * vec_inv_phi)

    # fimatrix[d^2+d+1, d^2+d+2] = vinvϕ' * kronη1 / (2η3^2)
    block_d2d1_end = jnp.dot(vec_inv_phi, kron_theta1) / (2 * theta3**2)
    fi_matrix = fi_matrix.at[d + d**2, -1].set(block_d2d1_end)

    # fimatrix[d^2+d+2, d^2+d+1] = fimatrix[d^2+d+1, d^2+d+2]
    fi_matrix = fi_matrix.at[-1, d + d**2].set(block_d2d1_end)

    return fi_matrix
