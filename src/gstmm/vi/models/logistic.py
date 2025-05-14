import jax
import jax.numpy as jnp

from gstmm.vi.base import BayesianModel


class BayesianLogisticRegression(BayesianModel):
    """
    Bayesian logistic regression model with Normal-Wishart prior.

    The model is defined as:
    p(D, z) = ∏N_{n=1} p(Dn|z)N(z|0,I)
    """

    def __init__(self, input_dim, verbose=False):
        """
        Initialize the Bayesian logistic regression model.

        Args:
            input_dim: Dimension of the input features
        """
        super().__init__()
        self.input_dim = input_dim
        self.param_dim = input_dim + 1  # weights + bias
        self.verbose = verbose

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

        # Clip logits for numerical stability
        logits = jnp.clip(logits, -15.0, 15.0)

        # Use stable form: -y*η + softplus(η)
        # Add a small epsilon to prevent log(0)
        softplus_term = jax.nn.softplus(logits)
        neg_log_lik = jnp.sum(softplus_term - y * logits)

        # Apply a sanity check that the values are reasonable
        neg_log_lik = jnp.where(
            jnp.isnan(neg_log_lik),
            1e6,
            neg_log_lik,
        )  # Replace NaN with large value
        neg_log_lik = jnp.where(
            jnp.isinf(neg_log_lik),
            1e6,
            neg_log_lik,
        )  # Replace Inf with large value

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
        return self.neg_log_lik(params, x, y)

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
        return -self.neg_log_lik(params, x, y)

    def stats(self, params, x, y):
        """
        Compute analytical statistics (gradient and Hessian) for logistic regression.

        Args:
            params: Model parameters
            x: Input features
            y: Target values

        Returns:
            Tuple of (gradient, Hessian or Hessian diagonal)
            - gradient: Vector of shape (param_dim,)
            - Hessian: Full Hessian matrix of shape (param_dim, param_dim)
        """
        # Extract weights and bias
        weights, bias = self._split(params)

        # Compute logits and probabilities
        logits = jnp.dot(x, weights) + bias

        # Clip logits for stability
        logits = jnp.clip(logits, -15.0, 15.0)

        probs = jax.nn.sigmoid(logits)

        # Compute gradient for weights
        # g = x.T @ (p - y)
        grad_weights = x.T @ (probs - y)

        # Compute gradient for bias
        # g_b = sum(p - y)
        grad_bias = jnp.sum(probs - y)

        # Combine gradients
        gradient = jnp.concatenate([grad_weights, jnp.array([grad_bias])])

        # Compute the full Hessian matrix
        n_samples = x.shape[0]
        p_times_1mp = probs * (1 - probs)  # Shape (batch_size,)

        # Create the full Hessian matrix
        n_params = self.param_dim
        hessian = jnp.zeros((n_params, n_params))

        # First, fill Hessian block for weights x weights
        for i in range(n_samples):
            # Outer product of x_i with itself, scaled by p_i(1-p_i)
            x_i = x[i]
            x_outer = jnp.outer(x_i, x_i) * p_times_1mp[i]
            # Add to weights block
            hessian = hessian.at[:-1, :-1].add(x_outer)

        # Fill Hessian block for weights x bias
        x_weighted = x.T @ p_times_1mp  # Shape (n_features,)
        hessian = hessian.at[:-1, -1].set(x_weighted)
        hessian = hessian.at[-1, :-1].set(x_weighted)

        # Fill Hessian block for bias x bias (scalar)
        hessian = hessian.at[-1, -1].set(jnp.sum(p_times_1mp))

        # Ensure Hessian is symmetric (for numerical stability)
        hessian = 0.5 * (hessian + hessian.T)

        return gradient, hessian

    def check_numerical_stability(self, value: jnp.ndarray, name: str):
        """
        Check for numerical stability issues.

        Args:
            value: Value to check
            name: Name of the value
        """
        has_nan = jnp.isnan(value).any()
        has_inf = jnp.isinf(value).any()
        too_big = (jnp.abs(value) > 1e6).any()

        # optional runtime message (printed once the condition is true)
        if self.verbose:
            jax.debug.print(
                "{}: NaN? {}, Inf? {}, huge? {}",  # ← all positional
                name,
                has_nan,
                has_inf,
                too_big,
            )

        # If something is wrong, replace with a large finite number
        replace = 1e6
        value = jnp.where(has_nan | has_inf, replace, value)

        # You can propagate the warning flag if you want
        return value

    def compute_fn_with_derivatives(self, params, data_batch, hessian_diag=False):
        """
        Compute fn(z) and its exact derivatives for natural gradient updates.

        Args:
            params: Model parameters
            data_batch: Tuple of (x_batch, y_batch)
            hessian_diag: Whether to return diagonal of Hessian instead of full matrix

        Returns:
            Tuple of (fn_val, fn_grad, fn_hessian)
            - fn_val: Scalar function value
            - fn_grad: Gradient vector of shape (param_dim,)
            - fn_hessian: Full Hessian matrix of shape (param_dim, param_dim) or
                         diagonal of Hessian of shape (param_dim,) if hessian_diag=True
        """
        # Ensure params is a 1D array
        params = jnp.atleast_1d(params)

        # We no longer clip parameters here since we clip logits in neg_log_lik and stats

        x, y = data_batch

        # Check for NaNs in input data - use JAX-compatible operations
        has_nan_x = jnp.any(jnp.isnan(x))
        has_nan_y = jnp.any(jnp.isnan(y))

        # Use jax.lax.cond instead of Python if statement
        def error_path(_):
            # Create NaN outputs with correct shapes to match normal_path
            # Must match fn_val (scalar), fn_grad (vector), fn_hessian (matrix or vector)
            d = self.param_dim
            fn_val = jnp.array(jnp.nan)  # scalar
            fn_grad = jnp.full(d, jnp.nan)  # vector with param_dim elements
            # Return appropriate shape based on hessian_diag
            if hessian_diag:
                fn_hessian = jnp.full(d, jnp.nan)  # diagonal vector
            else:
                fn_hessian = jnp.full((d, d), jnp.nan)  # full matrix
            return fn_val, fn_grad, fn_hessian

        def normal_path(_):
            # Compute function value using the stable form
            fn_val = -self.neg_log_lik(params, x, y)
            fn_val = self.check_numerical_stability(fn_val, "fn_val")

            # Compute gradient and full Hessian using analytical formulas
            fn_grad, fn_hessian_from_stats = self.stats(params, x, y)
            fn_grad = -fn_grad
            # fn_hessian_from_stats is already negative from the problem formulation perspective (usually -H)
            # but self.stats returns H of -loglik, so if fn = -log p(D|z), then H_fn = -H_loglik
            # So, if self.stats returns Hessian of -log p(D|z). The current code is: fn_hessian = -fn_hessian
            # If stats returns H_of_neg_log_lik, then -H_of_neg_log_lik is needed for fn.
            # Original: fn_hessian = -fn_hessian_from_stats
            fn_hessian = -fn_hessian_from_stats # Keep as is for now based on current code.

            fn_grad = self.check_numerical_stability(fn_grad, "fn_grad")

            # DEBUG PRINT
            if self.verbose:
                jax.debug.print("BR.compute_fn_with_derivatives: hessian_diag={hd}, fn_hessian_from_stats.shape={shape_stats}, fn_hessian.shape={shape_hess}", 
                                hd=hessian_diag, shape_stats=fn_hessian_from_stats.shape, shape_hess=fn_hessian.shape)

            # Add a small regularization to Hessian to ensure positive definiteness
            if hessian_diag:
                # Extract diagonal if requested
                fn_hessian_diag = jnp.diag(fn_hessian) # This uses fn_hessian (which is -fn_hessian_from_stats)
                fn_hessian_diag = jnp.maximum(fn_hessian_diag, 1e-6)
                fn_hessian_diag = self.check_numerical_stability(fn_hessian_diag, "fn_hessian_diag")
                if self.verbose:
                    jax.debug.print("BR.compute_fn_with_derivatives: returning DIAG hessian.shape={s}", s=fn_hessian_diag.shape)
                return fn_val, fn_grad, fn_hessian_diag
            else:
                # Add a small value to the diagonal of the full Hessian
                reg_matrix = jnp.eye(fn_hessian.shape[0]) * 1e-6
                fn_hessian = fn_hessian + reg_matrix
                fn_hessian = self.check_numerical_stability(fn_hessian, "fn_hessian")
                if self.verbose:
                    jax.debug.print("BR.compute_fn_with_derivatives: returning FULL hessian.shape={s}", s=fn_hessian.shape)
                return fn_val, fn_grad, fn_hessian

        return jax.lax.cond(
            jnp.logical_or(has_nan_x, has_nan_y),
            error_path,
            normal_path,
            None,
        )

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
