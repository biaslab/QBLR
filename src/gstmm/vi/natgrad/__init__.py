from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jr
from jax import lax

from gstmm.vi.base import VariationalInference
from gstmm.vi.vi_distributions import NormalWishartDistribution, StudentTDistribution


class NaturalGradientVI(VariationalInference):
    """
    Natural Gradient Variational Inference with Normal-Wishart approximation.
    """

    def __init__(
        self,
        model,
        variational_dist,
        n_elbo_samples=10,
        n_grad_samples=5,
        hessian_diag=False,
        clip_z=15.0,
    ):
        """
        Initialize the natural gradient VI algorithm.

        Args:
            model: Bayesian model (e.g., BayesianLogisticRegression)
            variational_dist: Variational distribution (e.g., NormalWishartDistribution or StudentTDistribution)
            n_elbo_samples: Number of Monte Carlo samples for ELBO estimation
            n_grad_samples: Number of Monte Carlo samples for gradient estimation
            hessian_diag: Whether to compute diagonal of Hessian for the model's derivative calculations.
                          If StudentTDistribution is used, this is forced to True.
        """
        super().__init__(model, variational_dist)
        self.n_elbo_samples = n_elbo_samples
        self.n_grad_samples = n_grad_samples

        # If the variational distribution is StudentT, force hessian_diag to True
        # because the StudentT natural gradient updates are typically derived with diagonal Hessian.
        if isinstance(variational_dist, StudentTDistribution):
            self.hessian_diag = True
            # Optional: print a message so the user is aware.
            # print("INFO: NaturalGradientVI detected StudentTDistribution, forcing hessian_diag=True.")
        else:
            self.hessian_diag = hessian_diag  # Use the provided value for other distributions

        self.rng = jr.PRNGKey(0)
        self.clip_z = clip_z

    @partial(jax.jit, static_argnums=(0, 2))  # JIT compile for massive speedup! (self, n_samples are static)
    def compute_elbo(self, data, n_samples=10, key=None):
        """
        Compute the Evidence Lower BOund (ELBO).

        Args:
            data: Tuple of (x, y) data
            n_samples: Number of Monte Carlo samples
            key: PRNG key for sampling

        Returns:
            Tuple of (elbo, log_joint_mean, log_var_mean) where:
            - elbo: ELBO value
            - log_joint_mean: Mean log joint probability (expected log likelihood + log prior)
            - log_var_mean: Mean log variational probability
        """
        x, y = data
        N = x.shape[0]

        # Get PRNG key
        if key is None:
            key = self.rng
        key, sample_key = jr.split(key)

        # Sample from variational posterior
        z_samples, w_samples = self.variational_dist.sample(
            n_samples=n_samples,
            key=sample_key,
        )

        # FIXED: No shape checking needed - distributions now return consistent shapes
        # Always (n_samples, dim) and (n_samples,) respectively

        # Compute log joint probability for each sample
        log_joint = jax.vmap(lambda z: self.model.log_joint(z, (x, y)))(z_samples)

        # Compute log variational probability for each sample
        if isinstance(self.variational_dist, NormalWishartDistribution):
            # NormalWishartDistribution.log_prob expects a single tuple (z_samples, Lambda_samples)
            # In this context, w_samples holds Lambda_samples for NormalWishart
            log_var = self.variational_dist.log_prob((z_samples, w_samples))
        elif isinstance(self.variational_dist, StudentTDistribution):
            # StudentTDistribution.log_prob expects z_samples and w_samples as separate arguments
            log_var = self.variational_dist.log_prob(z_samples, w_samples)
        else:
            raise TypeError(
                f"Unsupported variational distribution type for log_prob in compute_elbo: {type(self.variational_dist)}"
            )

        # Compute ELBO
        log_joint_mean = jnp.mean(log_joint)
        log_var_mean = jnp.mean(log_var)
        kl = log_joint_mean - log_var_mean

        return self.variational_dist.kl_sign * kl, log_joint_mean, log_var_mean

    # ---------------------------------------------------------------------
    # 1. Pure JIT‑compiled worker
    # ---------------------------------------------------------------------
    @partial(jax.jit, static_argnums=0)  # 'self' is treated as static
    def _single_update_step_impl_nw(
        self,
        params,  # (mu, Psi, kappa, nu)
        key,  # PRNGKey
        data_batch,  # (x_batch, y_batch)
        N,  # scalar DeviceArray
        beta,  # scalar DeviceArray
    ):
        """One NGVI step – *no* Python side‑effects in here!"""
        # IMPORTANT: Don't modify self.variational_dist inside jitted code
        # Instead, use the provided params directly

        # ------------------------------------------------------------
        # 1. draw S samples  z, Λ  ~  q
        # ------------------------------------------------------------
        key, subkey = jr.split(key)
        S = self.n_grad_samples

        # Use the variational distribution functions directly with params
        # instead of setting them in the object
        z_batch, Λ_batch = self.variational_dist.sample_with_params(
            *params,
            n_samples=S,
            key=subkey,
        )
        z_batch = jnp.clip(z_batch, -self.clip_z, self.clip_z)

        # ------------------------------------------------------------
        # 2. evaluate f, ∇f, ∇²f  for each sample (vectorised)
        # ------------------------------------------------------------
        def _f_with_derivs(z):
            val, g, H = self.model.compute_fn_with_derivatives(
                z,
                data_batch,
                hessian_diag=self.hessian_diag,
            )
            return val, g, H

        f_vals, grad_f, hess_f = jax.vmap(_f_with_derivs)(z_batch)
        # shapes: (S,), (S,d), (S,d)

        # ------------------------------------------------------------
        # 3. natural‑gradient targets
        # ------------------------------------------------------------
        targets = self.variational_dist.compute_update_targets_with_params(
            *params,
            f_vals=f_vals,
            grad_f=grad_f,
            hess_f=hess_f,
            N=N,
            z_batch=z_batch,
            Lambda_batch=Λ_batch,
        )

        # ------------------------------------------------------------
        # 4. apply natural‑gradient update in θ‑space - without mutating state
        # ------------------------------------------------------------
        # Instead of calling natural_gradient_update which mutates state,
        # compute the updated parameters directly
        new_params = self.variational_dist.compute_updated_params(
            *params,
            targets,
            beta,
        )

        # Split the key once per outer call
        return (
            new_params,
            key,
        )

    # ---------------------------------------------------------------------
    # 1. Pure JIT‑compiled worker FOR STUDENT T
    # ---------------------------------------------------------------------
    @partial(jax.jit, static_argnums=0)
    def _single_update_step_impl_st(
        self,
        mu_st,
        sigma_st,
        a_st,  # Explicit Student-T parameters
        key,
        data_batch,
        N,
        beta,
    ):
        """JIT worker for StudentTDistribution parameters."""
        key, subkey = jr.split(key)
        S = self.n_grad_samples

        # Call StudentTDistribution's specific sample_with_params
        # It should return (z_batch, aux_data), aux_data might be None
        z_batch, aux_lambda_data = self.variational_dist.sample_with_params(
            mu_st,
            sigma_st,
            a_st,
            n_samples=S,
            key=subkey,
        )
        z_batch = jnp.clip(z_batch, -self.clip_z, self.clip_z)

        # Evaluate f, ∇f, ∇²f for each sample
        def _f_with_derivs(z):
            val, g, H = self.model.compute_fn_with_derivatives(
                z,
                data_batch,
                hessian_diag=self.hessian_diag,  # Student-T often uses diagonal Hessian
            )
            return val, g, H

        f_vals, grad_f, hess_f = jax.vmap(_f_with_derivs)(z_batch)

        # Apply distribution-specific sign to gradient and Hessian
        grad_f = self.variational_dist.grad_sign * grad_f
        hess_f = self.variational_dist.grad_sign * hess_f

        # Call StudentTDistribution's specific compute_update_targets_with_params
        targets = self.variational_dist.compute_update_targets_with_params(
            mu_st,
            sigma_st,
            a_st,
            f_vals=f_vals,
            grad_f=grad_f,
            hess_f=hess_f,
            N=N,
            z_batch=z_batch,
            Lambda_batch=aux_lambda_data,  # Pass aux_data, StudentT method must handle it
        )

        # Call StudentTDistribution's specific compute_updated_params
        new_params_st_tuple = self.variational_dist.compute_updated_params(
            mu_st,
            sigma_st,
            a_st,
            targets,
            beta,
        )
        # Expected to return (mu_new, sigma_new, a_new)
        return new_params_st_tuple, key

    def single_update_step(self, data_batch, N, beta):
        """
        Perform one natural‑gradient step and **mutate self in Python space**.
        Dispatches to specialized JIT-compiled workers based on variational distribution type.
        """
        params_dict = self.variational_dist.get_params()
        # open_params_dict returns a tuple: (mu, Psi, kappa, nu) for NW
        # or (mu, sigma, a) for StudentT
        params_tuple_from_dist = self.variational_dist.open_params_dict(params_dict)

        rng_for_jit = self.rng
        N_arr = jnp.asarray(N)
        beta_arr = jnp.asarray(beta)

        if isinstance(self.variational_dist, NormalWishartDistribution):
            # Unpack params for NormalWishart-specific JIT call
            mu_nw, Psi_nw, kappa_nw, nu_nw = params_tuple_from_dist
            updated_params_tuple, next_rng = self._single_update_step_impl_nw(
                mu_nw,
                Psi_nw,
                kappa_nw,
                nu_nw,
                rng_for_jit,
                data_batch,
                N_arr,
                beta_arr,
            )
        elif isinstance(self.variational_dist, StudentTDistribution):
            # Unpack params for StudentT-specific JIT call
            mu_st, sigma_st, a_st = params_tuple_from_dist  # Expects 3 params
            updated_params_tuple, next_rng = self._single_update_step_impl_st(
                mu_st,
                sigma_st,
                a_st,
                rng_for_jit,
                data_batch,
                N_arr,
                beta_arr,
            )
        else:
            raise TypeError(
                f"Unsupported variational distribution type: {type(self.variational_dist)}"
            )

        self.rng = next_rng

        updated_params_dict_to_return = self.variational_dist.pack_params_dict(updated_params_tuple)
        self.variational_dist.set_params(updated_params_tuple)

        return updated_params_dict_to_return

    # ---------------------------------------------------------------------
    # JIT-COMPILED EPOCH PROCESSOR - Eliminates Python loops!
    # ---------------------------------------------------------------------
    @partial(jax.jit, static_argnums=(0, 3, 4))  
    def _process_epoch_studentt(self, params_tuple, data, n_batches, batch_size, key, N, beta):
        """
        JIT-compiled epoch processing for StudentT - NO Python loops!
        This replaces the entire Python training loop with compiled JAX operations.
        
        Args:
            params_tuple: (mu, sigma, a) parameters
            data: (x, y) full dataset  
            n_batches: Number of batches per epoch (static)
            batch_size: Batch size (static)
            key: PRNG key (functional - no mutation!)
            N: Dataset size
            beta: Learning rate
            
        Returns:
            (updated_params_tuple, final_key): Functionally updated parameters and key
        """
        x, y = data
        
        # Functional PRNG handling - no state mutation!
        key, shuffle_key = jr.split(key)
        perm = jr.permutation(shuffle_key, x.shape[0])
        x_shuffled = x[perm]
        y_shuffled = y[perm]
        
        # JIT-compiled batch processing using lax.scan
        def process_single_batch(carry, batch_idx):
            current_params, current_key = carry
            
            # Extract batch using efficient dynamic_slice
            start_idx = batch_idx * batch_size
            x_batch = lax.dynamic_slice(x_shuffled, (start_idx, 0), (batch_size, x.shape[1]))
            y_batch = lax.dynamic_slice(y_shuffled, (start_idx,), (batch_size,))
            
            # Update parameters using JIT-compiled worker
            current_key, update_key = jr.split(current_key)
            updated_params, _ = self._single_update_step_impl_st(
                *current_params,
                update_key, 
                (x_batch, y_batch), 
                N, 
                beta
            )
            
            return (updated_params, current_key), None
        
        # Process ALL batches in compiled code - no Python loops!
        (final_params, final_key), _ = lax.scan(
            process_single_batch, 
            (params_tuple, key), 
            jnp.arange(n_batches)
        )
        
        return final_params, final_key

    # Renamed for clarity, specific to NormalWishart parameter structure
    @partial(jax.jit, static_argnums=(0,))
    def _single_update_step_impl_nw(
        self,
        mu,
        Psi,
        kappa,
        nu,
        rng,
        data_batch,
        N,
        beta,
    ):
        """JIT worker for NormalWishart parameters."""
        # ... (original content of _single_update_step_impl) ...
        # Sample from q with current params
        rng, sample_key = jax.random.split(rng)
        # Use the pure sampling function of the distribution if available and appropriate
        # For now, assuming direct sampling logic or that it's handled by a generic call if _single_update_step_impl becomes generic
        # This part needs to be careful if we make it polymorphic
        # z_batch, Lambda_batch = self.variational_dist.sample_with_params(mu, Psi, kappa, nu, n_samples=self.n_monte_carlo_samples, key=sample_key)

        # Temporary direct sampling for NW, to be refactored for polymorphism
        # This simulates what self.variational_dist.sample_with_params would do for NW
        # This is a placeholder and not ideal for a generic VI.
        Lambda_batch = jax.vmap(lambda key: self._sample_wishart_jit(key, nu, Psi))(
            jax.random.split(sample_key, self.n_grad_samples)
        )
        cov_batch = jax.vmap(lambda L: jnp.linalg.inv(kappa * L) + 1e-6 * jnp.eye(mu.shape[0]))(
            Lambda_batch
        )
        z_batch = jax.vmap(lambda key, m, c: jax.random.multivariate_normal(key, m, c))(
            jax.random.split(rng, self.n_grad_samples),
            jnp.tile(mu[None, :], (self.n_grad_samples, 1)),
            cov_batch,
        )
        z_batch = jnp.clip(z_batch, -self.clip_z, self.clip_z)
        # End temporary direct sampling

        x_batch, y_batch = data_batch

        # Compute fn and its derivatives (vectorised)
        fn_val_batch, grad_fn_batch, hess_fn_batch = jax.vmap(
            lambda z_sample: self.model.compute_fn_with_derivatives(
                z_sample, (x_batch, y_batch), self.hessian_diag
            ),
        )(z_batch)

        # Apply distribution-specific sign to gradient and Hessian
        grad_fn_batch = self.variational_dist.grad_sign * grad_fn_batch
        hess_fn_batch = self.variational_dist.grad_sign * hess_fn_batch

        # Compute update targets in theta-space (natural parameters)
        # This will need to be polymorphic too
        # targets = self.variational_dist.compute_update_targets(
        #     fn_val_batch, grad_fn_batch, hess_fn_batch, N, z_batch, Lambda_batch
        # )
        # For now, directly call the NormalWishart pure version for testing
        nw_dist = self.variational_dist  # Assuming it's NormalWishart
        targets = nw_dist.compute_update_targets_with_params(
            mu,
            Psi,
            kappa,
            nu,
            fn_val_batch,
            grad_fn_batch,
            hess_fn_batch,
            N,
            z_batch,
            Lambda_batch,
        )

        # Natural gradient update in natural parameter space
        # This should also call a polymorphic method on variational_dist
        # updated_params_tuple = self.variational_dist.compute_updated_params(mu, Psi, kappa, nu, targets, beta)
        # For now, directly call the NormalWishart pure version
        updated_params_tuple = nw_dist.compute_updated_params(mu, Psi, kappa, nu, targets, beta)

        return updated_params_tuple, rng

    # Helper for JIT-compatible Wishart sampling (example, might need refinement)
    @partial(jax.jit, static_argnums=(0,))  # Make static if nu and Psi structure is fixed for JIT
    def _sample_wishart_jit(self, key, nu, scale_matrix):
        d = scale_matrix.shape[0]
        # Bartlett decomposition
        A = jnp.zeros((d, d))
        # Diagonal elements: sqrt of chi-squared
        diag_vals = jnp.sqrt(jax.random.chisquare(key, nu - jnp.arange(d)))
        A = A.at[jnp.diag_indices(d)].set(diag_vals)
        # Lower triangular elements: N(0,1)
        # Need to generate (d*(d-1))//2 random numbers
        key, tril_key = jax.random.split(key)
        tril_indices = jnp.tril_indices(d, k=-1)
        tril_normals = jax.random.normal(tril_key, shape=(tril_indices[0].shape[0],))
        A = A.at[tril_indices].set(tril_normals)

        L = jnp.linalg.cholesky(scale_matrix)
        return L @ A @ A.T @ L.T

    def fit(
        self,
        data,
        n_epochs=500,
        batch_size=32,
        beta=0.01,
        verbose=True,
        test_data=None,
        elbo_log_freq=1,
    ):
        """
        Fit the model using natural gradient variational inference.

        Args:
            data: Tuple of (x, y) data
            n_epochs: Number of epochs
            batch_size: Batch size
            beta: Step size
            verbose: Whether to print progress
            test_data: Optional tuple of (x_test, y_test) for reporting test accuracy
            elbo_log_freq: Frequency of ELBO logging (1 = every epoch, 10 = every 10 epochs)

        Returns:
            List of ELBO values during training
        """
        x, y = data
        n_samples = x.shape[0]
        n_batches = n_samples // batch_size

        # Initialize ELBO values list and test accuracy list
        elbo_values = []
        test_accuracies = []

        # Handle numerical stability failures by auto-reducing learning rate
        original_beta = beta
        nan_count = 0
        max_nan_retries = 3

        # OPTIMIZED TRAINING LOOP - JIT compiled for StudentT!
        if isinstance(self.variational_dist, StudentTDistribution):
            # Use JIT-compiled epoch processor for massive speedup
            current_key = self.rng
            current_params = self.variational_dist.open_params_dict(self.variational_dist.get_params())
            
            for epoch in range(n_epochs):
                try:
                    # JIT-compiled epoch processing - NO Python loops!
                    current_key, epoch_key = jr.split(current_key)
                    current_params, current_key = self._process_epoch_studentt(
                        current_params, 
                        (x, y), 
                        n_batches, 
                        batch_size, 
                        epoch_key, 
                        n_samples, 
                        beta
                    )

                    # Compute ELBO and test accuracy at log intervals
                    if epoch % elbo_log_freq == 0 or epoch == n_epochs - 1:
                        current_key, elbo_key = jr.split(current_key)
                        
                        # Temporarily update distribution for ELBO computation
                        self.variational_dist.set_params(current_params)
                        elbo, log_joint_mean, log_var_mean = self.compute_elbo(
                            (x, y),
                            n_samples=self.n_elbo_samples,
                            key=elbo_key,
                        )
                        elbo_values.append(elbo)

                        # Compute test accuracy if test data is provided
                        test_acc = None
                        if test_data is not None:
                            x_test, y_test = test_data
                            current_key, pred_key = jr.split(current_key)
                            y_pred_mean, _ = self.predict(x_test, n_samples=100, key=pred_key)
                            y_pred_class = (y_pred_mean > 0.5).astype(int)
                            test_acc = float(jnp.mean(y_pred_class == y_test))
                            test_accuracies.append(test_acc)

                        if verbose:
                            if test_acc is not None:
                                print(
                                    f"Epoch {epoch}: ELBO = {elbo:.2f}, E[log p] = {log_joint_mean:.2f}, KL = {log_var_mean:.2f}, Test Acc = {test_acc:.4f}",
                                )
                            else:
                                print(
                                    f"Epoch {epoch}: ELBO = {elbo:.2f}, E[log p] = {log_joint_mean:.2f}, KL = {log_var_mean:.2f}",
                                )

                except ValueError as e:
                    if "NaN" in str(e) and nan_count < max_nan_retries:
                        # Reduce learning rate and retry
                        nan_count += 1
                        beta *= 0.1  # Reduce learning rate by 10x
                        print(
                            f"NaN detected at epoch {epoch}. Reducing learning rate to {beta:.7f} and retrying.",
                        )
                        # Continue to next epoch with reduced learning rate
                        continue
                    else:
                        # If too many NaN errors or other error, re-raise
                        raise
            
            # Update final state
            self.rng = current_key
            self.variational_dist.set_params(current_params)
                                
        else:
            # FALLBACK: Original Python loop for other distributions (NormalWishart)
            for epoch in range(n_epochs):
                try:
                    # Shuffle data
                    key, subkey = jr.split(self.rng)
                    perm = jr.permutation(subkey, n_samples)
                    x_shuffled = x[perm]
                    y_shuffled = y[perm]

                    # Process batches
                    for i in range(n_batches):
                        # Get batch
                        start_idx = i * batch_size
                        end_idx = start_idx + batch_size
                        x_batch = x_shuffled[start_idx:end_idx]
                        y_batch = y_shuffled[start_idx:end_idx]

                        # Update parameters
                        key, subkey = jr.split(key)
                        self.single_update_step(
                            (x_batch, y_batch),
                            N=n_samples,
                            beta=beta,
                        )

                    # Compute ELBO and test accuracy at log intervals
                    if epoch % elbo_log_freq == 0 or epoch == n_epochs - 1:
                        key, subkey = jr.split(key)
                        elbo, log_joint_mean, log_var_mean = self.compute_elbo(
                            (x, y),
                            n_samples=self.n_elbo_samples,
                            key=subkey,
                        )
                        elbo_values.append(elbo)

                        # Compute test accuracy if test data is provided
                        test_acc = None
                        if test_data is not None:
                            x_test, y_test = test_data
                            key, subkey = jr.split(key)
                            y_pred_mean, _ = self.predict(x_test, n_samples=100, key=subkey)
                            y_pred_class = (y_pred_mean > 0.5).astype(int)
                            test_acc = float(jnp.mean(y_pred_class == y_test))
                            test_accuracies.append(test_acc)

                        if verbose:
                            if test_acc is not None:
                                print(
                                    f"Epoch {epoch}: ELBO = {elbo:.2f}, E[log p] = {log_joint_mean:.2f}, KL = {log_var_mean:.2f}, Test Acc = {test_acc:.4f}",
                                )
                            else:
                                print(
                                    f"Epoch {epoch}: ELBO = {elbo:.2f}, E[log p] = {log_joint_mean:.2f}, KL = {log_var_mean:.2f}",
                                )

                except ValueError as e:
                    if "NaN" in str(e) and nan_count < max_nan_retries:
                        # Reduce learning rate and retry
                        nan_count += 1
                        beta *= 0.1  # Reduce learning rate by 10x
                        print(
                            f"NaN detected at epoch {epoch}. Reducing learning rate to {beta:.7f} and retrying.",
                        )

                        # Restore parameters from previous epoch (if available)
                        if epoch > 0:
                            # Just continue with current params, next update will use reduced beta
                            pass

                        # Skip to next epoch
                        continue
                    else:
                        # If too many NaN errors or other error, re-raise
                        raise

        # Return both ELBO and test accuracies if available
        if test_data is not None:
            return elbo_values, test_accuracies
        else:
            return elbo_values

    def predict(self, x, n_samples=100, key=None):
        """
        Predict class probabilities for input data.

        Args:
            x: Input features
            n_samples: Number of Monte Carlo samples
            key: PRNG key for sampling

        Returns:
            Tuple of (mean_probs, std_probs)
        """
        # Get PRNG key
        if key is None:
            key = self.rng
        key, sample_key = jr.split(key)

        # Sample from variational posterior
        z_samples, _ = self.variational_dist.sample(n_samples=n_samples, key=sample_key)

        if isinstance(self.variational_dist, StudentTDistribution):
            probs = jax.vmap(lambda z: self.model.predict_proba(z, x))(-z_samples)
        elif isinstance(self.variational_dist, NormalWishartDistribution):
            probs = jax.vmap(lambda z: self.model.predict_proba(z, x))(z_samples)
        else:
            raise TypeError(
                f"Unsupported variational distribution type: {type(self.variational_dist)}"
            )
        # Compute mean and standard deviation
        mean_probs = jnp.mean(probs, axis=0)
        std_probs = jnp.std(probs, axis=0)

        return mean_probs, std_probs
