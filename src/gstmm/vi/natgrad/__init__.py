from gstmm.vi.base import  VariationalInference

import jax
import jax.numpy as jnp
import jax.random as jr
from functools import partial
import time
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Any

class NaturalGradientVI(VariationalInference):
    """
    Natural Gradient Variational Inference with Normal-Wishart approximation.
    """
    
    def __init__(self, model, variational_dist, n_elbo_samples=10, n_grad_samples=5, hessian_diag=True):
        """
        Initialize the natural gradient VI algorithm.
        
        Args:
            model: Bayesian model (e.g., BayesianLogisticRegression)
            variational_dist: Variational distribution (e.g., NormalWishartDistribution)
            n_elbo_samples: Number of Monte Carlo samples for ELBO estimation
            n_grad_samples: Number of Monte Carlo samples for gradient estimation
            hessian_diag: Whether to compute diagonal of Hessian
        """
        super().__init__(model, variational_dist)
        self.n_elbo_samples = n_elbo_samples
        self.n_grad_samples = n_grad_samples
        self.hessian_diag = hessian_diag
        self.rng = jr.PRNGKey(0)
        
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
        z_samples, w_samples = self.variational_dist.sample(n_samples=n_samples, key=sample_key)
        
        # Ensure consistent shapes
        if z_samples.ndim == 1:
            z_samples = jnp.expand_dims(z_samples, 0)
            w_samples = jnp.expand_dims(w_samples, 0)
        
        # Compute log joint probability for each sample
        log_joint = jax.vmap(lambda z: self.model.log_joint(z, (x, y)))(z_samples)
        
        # Compute log variational probability for each sample
        log_var = self.variational_dist.log_prob((z_samples, w_samples))
        
        # Compute ELBO
        log_joint_mean = jnp.mean(log_joint)
        log_var_mean = jnp.mean(log_var)
        elbo = log_joint_mean - log_var_mean
        
        return elbo, log_joint_mean, log_var_mean
    
    def single_update_step(self, data_batch, N, beta):
        """
        Perform a single natural gradient update step using averaged gradients.
        
        Args:
            data_batch: Tuple of (x_batch, y_batch)
            N: Total dataset size
            beta: Step size
            
        Returns:
            Updated variational parameters
        """
        # Generate random key for this update step
        key, subkey = jr.split(self.rng)
        
        # Store target values from each sample
        all_targets = []
        
        for i in range(self.n_grad_samples):
            # Split key for this sample
            key, sample_key = jr.split(key)
            
            # Sample from variational posterior
            z_sample, w_sample = self.variational_dist.sample(n_samples=1, key=sample_key)
            
            # More aggressive parameter clipping for numerical stability (same as in sample method)
            z_sample = jnp.clip(z_sample, -15.0, 15.0)
            
            # Compute function value and derivatives
            fn_val, fn_grad, fn_hessian = self.model.compute_fn_with_derivatives(
                z_sample[0], data_batch, hessian_diag=self.hessian_diag
            )
            
            # Define functions that return the precomputed values
            def f_fn(z):
                return fn_val
            
            def f_grad_fn(z):
                return fn_grad
            
            def f_hess_fn(z):
                # For Normal-Wishart, we need to return the full Hessian matrix
                # For other distributions that use diagonal, ensure it's a matrix
                if self.hessian_diag:
                    # If we only computed diagonal, convert to full diagonal matrix
                    if fn_hessian.ndim == 1:
                        return jnp.diag(fn_hessian)
                    return fn_hessian
                else:
                    # We already have the full Hessian
                    return fn_hessian
            
            # Compute target parameter values with the correct function signatures
            targets = self.variational_dist.compute_update_targets(
                f_fn, f_grad_fn, f_hess_fn, 
                N=N,
                n_samples=1,  # We're working with a single sample
                key=sample_key
            )
            
            if targets is not None:
                all_targets.append(targets)
        
        # If all target computations failed, skip update
        if not all_targets:
            print(f"Warning: All {self.n_grad_samples} target computations failed in update step. Skipping update.")
            return self.variational_dist.get_params()
        
        # Average the computed targets
        avg_targets = jax.tree_util.tree_map(lambda *x: jnp.mean(jnp.stack(x), axis=0), *all_targets)
        
        # Apply the update
        updated_params = self.variational_dist.natural_gradient_update(avg_targets, beta)
        
        return updated_params
    
    def fit(self, data, n_epochs=500, batch_size=32, beta=0.01, verbose=True, test_data=None):
        """
        Fit the model using natural gradient variational inference.
        
        Args:
            data: Tuple of (x, y) data
            n_epochs: Number of epochs
            batch_size: Batch size
            beta: Step size
            verbose: Whether to print progress
            test_data: Optional tuple of (x_test, y_test) for reporting test accuracy
            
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
        
        # Training loop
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
                    updated_params = self.single_update_step(
                        (x_batch, y_batch),
                        N=n_samples,
                        beta=beta
                    )
                    self.variational_dist.set_params(updated_params)
                
                # Compute ELBO and test accuracy at log intervals
                if epoch % 10 == 0 or epoch == n_epochs - 1:
                    key, subkey = jr.split(key)
                    elbo, log_joint_mean, log_var_mean = self.compute_elbo((x, y), n_samples=self.n_elbo_samples, key=subkey)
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
                            print(f"Epoch {epoch}: ELBO = {elbo:.2f}, E[log p] = {log_joint_mean:.2f}, KL = {log_var_mean:.2f}, Test Acc = {test_acc:.4f}")
                        else:
                            print(f"Epoch {epoch}: ELBO = {elbo:.2f}, E[log p] = {log_joint_mean:.2f}, KL = {log_var_mean:.2f}")
            
            except ValueError as e:
                if "NaN" in str(e) and nan_count < max_nan_retries:
                    # Reduce learning rate and retry
                    nan_count += 1
                    beta *= 0.1  # Reduce learning rate by 10x
                    print(f"NaN detected at epoch {epoch}. Reducing learning rate to {beta:.7f} and retrying.")
                    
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
        
        # Compute predictions for each sample
        probs = jax.vmap(lambda z: self.model.predict_proba(z, x))(z_samples)
        
        # Compute mean and standard deviation
        mean_probs = jnp.mean(probs, axis=0)
        std_probs = jnp.std(probs, axis=0)
        
        return mean_probs, std_probs