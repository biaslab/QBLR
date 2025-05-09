from gstmm.vi.base import  VariationalInference

import jax
import jax.numpy as jnp
import jax.random as jr
from functools import partial
import time
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Any

class NaturalGradientVI:
    """
    Natural Gradient Variational Inference with Student's t approximation
    Based on Lin et al. paper
    """
    
    def __init__(self, model, variational_dist, n_elbo_samples=10, n_grad_samples=5, hessian_diag=True):
        """
        Initialize the natural gradient VI algorithm
        
        Args:
            model: Bayesian model (e.g., BayesianLogisticRegression)
            variational_dist: Variational distribution (e.g., StudentTDistribution)
            n_elbo_samples: Number of Monte Carlo samples for ELBO estimation
            n_grad_samples: Number of Monte Carlo samples for gradient estimation per step
        """
        self.model = model
        self.variational_dist = variational_dist
        self.n_elbo_samples = n_elbo_samples
        self.n_grad_samples = n_grad_samples # Number of samples for gradient/update estimation
        self.rng = jr.PRNGKey(0)
        self.hessian_diag = hessian_diag
        
    def compute_elbo(self, data, n_samples=None):
        """
        Compute evidence lower bound (ELBO) using Monte Carlo estimation
        
        ELBO = E_q[log p(D|z)] - KL(q(z,w) || p(z,w))
        """
        if n_samples is None:
            n_samples = self.n_elbo_samples
        
        # Generate random key
        self.rng, key = jr.split(self.rng)
        
        # Sample from variational posterior
        z_samples, w_samples = self.variational_dist.sample(n_samples, key)
        
        # Compute log likelihood and log joint terms
        def compute_sample_elbo(z, w):
            # Log likelihood term
            log_likelihood = self.model.log_likelihood(z, data)
            
            # KL divergence: log q(z,w) - log p(z,w)
            log_q = self.variational_dist.log_prob((z, w))
            log_prior = self.model.log_prior(z, w)
            
            # ELBO = log p(D|z) - [log q(z,w) - log p(z,w)]
            elbo_val = log_likelihood - (log_q - log_prior)
            
            # Handle potential NaNs from log_prob or log_prior
            return jnp.where(jnp.isnan(elbo_val), -jnp.inf, elbo_val)
        
        # Compute ELBO for all samples
        if n_samples == 1:
            # Ensure samples are correctly shaped if n_samples=1
            z_samples_exp = jnp.expand_dims(z_samples, axis=0) if z_samples.ndim == 1 else z_samples
            w_samples_exp = jnp.expand_dims(w_samples, axis=0) if jnp.isscalar(w_samples) else w_samples
            elbo = jnp.mean(jax.vmap(compute_sample_elbo)(z_samples_exp, w_samples_exp))
        else:
            elbo = jnp.mean(jax.vmap(compute_sample_elbo)(z_samples, w_samples))
            
        return elbo
    
    def single_update_step(self, data_batch, N, beta):
        """
        Perform a single natural gradient update step using averaged gradients.
        
        Args:
            data_batch: Mini-batch of data (x_batch, y_batch)
            N: Total number of data points
            beta: Step size
            
        Returns:
            Updated variational parameters (or current if update failed)
        """
        # Generate random keys for sampling
        self.rng, base_key = jr.split(self.rng)
        sample_keys = jr.split(base_key, self.n_grad_samples)
        
        # Store target values from each sample
        all_targets = [] 
        
        for i in range(self.n_grad_samples):
            # Sample from variational posterior for this gradient estimate
            z_sample, w_sample = self.variational_dist.sample(key=sample_keys[i])
            
            # Compute fn and its derivatives for this sample
            # Note: compute_fn_with_derivatives needs to handle potential NaNs from model
            fn_val, fn_grad, fn_hessian_diag = self.model.compute_fn_with_derivatives(
                z_sample, data_batch, hessian_diag=self.hessian_diag
            )
            
            # Compute the target parameter values based on this sample's gradient/Hessian
            targets = self.variational_dist.compute_update_targets(
                fn_val, fn_grad, fn_hessian_diag, N, z_sample, w_sample
            )
            
            if targets is not None:
                 all_targets.append(targets)
        
        # If all target computations failed (e.g., due to NaNs), skip update
        if not all_targets:
             print(f"Warning: All {self.n_grad_samples} target computations failed in update step. Skipping update.")
             return self.variational_dist.get_params()
        
        # Average the computed targets
        # We need to handle the PyTree structure (dictionary of arrays)
        # Use jax.tree_util.tree_map for compatibility with newer JAX versions
        avg_targets = jax.tree_util.tree_map(lambda *x: jnp.mean(jnp.stack(x), axis=0), *all_targets)
        
        # Apply the update using the averaged targets
        updated_params = self.variational_dist.natural_gradient_update(
            avg_targets, beta
        )
        
        return updated_params
    
    def fit(self, data, n_epochs=100, batch_size=None, beta=0.01, verbose=True, check_nan=True):
        """
        Fit the variational distribution to approximate the posterior
        
        Args:
            data: Tuple of (x, y) for the full dataset
            n_epochs: Number of epochs
            batch_size: Mini-batch size (None for full batch)
            beta: Step size for natural gradient
            verbose: Whether to print progress
            check_nan: Whether to check for NaN values in ELBO and raise an error
            
        Returns:
            List of ELBO values during training
        """
        x, y = data
        N = x.shape[0]  # Total number of data points
        
        # Use full batch if batch_size is None
        if batch_size is None or batch_size >= N:
            batch_size = N
        else:
             batch_size = min(batch_size, N)
        
        # Track ELBO values
        elbo_values = []
        start_time = time.time()
        
        # Main training loop
        for epoch in range(n_epochs):
            epoch_start_time = time.time()
            # Shuffle the data
            self.rng, key = jr.split(self.rng)
            perm = jr.permutation(key, N)
            x_perm, y_perm = x[perm], y[perm]
            
            # Mini-batch loop
            for i in range(0, N, batch_size):
                # Get mini-batch
                end = min(i + batch_size, N)
                x_batch, y_batch = x_perm[i:end], y_perm[i:end]
                
                # Perform update step using averaged gradients
                try:
                    self.single_update_step(
                        (x_batch, y_batch), N, beta
                    )
                except ValueError as e:
                    print(f"ERROR during update step at epoch {epoch+1}, batch {i//batch_size}: {e}")
                    # Option: stop training, or try to continue cautiously
                    raise e # Re-raise for now
            
            # Compute and track ELBO (on full dataset, potentially less noisy)
            if epoch % 10 == 0 or epoch == n_epochs - 1:
                # Use more samples for reliable ELBO estimate
                elbo = self.compute_elbo(data, n_samples=max(self.n_elbo_samples, 50))
                current_elbo = float(elbo)
                elbo_values.append(current_elbo)
                
                # Check for NaN values
                if check_nan and (jnp.isnan(current_elbo) or jnp.isinf(current_elbo)):
                    raise ValueError(
                        f"ELBO became {current_elbo} at epoch {epoch+1}. "
                        f"Check model/update stability. "
                        f"Current beta={beta}, batch_size={batch_size}, n_grad_samples={self.n_grad_samples}"
                    )
                
                if verbose:
                    epoch_time = time.time() - epoch_start_time
                    print(f"Epoch {epoch+1}/{n_epochs}, ELBO: {current_elbo:.4f}, "
                          f"Epoch Time: {epoch_time:.2f}s, Total Time: {time.time() - start_time:.2f}s")
        
        return elbo_values
    
    def predict(self, x_test, n_samples=100):
        """
        Make predictions with uncertainty estimates
        
        Args:
            x_test: Test input data
            n_samples: Number of MC samples for prediction
            
        Returns:
            y_pred_mean: Mean of predicted probabilities
            y_pred_std: Standard deviation of predicted probabilities
        """
        # Generate random key
        self.rng, key = jr.split(self.rng)
        
        # Sample from variational posterior
        z_samples, _ = self.variational_dist.sample(n_samples, key)
        
        # Make predictions for each sample
        def predict_single(z):
            return self.model.predict_proba(z, x_test)
        
        # Apply prediction function to all samples
        # Handle case where n_samples = 1
        if n_samples == 1:
             predictions = jnp.expand_dims(predict_single(z_samples), axis=0)
        else:
             predictions = jax.vmap(predict_single)(z_samples)
        
        # Compute statistics
        y_pred_mean = jnp.mean(predictions, axis=0)
        y_pred_std = jnp.std(predictions, axis=0)
        
        return y_pred_mean, y_pred_std