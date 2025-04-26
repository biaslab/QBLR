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
    
    def __init__(self, model, variational_dist, n_samples=10):
        """
        Initialize the natural gradient VI algorithm
        
        Args:
            model: Bayesian model (e.g., BayesianLogisticRegression)
            variational_dist: Variational distribution (e.g., StudentTDistribution)
            n_samples: Number of Monte Carlo samples for ELBO estimation
        """
        self.model = model
        self.variational_dist = variational_dist
        self.n_samples = n_samples
        self.rng = jr.PRNGKey(0)
        
    def compute_elbo(self, data, n_samples=None):
        """
        Compute evidence lower bound (ELBO) using Monte Carlo estimation
        
        ELBO = E_q[log p(D|z)] - KL(q(z,w) || p(z,w))
        """
        if n_samples is None:
            n_samples = self.n_samples
        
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
            return log_likelihood - (log_q - log_prior)
        
        # Compute ELBO for all samples
        if n_samples == 1:
            elbo = compute_sample_elbo(z_samples, w_samples)
        else:
            elbo = jnp.mean(jax.vmap(compute_sample_elbo)(z_samples, w_samples))
            
        return elbo
    
    def single_update_step(self, data_batch, N, beta):
        """
        Perform a single natural gradient update step
        
        Args:
            data_batch: Mini-batch of data (x_batch, y_batch)
            N: Total number of data points
            beta: Step size
            
        Returns:
            Updated variational parameters
        """
        # Generate random key
        self.rng, key = jr.split(self.rng)
        
        # Sample from variational posterior
        z_sample, w_sample = self.variational_dist.sample(key=key)
        
        # Compute fn and its derivatives
        fn_val, fn_grad, fn_hessian_diag = self.model.compute_fn_with_derivatives(
            z_sample, data_batch
        )
        
        # Update variational parameters using natural gradient
        updated_params = self.variational_dist.natural_gradient_update(
            fn_val, fn_grad, fn_hessian_diag, N, beta, sample=(z_sample, w_sample)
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
        
        # Track ELBO values
        elbo_values = []
        start_time = time.time()
        
        # Main training loop
        for epoch in range(n_epochs):
            # Shuffle the data
            self.rng, key = jr.split(self.rng)
            perm = jr.permutation(key, N)
            x_perm, y_perm = x[perm], y[perm]
            
            # Mini-batch loop
            for i in range(0, N, batch_size):
                # Get mini-batch
                end = min(i + batch_size, N)
                x_batch, y_batch = x_perm[i:end], y_perm[i:end]
                
                # Perform update step
                self.single_update_step(
                    (x_batch, y_batch), N, beta
                )
            
            # Compute and track ELBO (on full dataset)
            if epoch % 10 == 0 or epoch == n_epochs - 1:
                elbo = self.compute_elbo(data)
                elbo_values.append(float(elbo))
                
                # Check for NaN values
                if check_nan and (jnp.isnan(elbo) or jnp.isinf(elbo)):
                    raise ValueError(
                        f"ELBO became {elbo} at epoch {epoch+1}. "
                        f"Try reducing the learning rate (beta) or increasing the batch size. "
                        f"Current beta={beta}, batch_size={batch_size}"
                    )
                
                if verbose:
                    print(f"Epoch {epoch+1}/{n_epochs}, ELBO: {elbo:.4f}, "
                          f"Time: {time.time() - start_time:.2f}s")
        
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
        if n_samples == 1:
            predictions = predict_single(z_samples)
        else:
            predictions = jax.vmap(predict_single)(z_samples)
        
        # Compute statistics
        y_pred_mean = jnp.mean(predictions, axis=0)
        y_pred_std = jnp.std(predictions, axis=0)
        
        return y_pred_mean, y_pred_std