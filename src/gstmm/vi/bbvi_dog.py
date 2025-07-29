import os
os.environ["JAX_ENABLE_X64"] = "1"

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from typing import Tuple, NamedTuple

from .utils.posterior_metrics import (
    compute_posterior_predictive_samples, 
    compute_map_accuracy,
    format_posterior_metrics
)


class DoGState(NamedTuple):
    """State for the Distance-over-Gradient automatic learning rate selector."""
    max_dist: jnp.ndarray  # Running maximum distance from starting point
    squared_grad_norm_sum: jnp.ndarray  # Accumulated sum of squared gradient norms
    init_params: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]  # Initial parameters (mu, sigma, a)


class BBVIDoG:
    """
    Black-Box Variational Inference with automatic Distance-over-Gradient learning rate selection.
    
    This implementation automatically adjusts the learning rate based on:
    beta_t = max_distance_from_start / sqrt(accumulated_squared_gradient_norms + eps)
    
    No manual learning rate tuning required.
    """
    
    def __init__(self, model, variational_dist, reps: float = 1e-6, eps: float = 1e-8):
        """
        Initialize BBVIDoG with automatic learning rate selection.
        
        Args:
            model: Bayesian model
            variational_dist: Variational distribution 
            reps: Small initial distance to avoid zero learning rate
            eps: Numerical stability constant
        """
        self.model = model
        self.variational_dist = variational_dist
        self.reps = reps
        self.eps = eps

    def _euclidean_distance(self, params1: Tuple, params2: Tuple) -> jnp.ndarray:
        """
        Compute Euclidean distance between two parameter tuples.
        
        Args:
            params1: First parameter tuple (mu, sigma, a)
            params2: Second parameter tuple (mu, sigma, a)
            
        Returns:
            Euclidean distance between the parameter configurations
        """
        mu1, sigma1, a1 = params1
        mu2, sigma2, a2 = params2
        
        # Compute squared differences for each component
        mu_diff_sq = jnp.sum(jnp.square(mu1 - mu2))
        sigma_diff_sq = jnp.sum(jnp.square(sigma1 - sigma2))
        a_diff_sq = jnp.square(a1 - a2)
        
        # Total squared distance
        total_sq_dist = mu_diff_sq + sigma_diff_sq + a_diff_sq
        
        return jnp.sqrt(total_sq_dist)

    def _gradient_norm(self, grads: Tuple) -> jnp.ndarray:
        """
        Compute Euclidean norm of gradient tuple.
        
        Args:
            grads: Gradient tuple (grad_mu, grad_sigma, grad_a)
            
        Returns:
            Euclidean norm of the gradient
        """
        grad_mu, grad_sigma, grad_a = grads
        
        # Compute squared norms for each component
        mu_norm_sq = jnp.sum(jnp.square(grad_mu))
        sigma_norm_sq = jnp.sum(jnp.square(grad_sigma))
        a_norm_sq = jnp.square(grad_a)
        
        # Total squared norm
        total_sq_norm = mu_norm_sq + sigma_norm_sq + a_norm_sq
        
        return jnp.sqrt(total_sq_norm)

    def elbo_noscore(self, params, batch, key, n_samples=10):
        """
        Compute ELBO using the reparameterization trick (no score function).
        
        Args:
            params: Parameter tuple (mu, sigma, a)
            batch: Data batch (x, y)
            key: PRNG key
            n_samples: Number of Monte Carlo samples
            
        Returns:
            ELBO estimate
        """
        mu, sigma, a = params
        z_samples, w_samples = self.variational_dist.sample_with_params(
            mu, sigma, a, n_samples=n_samples, key=key
        )
        
        # log p(z, x) - log joint probability
        logp = jax.vmap(lambda z: self.model.log_joint(z, batch))(z_samples)
        
        # log q(z, w) - log variational probability
        logq = jax.vmap(lambda z, w: self.variational_dist.log_prob(z, w))(z_samples, w_samples)
        
        # ELBO: E_q[log p(z, x) - log q(z, w)]
        return jnp.mean(logp - logq)

    def fit(self, data, n_epochs=100, batch_size=32, n_samples=10, how="noscore", seed=0, verbose=True):
        """
        Fit the model using BBVI with automatic DoG learning rate selection.
        
        Args:
            data: Training data (x, y)
            n_epochs: Number of training epochs
            batch_size: Batch size for mini-batch training
            n_samples: Number of MC samples per ELBO estimate
            how: Method type (only "noscore" supported)
            seed: Random seed
            verbose: Whether to print training progress
            
        Returns:
            List of ELBO values during training
        """
        # Initialize parameters and state
        params_dict = self.variational_dist.get_params()
        params = self.variational_dist.open_params_dict(params_dict)
        
        # Initialize DoG state
        dog_state = DoGState(
            max_dist=jnp.asarray(self.reps),
            squared_grad_norm_sum=jnp.zeros(()),
            init_params=params
        )
        
        key = jr.PRNGKey(seed)
        elbo_history = []
        x, y = data
        N = x.shape[0]
        batch_size = min(batch_size, N)

        @jax.jit
        def step(params, dog_state, batch, key):
            """Single optimization step with automatic learning rate."""
            # Compute ELBO and gradients
            elbo, grads = jax.value_and_grad(self.elbo_noscore)(params, batch, key, n_samples)
            
            # Update DoG state
            # 1. Compute current distance from starting point
            current_dist = self._euclidean_distance(dog_state.init_params, params)
            max_dist = jnp.maximum(dog_state.max_dist, current_dist)
            
            # 2. Update accumulated gradient norm
            grad_norm = self._gradient_norm(grads)
            new_grad_norm_sum = dog_state.squared_grad_norm_sum + jnp.square(grad_norm)
            
            # 3. Compute automatic learning rate
            beta = max_dist / jnp.sqrt(new_grad_norm_sum + self.eps)
            
            # Apply gradient update with automatic learning rate
            new_params = tuple(p + beta * g for p, g in zip(params, grads))
            
            # Apply constraints for Student-T distribution
            mu, sigma, a = new_params
            sigma = jnp.maximum(sigma, 1e-6)  # Ensure positive variance
            a = jnp.maximum(a, 1.1)         # Ensure valid degrees of freedom
            new_params = (mu, sigma, a)
            
            # Update DoG state
            new_dog_state = DoGState(
                max_dist=max_dist,
                squared_grad_norm_sum=new_grad_norm_sum,
                init_params=dog_state.init_params
            )
            
            return new_params, new_dog_state, elbo, beta

        # Training loop
        for epoch in range(n_epochs):
            # Shuffle data for mini-batch training
            perm = np.random.permutation(N)
            x_shuf, y_shuf = x[perm], y[perm]
            
            epoch_elbos = []
            epoch_betas = []
            
            for i in range(0, N, batch_size):
                x_batch = x_shuf[i:i+batch_size]
                y_batch = y_shuf[i:i+batch_size]
                key, subkey = jr.split(key)
                
                params, dog_state, elbo, beta = step(params, dog_state, (x_batch, y_batch), subkey)
                epoch_elbos.append(float(elbo))
                epoch_betas.append(float(beta))
            
            # Record average ELBO for this epoch
            avg_elbo = np.mean(epoch_elbos)
            avg_beta = np.mean(epoch_betas)
            elbo_history.append(avg_elbo)
            
            # Print progress
            if verbose and (epoch % 10 == 0 or epoch == n_epochs - 1):
                print(f"Epoch {epoch+1}/{n_epochs} | ELBO: {avg_elbo:.4f} | Auto LR: {avg_beta:.6f}")
            
            # Check for convergence issues
            if not np.isfinite(avg_elbo):
                print(f"Non-finite ELBO at epoch {epoch+1}: {avg_elbo}")
                break
        
        # Update variational distribution with final parameters
        self.variational_dist.set_params(params)
        return elbo_history
    
    def compute_posterior_metrics(self, test_data, n_posterior_samples=50, key=None):
        """
        Compute posterior predictive metrics including uncertainty quantification.
        
        Args:
            test_data: Tuple of (X_test, y_test)
            n_posterior_samples: Number of posterior samples for uncertainty estimation
            key: PRNG key for sampling
            
        Returns:
            Dict with MAP accuracy, posterior sampling accuracy stats, and uncertainty metrics
        """
        if key is None:
            key = jr.PRNGKey(0)
        
        X_test, y_test = test_data
        
        # Compute MAP accuracy
        map_accuracy = compute_map_accuracy(self.model, self.variational_dist, X_test, y_test)
        
        # Compute posterior predictive samples and uncertainty
        posterior_metrics = compute_posterior_predictive_samples(
            self.model, self.variational_dist, X_test, y_test, 
            n_samples=n_posterior_samples, key=key
        )
        
        return {
            'map_accuracy': map_accuracy,
            **posterior_metrics
        }
    
    def fit_with_evaluation(self, data, test_data=None, n_epochs=100, batch_size=32, 
                           n_samples=10, n_posterior_samples=50, seed=0, verbose=True):
        """
        Fit the model and evaluate with posterior uncertainty quantification.
        
        Args:
            data: Training data (x, y)
            test_data: Test data (x_test, y_test) for evaluation
            n_epochs: Number of training epochs
            batch_size: Batch size for mini-batch training
            n_samples: Number of MC samples per ELBO estimate
            n_posterior_samples: Number of posterior samples for uncertainty estimation
            seed: Random seed
            verbose: Whether to print training progress and evaluation metrics
            
        Returns:
            Tuple of (elbo_history, evaluation_metrics)
        """
        # Training
        elbo_history = self.fit(
            data, n_epochs=n_epochs, batch_size=batch_size, 
            n_samples=n_samples, seed=seed, verbose=verbose
        )
        
        # Evaluation
        evaluation_metrics = None
        if test_data is not None:
            key = jr.PRNGKey(seed + 1000)  # Different seed for evaluation
            evaluation_metrics = self.compute_posterior_metrics(
                test_data, n_posterior_samples=n_posterior_samples, key=key
            )
            
            if verbose:
                print("\n" + "="*60)
                print("EVALUATION RESULTS:")
                print(format_posterior_metrics(
                    evaluation_metrics['map_accuracy'], evaluation_metrics
                ))
                print("="*60)
        
        return elbo_history, evaluation_metrics 