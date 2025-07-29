import os
os.environ["JAX_ENABLE_X64"] = "1"

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from .utils.posterior_metrics import (
    compute_posterior_predictive_samples, 
    compute_map_accuracy,
    format_posterior_metrics
)

class BBVI:
    def __init__(self, model, variational_dist):
        self.model = model
        self.variational_dist = variational_dist

    def elbo_noscore(self, params, batch, key, n_samples=10):
        # params: tuple (mu, sigma, a)
        # batch: (x, y)
        # key: PRNGKey
        # n_samples: number of MC samples
        mu, sigma, a = params
        z_samples, w_samples = self.variational_dist.sample_with_params(mu, sigma, a, n_samples=n_samples, key=key)
        # log p(z, x)
        logp = jax.vmap(lambda z: self.model.log_joint(z, batch))(z_samples)
        # log q(z, w)
        logq = jax.vmap(lambda z, w: self.variational_dist.log_prob(z, w))(z_samples, w_samples)
        # ELBO: E_q[log p(z, x) - log q(z, w)]
        return jnp.mean(logp - logq)

    def fit(self, data, n_epochs=100, batch_size=32, beta=0.001, n_samples=10, how="noscore", seed=0, verbose=True):
        # data: (x, y)
        # how: only "noscore" supported for now
        params_dict = self.variational_dist.get_params()
        params = self.variational_dist.open_params_dict(params_dict)
        key = jr.PRNGKey(seed)
        elbo_history = []
        x, y = data
        N = x.shape[0]
        batch_size = min(batch_size, N)

        @jax.jit
        def step(params, batch, key):
            elbo, grads = jax.value_and_grad(self.elbo_noscore)(params, batch, key, n_samples)
            # SGD update
            new_params = tuple(p + beta * g for p, g in zip(params, grads))
            mu, sigma, a = new_params
            sigma = jnp.maximum(sigma, 1e-6)
            a = jnp.maximum(a, 1.1)
            new_params = (mu, sigma, a)
            return new_params, elbo

        for epoch in range(n_epochs):
            # Shuffle and minibatch
            perm = np.random.permutation(N)
            x_shuf, y_shuf = x[perm], y[perm]
            for i in range(0, N, batch_size):
                x_batch = x_shuf[i:i+batch_size]
                y_batch = y_shuf[i:i+batch_size]
                key, subkey = jr.split(key)
                params, elbo = step(params, (x_batch, y_batch), subkey)
            elbo_history.append(float(elbo))
            if verbose and (epoch % 10 == 0 or epoch == n_epochs - 1):
                print(f"Epoch {epoch+1}/{n_epochs} | ELBO: {elbo:.4f}")
            if not np.isfinite(elbo):
                print(f"Non-finite ELBO at epoch {epoch+1}: {elbo}")
                break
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
                           beta=0.01, n_samples=10, n_posterior_samples=50, seed=0, verbose=True):
        """
        Fit the model and evaluate with posterior uncertainty quantification.
        
        Args:
            data: Training data (x, y)
            test_data: Test data (x_test, y_test) for evaluation
            n_epochs: Number of training epochs
            batch_size: Batch size for mini-batch training
            beta: Learning rate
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
            beta=beta, n_samples=n_samples, seed=seed, verbose=verbose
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