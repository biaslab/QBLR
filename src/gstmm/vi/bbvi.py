import os
os.environ["JAX_ENABLE_X64"] = "1"

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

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