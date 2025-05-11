# Natural Gradient Variational Inference with Student's t Distribution

This repository implements the natural gradient variational inference (NGVI) method for Student's t distribution approximations as described in the paper "Fast and Simple Natural-Gradient Variational Inference with Mixture of Exponential-family Approximations" by Lin et al. (2019).

## Overview

The implementation focuses on approximating the posterior distribution of a Bayesian Logistic Regression model using a Student's t distribution, which is represented as a scale mixture of Gaussians. This approach allows for more flexible posterior approximations compared to standard Gaussian variational inference, especially when the true posterior exhibits heavy tails.

## Key Components

The codebase consists of three main components with clear separation of concerns:

1.  **Variational Distribution (`StudentTDistribution`)**:
    *   Implements a Student's t distribution as a scale mixture of Gaussians.
    *   Handles sampling, log probability computation, and parameter management.
    *   Contains the specialized natural gradient update rules specific to Student's t (equations 19-21 in the paper).

    ```python
    class StudentTDistribution(VariationalDistribution):
        # Implements Student's t distribution as scale mixture of Gaussians
        # ...

        def sample(self, key, n_samples):
            # Implements sampling methods for the Student's t distribution
            ...

        def log_prob(self, z, w):
             # Provides log probability computation
            ...

        def natural_gradient_update(self, grads, beta):
            # Contains the natural gradient update rules (equations 19-21 in the paper)
            ...
    ```

2.  **Bayesian Model (`BayesianLogisticRegression`)**:
    *   Implements a logistic regression model with a Student's t prior.
    *   Provides methods for computing log-likelihood, log-prior, and their derivatives.
    *   Conforms to a standard interface allowing it to work with our VI framework.

    ```python
    class BayesianLogisticRegression(BayesianModel):
        # Implements logistic regression with Student's t prior
        # ...

        def log_likelihood(self, params, data):
            # Defines the likelihood function (logistic regression)
            ...

        def log_prior(self, params):
            # Specifies the Student's t prior
            ...

        def compute_gradients(self, params, data):
            # Computes function values and derivatives needed for NGVI
            ...

    ```

3.  **Inference Algorithm (`NaturalGradientVI`)**:
    *   Coordinates the variational inference process.
    *   Computes ELBO (evidence lower bound) using Monte Carlo estimation.
    *   Manages the training loop and mini-batch processing.
    *   Coordinates updates between the model and variational distribution.

    ```python
    class NaturalGradientVI:
        # Coordinates the variational inference process
        # ...

        def fit(self, data, n_epochs, batch_size, beta):
            # Manages the training loop and mini-batching
            # Computes the ELBO using Monte Carlo estimation
            ...

    ```

## Mathematical Foundation

The Student's t distribution is implemented as a scale mixture of Gaussians:
\[ q(z) = \int \mathcal{N}(z|\mu, w\Sigma) \text{IG}(w|a,a) dw \]

The natural gradient updates follow equations 19-21 from the paper:
\[ \Sigma^{-1} \leftarrow (1-\beta)\Sigma^{-1} + \beta[u\nabla_z^2 f_n(z) + I/N] \]
\[ \mu \leftarrow \mu - \beta\Sigma[\nabla_z f_n(z) + \mu/N] \]
\[ a \leftarrow (1-\beta)a + \beta[a_0 - \delta\text{Tr}(\nabla_z^2 f_n(z)\Sigma)] \]

Where:
*   \( u = (a-1+d/2)^{-1}[a+(z-\mu)^T\Sigma^{-1}(z-\mu)/2] \)
*   \( \delta = Nw^2 / (2(1-w)) \) (Note: Check original paper for exact definition/context of w)
*   \( f_n(z) = -\log p(D_n|z) \) is the negative log-likelihood for a mini-batch \(D_n\).

## Usage Example

```python
import jax
import jax.numpy as jnp
# Assuming other necessary imports (load_dataset, model, distribution classes)

def main():
    # Load or generate a dataset
    x_train, y_train, n_features, param_dim = load_dataset("synthetic") # Example function

    # Initialize model and variational distribution
    model = BayesianLogisticRegression(input_dim=n_features, prior_a0=3.0)
    var_dist = StudentTDistribution(dim=param_dim, prior_a0=3.0)

    # Initialize inference algorithm
    vi = NaturalGradientVI(model, var_dist)

    # Run natural gradient VI
    key = jax.random.PRNGKey(0)
    final_params, elbo_values = vi.fit(
        key,
        (x_train, y_train),
        n_epochs=300,
        batch_size=32,
        beta=0.01 # Learning rate/step size
    )

    print("Inference complete. Final ELBO:", elbo_values[-1])
    # Add evaluation and visualization steps here if needed

if __name__ == "__main__":
    main()
```

## Design Considerations

*   **Modularity**: Clear separation between model, variational distribution, and inference algorithm allows for easy experimentation.
*   **Flexibility**: The architecture supports different types of models and approximations with minimal changes.
*   **Mathematical Clarity**: Implementation closely follows the paper's notation where possible, aiding understanding.
*   **JAX Integration**: Leverages JAX for automatic differentiation and Just-In-Time (JIT) compilation for efficiency.
*   **Clean Interface**: Standard interfaces promote extensibility.

## Conclusion

This implementation provides a practical demonstration of Lin et al.'s natural gradient method for Student's t variational approximations. The approach enables faster convergence compared to standard gradient-based methods while allowing for more expressive posterior approximations through the use of heavy-tailed distributions. It serves as both a reference implementation and a tool for Bayesian inference tasks requiring flexible posterior modeling.
