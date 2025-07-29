# Import core classes
from .bbvi import BBVI
from .bbvi_dog import BBVIDoG

class VariationalDistribution:
    """Base class for variational distributions"""

    kl_sign = 1

    def sample(self, n_samples=1):
        """Sample from the variational distribution.

        Args:
            n_samples: Number of samples to draw

        Returns:
            Samples from the variational distribution
        """
        raise NotImplementedError("You should implement sample method.")

    def log_prob(self, samples):
        """Compute log probability of samples.

        Args:
            samples: Samples to compute the log probability of

        Returns:
            Log probability of the samples
        """
        raise NotImplementedError("You should implement log_prob method.")

    def get_params(self):
        """Get the current variational parameters"""
        raise NotImplementedError("You should implement get_params method.")

    def set_params(self, params):
        """Set new variational parameters"""
        raise NotImplementedError("You should implement set_params method.")


class BayesianModel:
    """Base class for Bayesian models"""

    def log_joint(self, params, data):
        """Compute log joint probability: log p(data, params)."""
        return self.log_likelihood(params, data) + self.log_prior(params)

    def log_likelihood(self, params, data):
        """Compute log likelihood: log p(data | params)."""
        raise NotImplementedError("You should implement log_likelihood method.")

    def log_prior(self, params):
        """Compute log prior: log p(params)."""
        raise NotImplementedError("You should implement log_prior method.")


class VariationalInference:
    """Base class for variational inference algorithms"""

    def __init__(self, model, variational_dist):
        self.model = model
        self.variational_dist = variational_dist

    def compute_elbo(self, data):
        """Compute evidence lower bound"""
        raise NotImplementedError("You should implement compute_elbo method.")

    def update_step(self, data, **kwargs):
        """Perform a single update step.

        Args:
            data: Data to fit the model to
            **kwargs: Additional arguments
        """
        raise NotImplementedError("You should implement update_step method.")

    def fit(self, data, **kwargs):
        """Fit the variational distribution to the posterior.

        Args:
            data: Data to fit the model to
            **kwargs: Additional arguments
        """
        raise NotImplementedError("You should implement fit method.")
