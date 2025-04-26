class VariationalDistribution:
    """Base class for variational distributions"""
    
    def sample(self, n_samples=1):
        """Sample from the variational distribution"""
        raise NotImplementedError
        
    def log_prob(self, samples):
        """Compute log probability of samples"""
        raise NotImplementedError
        
    def get_params(self):
        """Get the current variational parameters"""
        raise NotImplementedError
        
    def set_params(self, params):
        """Set new variational parameters"""
        raise NotImplementedError

class BayesianModel:
    """Base class for Bayesian models"""
    
    def log_joint(self, params, data):
        """
        Compute log joint probability: log p(data, params)
        
        Args:
            params: Model parameters
            data: Data
               
        Returns:
            Log joint probability value
        """
        return self.log_prior(params) + self.log_likelihood(params, data)
        
    def log_likelihood(self, params, data):
        """Compute log likelihood: log p(data | params)"""
        raise NotImplementedError
        
    def log_prior(self, params):
        """Compute log prior: log p(params)"""
        raise NotImplementedError

class VariationalInference:
    """Base class for variational inference algorithms"""
    
    def __init__(self, model, variational_dist):
        self.model = model
        self.variational_dist = variational_dist
        
    def compute_elbo(self, data):
        """Compute evidence lower bound"""
        raise NotImplementedError
        
    def update_step(self, data, **kwargs):
        """Perform a single update step"""
        raise NotImplementedError
        
    def fit(self, data, **kwargs):
        """Fit the variational distribution to the posterior"""
        raise NotImplementedError
