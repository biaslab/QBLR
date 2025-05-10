class VariationalDistribution:
    """Base class for variational distributions"""
    
    def __init__(self):
        """Initialize the variational distribution"""
        pass
    
    def sample(self, n_samples=1, key=None):
        """Sample from the variational distribution"""
        raise NotImplementedError
        
    def log_prob(self, samples):
        """Compute log probability of samples"""
        raise NotImplementedError
        
    def get_params(self):
        """Get distribution parameters"""
        raise NotImplementedError
        
    def set_params(self, params):
        """Set distribution parameters"""
        raise NotImplementedError
    
    def natural_gradient_update(self, targets, beta):
        """Update parameters using natural gradient"""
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
        """
        Initialize the variational inference algorithm.
        
        Args:
            model: Bayesian model
            variational_dist: Variational distribution
        """
        self.model = model
        self.variational_dist = variational_dist
    
    def fit(self, data, n_epochs=500, batch_size=32, beta=0.01, verbose=True):
        """
        Fit the model using variational inference.
        
        Args:
            data: Tuple of (x, y) data
            n_epochs: Number of epochs
            batch_size: Batch size
            beta: Step size
            verbose: Whether to print progress
            
        Returns:
            List of ELBO values during training
        """
        raise NotImplementedError
    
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
        raise NotImplementedError
