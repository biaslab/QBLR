import numpy as np
import autograd.numpy as np
from autograd.scipy.special import logsumexp
from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt

# Import pymanopt components
import pymanopt
from pymanopt import Problem
from pymanopt.manifolds import Euclidean, Product, SymmetricPositiveDefinite
from pymanopt.optimizers import SteepestDescent

def generate_blobs(N, D, K, pi, mu, Sigma):
    """
    Generate synthetic data from a Gaussian Mixture Model.
    
    Args:
        N: Number of data points
        D: Dimension of the data
        K: Number of mixture components
        pi: Mixture weights
        mu: List of mean vectors
        Sigma: List of covariance matrices
        
    Returns:
        samples: N x D array of data points
        components: N array of component assignments
    """
    components = np.random.choice(K, size=N, p=pi)
    samples = np.zeros((N, D))
    for k in range(K):
        indices = k == components
        n_k = indices.sum()
        samples[indices, :] = np.random.multivariate_normal(mu[k], Sigma[k], n_k)
    return samples, components

def naive_gmm_optimization(samples, K, max_iter=100, tol=1e-6):
    """
    Naive implementation of GMM optimization using separate manifolds for means and covariances.
    
    Args:
        samples: N x D array of data points
        K: Number of mixture components
        max_iter: Maximum number of iterations
        tol: Convergence tolerance
        
    Returns:
        Estimated parameters: [mu, Sigma, pi]
    """
    N, D = samples.shape
    
    # Define the product manifold with separate components for each mean and covariance
    # For each component k:
    #   - Euclidean(D) for the mean vector
    #   - SymmetricPositiveDefinite(D) for the covariance matrix
    # Plus Euclidean(K-1) for the mixture weights

    # Create the product manifold
    manifold = Product([Euclidean(K, D), SymmetricPositiveDefinite(D, k=K), Euclidean(K-1)])
    
    # Define the cost function
    # Define the cost function
    @pymanopt.function.autograd(manifold)
    def cost(mus, Sigmas, v):
        # Compute mixture weights using log-sum-exp trick
        nu = np.append(v, 0)
        alpha = np.exp(nu)
        alpha = alpha / np.sum(alpha)
        
        # Initialize log probabilities
        log_q = []
        
        # Compute log-likelihood for each component
        for k in range(K):
            # Compute differences: (N, D)
            diff = samples - mus[k].reshape(1, D)
            
            # Get inverse and log determinant
            Sigma_inv = np.linalg.inv(Sigmas[k])
            logdet = np.linalg.slogdet(Sigmas[k])[1]
            
            # Compute quadratic term: (N,)
            quad = np.sum(diff @ Sigma_inv * diff, axis=1)
            
            # Store log probability for component k
            log_q.append(-0.5 * quad - 0.5 * logdet - 0.5 * D * np.log(2 * np.pi))
        
        # Stack the log probabilities
        log_q = np.stack(log_q)
        
        # Compute mixture log-likelihood
        loglikvec = logsumexp(np.log(alpha).reshape(-1, 1) + log_q, axis=0)
        
        # Return negative log-likelihood
        return -np.sum(loglikvec)
    
    # Create the optimization problem
    problem = Problem(manifold, cost)
    
    # Define a simple optimizer
    optimizer = SteepestDescent(
        verbosity=1,
        max_iterations=max_iter,
        min_gradient_norm=tol
    )
    
    # Run the optimization
    result = optimizer.run(problem)

    mus = result.point[0]
    Sigmas = result.point[1]
    v = result.point[2] 
    
    # Convert log weights to probabilities
    nu = np.append(v, 0)
    pi = np.exp(nu)
    pi = pi / np.sum(pi)

    return mus, Sigmas, pi

def plot_gmm_results(samples, components, mu, Sigma, pi):
    """
    Plot the GMM results.
    
    Args:
        samples: N x D array of data points
        components: N array of true component assignments
        mu: List of K mean vectors
        Sigma: List of K covariance matrices
        pi: K array of mixture weights
    """
    N, D = samples.shape
    K = len(mu)
    
    plt.figure(figsize=(10, 8))
    
    # Plot data points
    colors = ["r", "g", "b"]
    for k in range(K):
        indices = k == components
        plt.scatter(samples[indices, 0], samples[indices, 1], 
                   alpha=0.4, color=colors[k], label=f'Cluster {k+1}')
    
    # Create grid for contours
    x_grid = np.linspace(min(samples[:, 0]) - 1, max(samples[:, 0]) + 1, 100)
    y_grid = np.linspace(min(samples[:, 1]) - 1, max(samples[:, 1]) + 1, 100)
    X, Y = np.meshgrid(x_grid, y_grid)
    grid_points = np.column_stack((X.ravel(), Y.ravel()))
    
    # Calculate mixture density
    Z = np.zeros((len(grid_points),))
    for k in range(K):
        mvn = multivariate_normal(mean=mu[k], cov=Sigma[k])
        Z += pi[k] * mvn.pdf(grid_points)
    
    # Plot contours
    Z = Z.reshape(X.shape)
    plt.contour(X, Y, Z, levels=10, alpha=0.7, cmap='viridis')
    
    plt.title('Gaussian Mixture Model: Data Points and Inferred Distributions')
    plt.legend()
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.savefig('gmm_results.png')

if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Number of data points, dimension, and number of clusters
    N, D, K = 1000, 2, 3
    
    # True parameters
    pi = [0.1, 0.6, 0.3]
    mu = [np.array([-4, 1]), np.array([0, 0]), np.array([2, -1])]
    Sigma = [
        np.array([[3, 0], [0, 1]]),
        np.array([[1, 1.0], [1, 3]]),
        0.5 * np.eye(2),
    ]
    
    # Generate data
    samples, components = generate_blobs(N, D, K, pi, mu, Sigma)
    
    # Run naive GMM optimization using separate manifolds for means and covariances
    mu_hat, Sigma_hat, pi_hat = naive_gmm_optimization(samples, K)
    
    # Plot results
    plot_gmm_results(samples, components, mu_hat, Sigma_hat, pi_hat) 