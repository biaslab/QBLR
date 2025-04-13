import autograd.numpy as np
from autograd.scipy.special import logsumexp
from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt

# Setup optimization
import pymanopt
from pymanopt import Problem
from pymanopt.manifolds import Euclidean, Product, SymmetricPositiveDefinite
from pymanopt.optimizers import SteepestDescent

from gstmm import LineSearchMoG

def generate_blobs(N, D, K, pi, mu, Sigma):
    components = np.random.choice(K, size=N, p=pi)
    samples = np.zeros((N, D))
    for k in range(K):
        indices = k == components
        n_k = indices.sum()
        samples[indices, :] = np.random.multivariate_normal(mu[k], Sigma[k], n_k)
    return samples, components


np.random.seed(42)

np.set_printoptions(precision=2)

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

manifold = Product([SymmetricPositiveDefinite(D + 1, k=K), Euclidean(K - 1)])

@pymanopt.function.autograd(manifold)
def cost(S, v):
    nu = np.append(v, 0)
    logdetS = np.expand_dims(np.linalg.slogdet(S)[1], 1)
    y = np.concatenate([samples.T, np.ones((1, N))], axis=0)
    y = np.expand_dims(y, 0)
    log_q = -0.5 * (np.sum(y * np.linalg.solve(S, y), axis=1) + logdetS)
    alpha = np.exp(nu)
    alpha = alpha / np.sum(alpha)
    alpha = np.expand_dims(alpha, 1)
    loglikvec = logsumexp(np.log(alpha) + log_q, axis=0)
    print(sum(loglikvec))
    return -np.sum(loglikvec)

# Optimize
problem = Problem(manifold, cost)
optimizer = SteepestDescent(verbosity=1, line_searcher=LineSearchMoG())
Xopt = optimizer.run(problem).point

# Extract parameters
mu1hat = Xopt[0][0][0:2, 2:3]
Sigma1hat = Xopt[0][0][:2, :2] - mu1hat @ mu1hat.T
mu2hat = Xopt[0][1][0:2, 2:3]
Sigma2hat = Xopt[0][1][:2, :2] - mu2hat @ mu2hat.T
mu3hat = Xopt[0][2][0:2, 2:3]
Sigma3hat = Xopt[0][2][:2, :2] - mu3hat @ mu3hat.T
pihat = np.exp(np.concatenate([Xopt[1], [0]], axis=0))
pihat = pihat / np.sum(pihat)

# Plotting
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
for k, (mu, Sigma, pi_k) in enumerate([(mu1hat, Sigma1hat, pihat[0]), 
                                      (mu2hat, Sigma2hat, pihat[1]), 
                                      (mu3hat, Sigma3hat, pihat[2])]):
    mvn = multivariate_normal(mean=mu.flatten(), cov=Sigma)
    Z += pi_k * mvn.pdf(grid_points)

# Plot contours
Z = Z.reshape(X.shape)
plt.contour(X, Y, Z, levels=10, alpha=0.7, cmap='viridis')

plt.title('Gaussian Mixture Model: Data Points and Inferred Distributions')
plt.legend()
plt.axis('equal')
plt.grid(True, alpha=0.3)
plt.show()

