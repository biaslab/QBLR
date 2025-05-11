import matplotlib.pyplot as plt
import numpy as np

# Import pymanopt components
import pymanopt
import torch
from autograd.scipy.special import gammaln, logsumexp
from gstmm.tmixfit import STMMVectorized
from pymanopt import Problem
from pymanopt.manifolds import Euclidean, Product, SymmetricPositiveDefinite
from pymanopt.optimizers import ConjugateGradient, SteepestDescent
from scipy.special import gamma


def generate_student_t_blobs(N, D, K, pi, mu, Sigma, dof):
    """
    Generate synthetic data from a Student-T Mixture Model.

    Args:
        N: Number of data points
        D: Dimension of the data
        K: Number of mixture components
        pi: Mixture weights
        mu: List of mean vectors
        Sigma: List of scale matrices
        dof: List of degrees of freedom

    Returns:
        samples: N x D array of data points
        components: N array of component assignments
    """
    components = np.random.choice(K, size=N, p=pi)
    samples = np.zeros((N, D))
    for k in range(K):
        indices = k == components
        n_k = indices.sum()

        # Generate multivariate Student-T samples
        # For each component, generate n_k samples from multivariate Student-T
        # Using the fact that T = mu + X/sqrt(u/dof) where X ~ N(0, Sigma) and u ~ Chi^2(dof)
        normal_samples = np.random.multivariate_normal(np.zeros(D), Sigma[k], n_k)
        chi2_samples = np.random.chisquare(dof[k], n_k) / dof[k]
        t_samples = mu[k] + normal_samples / np.sqrt(chi2_samples.reshape(-1, 1))
        samples[indices, :] = t_samples

    return samples, components


def naive_stmm_optimization(
    samples,
    K,
    max_iter=100,
    tol=1e-6,
    init_dof=10.0,
    optimizer_type="steepest",
):
    """
    Naive implementation of Student-T Mixture Model optimization using separate
    manifolds for means, scales, and degrees of freedom.

    Args:
        samples: N x D array of data points
        K: Number of mixture components
        max_iter: Maximum number of iterations
        tol: Convergence tolerance
        init_dof: Initial value for degrees of freedom
        optimizer_type: Type of optimizer to use ("steepest" or "conjugate")

    Returns:
        Estimated parameters: [mu, Sigma, dof, pi, log_likelihoods]
    """
    N, D = samples.shape

    # Define the product manifold with separate components for
    # - each mean (Euclidean(D))
    # - each scale matrix (SymmetricPositiveDefinite(D))
    # - each degree of freedom (ParametrizedPositiveReals)
    # - mixture weights (Euclidean(K-1))

    # Create the product manifold
    manifold = Product(
        [
            Euclidean(K, D),  # Means
            SymmetricPositiveDefinite(D, k=K),  # Scale matrices
            Euclidean(K),  # Degrees of freedom (parametrized as log(dof))
            Euclidean(K - 1),  # Mixture weights
        ],
    )

    # Define the cost function
    @pymanopt.function.autograd(manifold)
    def cost(mus, Sigmas, log_dofs, v):
        # Transform log_dofs to ensure positivity
        dofs = np.exp(log_dofs)

        # Compute mixture weights using log-sum-exp trick
        nu = np.append(v, 0)
        alpha = np.exp(nu)
        alpha = alpha / np.sum(alpha)

        # Initialize log probabilities
        log_q = []

        # Compute log-likelihood for each component
        for k in range(K):
            # Compute constants for multivariate t-distribution
            dof_k = dofs[k]

            # Compute normalized term for Student-T PDF
            const = (
                gammaln((dof_k + D) / 2.0)
                - gammaln(dof_k / 2.0)
                - (D / 2.0) * np.log(dof_k * np.pi)
                - 0.5 * np.linalg.slogdet(Sigmas[k])[1]
            )

            # Compute differences: (N, D)
            diff = samples - mus[k].reshape(1, D)

            # Compute Mahalanobis distance
            Sigma_inv = np.linalg.inv(Sigmas[k])
            quad = np.sum(diff @ Sigma_inv * diff, axis=1)

            # Compute Student-T log-density
            log_density = const - ((dof_k + D) / 2.0) * np.log(1.0 + quad / dof_k)
            log_q.append(log_density)

        # Stack the log probabilities
        log_q = np.stack(log_q)

        # Compute mixture log-likelihood
        loglikvec = logsumexp(np.log(alpha).reshape(-1, 1) + log_q, axis=0)

        # Return negative log-likelihood
        return -np.sum(loglikvec)

    # Create the optimization problem
    problem = Problem(manifold, cost)

    # Choose the optimizer based on optimizer_type
    if optimizer_type.lower() == "conjugate":
        optimizer = ConjugateGradient(
            beta_rule="HestenesStiefel",  # Default rule
            verbosity=1,
            max_iterations=max_iter,
            min_gradient_norm=tol,
            log_verbosity=2,  # Track cost at each iteration
        )
    else:  # Default to steepest descent
        optimizer = SteepestDescent(
            verbosity=1,
            max_iterations=max_iter,
            min_gradient_norm=tol,
            log_verbosity=2,  # Track cost at each iteration
        )

    # Use initialization for degrees of freedom
    init_log_dofs = np.log(np.ones(K) * init_dof)

    # Random initialization for means - pick K random data points
    idx = np.random.choice(N, K, replace=False)
    init_means = samples[idx]

    # Initialize scale matrices with identity matrices
    init_scales = np.array([np.eye(D) for _ in range(K)])

    # Initialize mixture weights uniformly
    init_weights = np.zeros(K - 1)

    # Run the optimization with the specified initial point
    result = optimizer.run(
        problem,
        initial_point=[init_means, init_scales, init_log_dofs, init_weights],
    )

    mus = result.point[0]
    Sigmas = result.point[1]
    dofs = np.exp(result.point[2])  # Convert back from log space
    v = result.point[3]

    # Convert log weights to probabilities
    nu = np.append(v, 0)
    pi = np.exp(nu)
    pi = pi / np.sum(pi)

    # Extract log-likelihoods from the optimization history
    # Note: The cost function returns negative log-likelihood, so we negate to get log-likelihood
    log_likelihoods = None
    if result.log and "iterations" in result.log and "cost" in result.log["iterations"]:
        log_likelihoods = [-cost for cost in result.log["iterations"]["cost"]]

    return mus, Sigmas, dofs, pi, log_likelihoods, optimizer_type


def vectorized_stmm_optimization(samples, K, max_iter=100, init_dof=10.0):
    """
    Run Student-T Mixture Model optimization using vectorized implementation from gstmm.

    Args:
        samples: N x D array of data points
        K: Number of mixture components
        max_iter: Maximum number of iterations
        init_dof: Initial value for degrees of freedom

    Returns:
        Estimated parameters: [mu, Sigma, dof, pi, log_likelihoods]
    """
    N, D = samples.shape

    # Convert numpy array to torch tensor with double precision (float64)
    samples_tensor = torch.from_numpy(samples).to(torch.float64)

    # Initialize and run vectorized STMM with the same precision
    model = STMMVectorized(p=D, g=K, v=init_dof, tune_v=True)

    # Fit the model
    log_likelihoods = model.fit(samples_tensor, num_iters=max_iter)

    # Extract parameters
    mu = model.mus.detach().cpu().numpy()
    Sigma = model.Sigmas.detach().cpu().numpy()
    dof = model.vs.detach().cpu().numpy()
    pi = model.pi.detach().cpu().numpy()

    return mu, Sigma, dof, pi, log_likelihoods


def plot_stmm_results(samples, components, mu, Sigma, dof, pi):
    """
    Plot the STMM results.

    Args:
        samples: N x D array of data points
        components: N array of true component assignments
        mu: List of K mean vectors
        Sigma: List of K scale matrices
        dof: List of K degrees of freedom
        pi: K array of mixture weights
    """
    N, D = samples.shape
    K = len(mu)

    if D != 2:
        print("Plotting only supported for 2D data")
        return

    plt.figure(figsize=(10, 8))

    # Plot data points
    colors = ["r", "g", "b", "c", "m", "y"]
    colors = colors[:K]  # Limit colors to the number of components

    for k in range(K):
        indices = k == components
        plt.scatter(
            samples[indices, 0],
            samples[indices, 1],
            alpha=0.4,
            color=colors[k],
            label=f"Cluster {k+1}",
        )

    # Create grid for contours
    x_grid = np.linspace(min(samples[:, 0]) - 1, max(samples[:, 0]) + 1, 100)
    y_grid = np.linspace(min(samples[:, 1]) - 1, max(samples[:, 1]) + 1, 100)
    X, Y = np.meshgrid(x_grid, y_grid)
    grid_points = np.column_stack((X.ravel(), Y.ravel()))

    # Calculate mixture density
    Z = np.zeros((len(grid_points),))
    for k in range(K):
        # Create Student-T PDF at grid points
        density = np.zeros((len(grid_points),))
        diff = grid_points - mu[k]
        mahalanobis = np.sum(diff @ np.linalg.inv(Sigma[k]) * diff, axis=1)

        # Constants for Student-T PDF
        const = gamma((dof[k] + D) / 2.0) / (
            gamma(dof[k] / 2.0) * (dof[k] * np.pi) ** (D / 2.0) * np.sqrt(np.linalg.det(Sigma[k]))
        )

        # Student-T density
        density = const * (1 + mahalanobis / dof[k]) ** (-(dof[k] + D) / 2.0)
        Z += pi[k] * density

    # Plot contours
    Z = Z.reshape(X.shape)
    plt.contour(X, Y, Z, levels=10, alpha=0.7, cmap="viridis")

    # Plot component centers
    for k in range(K):
        plt.scatter(
            mu[k][0],
            mu[k][1],
            s=100,
            c=colors[k],
            marker="X",
            edgecolors="k",
            linewidths=1,
            label=f"Mean {k+1}",
        )

    plt.title("Student-T Mixture Model: Data Points and Inferred Distributions")
    plt.legend()
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("stmm_results.png")
    plt.show()


def plot_loglikelihood(log_likelihoods, title="Log-Likelihood Evolution"):
    """
    Plot the log-likelihood progression during optimization.

    Args:
        log_likelihoods: List of log-likelihood values per iteration
        title: Title for the plot
    """
    if log_likelihoods is None or len(log_likelihoods) == 0:
        print("No log-likelihood data available to plot.")
        return

    plt.figure(figsize=(10, 6))
    iterations = np.arange(len(log_likelihoods))
    plt.plot(iterations, log_likelihoods, marker="o", linestyle="-", markersize=4)
    plt.xlabel("Iteration")
    plt.ylabel("Log-Likelihood")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("stmm_loglikelihood.png")
    plt.show()


def plot_combined_results(
    samples,
    components,
    mu,
    Sigma,
    dof,
    pi,
    log_likelihoods,
    title_suffix="",
):
    """
    Create a combined plot showing both log-likelihood evolution and STMM clustering results
    in a single figure with multiple subplots.

    Args:
        samples: N x D array of data points
        components: N array of true component assignments
        mu: List of K mean vectors
        Sigma: List of K scale matrices
        dof: List of K degrees of freedom
        pi: K array of mixture weights
        log_likelihoods: List of log-likelihood values per iteration
        title_suffix: Suffix for the plot title
    """
    N, D = samples.shape
    K = len(mu)

    if D != 2:
        print("Warning: Clustering visualization only supported for 2D data")

    if log_likelihoods is None or len(log_likelihoods) == 0:
        print("Warning: No log-likelihood data available to plot")
        has_loglik = False
    else:
        has_loglik = True

    # Create a figure with subplots
    fig = plt.figure(figsize=(16, 8))

    # Plot log-likelihood evolution
    if has_loglik:
        ax1 = fig.add_subplot(1, 2, 1)
        iterations = np.arange(len(log_likelihoods))
        ax1.plot(iterations, log_likelihoods, marker="o", linestyle="-", markersize=4)
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Log-Likelihood")
        ax1.set_title("Log-Likelihood Evolution" + title_suffix)
        ax1.grid(True)

    # Plot STMM clustering results
    ax2 = fig.add_subplot(1, 2, 2)

    # Plot data points
    colors = ["r", "g", "b", "c", "m", "y"]
    colors = colors[:K]  # Limit colors to the number of components

    for k in range(K):
        indices = k == components
        ax2.scatter(
            samples[indices, 0],
            samples[indices, 1],
            alpha=0.4,
            color=colors[k],
            label=f"Cluster {k+1}",
        )

    # Create grid for contours
    x_grid = np.linspace(min(samples[:, 0]) - 1, max(samples[:, 0]) + 1, 100)
    y_grid = np.linspace(min(samples[:, 1]) - 1, max(samples[:, 1]) + 1, 100)
    X, Y = np.meshgrid(x_grid, y_grid)
    grid_points = np.column_stack((X.ravel(), Y.ravel()))

    # Calculate mixture density
    Z = np.zeros((len(grid_points),))
    for k in range(K):
        # Create Student-T PDF at grid points
        density = np.zeros((len(grid_points),))
        diff = grid_points - mu[k]
        mahalanobis = np.sum(diff @ np.linalg.inv(Sigma[k]) * diff, axis=1)

        # Constants for Student-T PDF
        const = gamma((dof[k] + D) / 2.0) / (
            gamma(dof[k] / 2.0) * (dof[k] * np.pi) ** (D / 2.0) * np.sqrt(np.linalg.det(Sigma[k]))
        )

        # Student-T density
        density = const * (1 + mahalanobis / dof[k]) ** (-(dof[k] + D) / 2.0)
        Z += pi[k] * density

    # Plot contours
    Z = Z.reshape(X.shape)
    ax2.contour(X, Y, Z, levels=10, alpha=0.7, cmap="viridis")

    # Plot component centers
    for k in range(K):
        ax2.scatter(
            mu[k][0],
            mu[k][1],
            s=100,
            c=colors[k],
            marker="X",
            edgecolors="k",
            linewidths=1,
            label=f"Mean {k+1}",
        )

    ax2.set_title("Student-T Mixture Model Clustering Results" + title_suffix)
    ax2.legend()
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("stmm_combined_results" + title_suffix + ".png", dpi=300)
    plt.show()


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)

    # Number of data points, dimension, and number of clusters
    N, D, K = 1000, 2, 3

    # True parameters
    pi = [0.2, 0.5, 0.3]
    mu = [np.array([-4, 1]), np.array([0, 0]), np.array([3, -2])]
    Sigma = [
        np.array([[2, 0.5], [0.5, 1]]),
        np.array([[1, -0.7], [-0.7, 2]]),
        np.array([[1.5, 0], [0, 0.8]]),
    ]
    # Degrees of freedom - lower values (3-10) give heavier tails
    dof = [5, 8, 15]

    # Generate data
    print("Generating synthetic data from Student-T mixture...")
    samples, components = generate_student_t_blobs(N, D, K, pi, mu, Sigma, dof)

    # Compare multiple optimization methods
    print("\n1. Running Steepest Descent optimization...")
    mu_hat1, Sigma_hat1, dof_hat1, pi_hat1, log_likelihoods1, opt_type1 = naive_stmm_optimization(
        samples,
        K,
        optimizer_type="steepest",
    )

    print("\n2. Running Conjugate Gradient optimization...")
    mu_hat2, Sigma_hat2, dof_hat2, pi_hat2, log_likelihoods2, opt_type2 = naive_stmm_optimization(
        samples,
        K,
        optimizer_type="conjugate",
    )

    print("\n3. Running vectorized STMM implementation...")
    mu_hat3, Sigma_hat3, dof_hat3, pi_hat3, log_likelihoods3 = vectorized_stmm_optimization(
        samples,
        K,
    )

    # Print results for all methods
    methods = ["Steepest Descent", "Conjugate Gradient", "Vectorized STMM (gstmm)"]
    all_mu = [mu_hat1, mu_hat2, mu_hat3]
    all_Sigma = [Sigma_hat1, Sigma_hat2, Sigma_hat3]
    all_dof = [dof_hat1, dof_hat2, dof_hat3]
    all_pi = [pi_hat1, pi_hat2, pi_hat3]
    all_ll = [log_likelihoods1, log_likelihoods2, log_likelihoods3]

    for i, method in enumerate(methods):
        print(f"\n--- {method} Results ---")
        for k in range(K):
            print(f"\nComponent {k+1}:")
            print(f"Mean: {all_mu[i][k]}")
            print(f"Scale matrix:\n{all_Sigma[i][k]}")
            print(f"Degrees of freedom: {all_dof[i][k]:.2f}")
            print(f"Weight: {all_pi[i][k]:.2f}")

        # Plot combined results for this method
        print(f"\nPlotting combined results for {method}...")
        plot_combined_results(
            samples,
            components,
            all_mu[i],
            all_Sigma[i],
            all_dof[i],
            all_pi[i],
            all_ll[i],
            title_suffix=f" ({method})",
        )

    # Compare log-likelihoods from all methods
    print("\nPlotting comparison of log-likelihoods...")
    plt.figure(figsize=(12, 6))

    # Plot data for all methods
    colors = ["blue", "green", "orange"]
    markers = ["o", "^", "s"]

    for i, method in enumerate(methods):
        if all_ll[i] is not None:
            iterations = np.arange(len(all_ll[i]))
            plt.plot(
                iterations,
                all_ll[i],
                marker=markers[i],
                color=colors[i],
                linestyle="-",
                markersize=4,
                label=f"{method}",
            )

    plt.xlabel("Iteration")
    plt.ylabel("Log-Likelihood")
    plt.title("Comparison of Log-Likelihood Evolution Between Methods")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("stmm_method_comparison.png", dpi=300)
    plt.show()
