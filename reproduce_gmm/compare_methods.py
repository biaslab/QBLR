import time

import autograd.numpy as np
import matplotlib.pyplot as plt
import pymanopt
from autograd.scipy.special import logsumexp
from gstmm import LineSearchMoG
from main import cost as smart_cost
from naive_gmm_direct import generate_blobs
from pymanopt import Problem
from pymanopt.manifolds import Euclidean, Product, SymmetricPositiveDefinite
from pymanopt.optimizers import SteepestDescent
from scipy.stats import multivariate_normal


def compare_methods(samples, K, max_iter=100, tol=1e-6):
    N, D = samples.shape

    # Define the naive cost function here
    @pymanopt.function.autograd(
        Product([Euclidean(K, D), SymmetricPositiveDefinite(D, k=K), Euclidean(K - 1)]),
    )
    def naive_cost(mus, Sigmas, v):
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

    # Time tracking and run naive method
    naive_start = time.time()

    # Create naive manifold and cost
    naive_manifold = Product(
        [Euclidean(K, D), SymmetricPositiveDefinite(D, k=K), Euclidean(K - 1)],
    )
    # Use the actual naive_cost
    naive_problem = Problem(naive_manifold, naive_cost)
    # Set log_verbosity=2 to capture cost history
    naive_optimizer = SteepestDescent(
        verbosity=1,
        max_iterations=max_iter,
        min_gradient_norm=tol,
        log_verbosity=2,
    )
    naive_result = naive_optimizer.run(naive_problem)
    naive_time = time.time() - naive_start

    # --- DEBUG: Print the log structure ---
    print("--- Naive Result Log ---")
    print(naive_result.log)
    print("------------------------")
    # --- END DEBUG ---

    # Extract naive cost history and negate for log-likelihood
    # Access cost via result.log['iterations']['cost']
    # Check if the log and the 'iterations' key exist and are not None
    if naive_result.log and naive_result.log.get("iterations") is not None:
        naive_likelihoods = [-c for c in naive_result.log["iterations"]["cost"]]
    else:
        print("Warning: Naive method log['iterations'] is missing or None.")
        naive_likelihoods = []

    # Extract parameters from naive method
    mu_hat = naive_result.point[0]
    Sigma_hat = naive_result.point[1]
    v_naive = naive_result.point[2]  # Renamed to avoid clash

    # Convert log weights to probabilities
    nu = np.append(v_naive, 0)
    pi_hat_naive = np.exp(nu)  # Renamed to avoid clash
    pi_hat_naive = pi_hat_naive / np.sum(pi_hat_naive)

    # Time tracking and run smart method
    smart_start = time.time()

    # Run smart method
    smart_manifold = Product([SymmetricPositiveDefinite(D + 1, k=K), Euclidean(K - 1)])
    # Use the imported smart_cost
    smart_problem = Problem(smart_manifold, smart_cost)
    # Set log_verbosity=2 to capture cost history
    smart_optimizer = SteepestDescent(
        verbosity=1,
        line_searcher=LineSearchMoG(),
        log_verbosity=2,
        max_iterations=max_iter,
        min_gradient_norm=tol,
    )
    smart_result = smart_optimizer.run(smart_problem)
    smart_time = time.time() - smart_start

    # --- DEBUG: Print the log structure ---
    print("--- Smart Result Log ---")
    print(smart_result.log)
    print("------------------------")
    # --- END DEBUG ---

    # Extract smart cost history and negate for log-likelihood
    # Access cost via result.log['iterations']['cost']
    # Check if the log and the 'iterations' key exist and are not None
    if smart_result.log and smart_result.log.get("iterations") is not None:
        smart_likelihoods = [-c for c in smart_result.log["iterations"]["cost"]]
    else:
        print("Warning: Smart method log['iterations'] is missing or None.")
        smart_likelihoods = []

    # Extract parameters from smart method
    S_opt = smart_result.point[0]
    v_smart = smart_result.point[1]  # Renamed

    mu1hat = S_opt[0][0:2, 2:3]
    Sigma1hat = S_opt[0][:2, :2] - mu1hat @ mu1hat.T
    mu2hat = S_opt[1][0:2, 2:3]
    Sigma2hat = S_opt[1][:2, :2] - mu2hat @ mu2hat.T
    mu3hat = S_opt[2][0:2, 2:3]
    Sigma3hat = S_opt[2][:2, :2] - mu3hat @ mu3hat.T

    pi_hat_smart = np.exp(np.concatenate([v_smart, [0]], axis=0))  # Renamed
    pi_hat_smart = pi_hat_smart / np.sum(pi_hat_smart)

    # Create a figure with 3 subplots
    plt.figure(figsize=(18, 6))

    # Plot 1: Log-likelihood evolution
    plt.subplot(1, 3, 1)
    plt.title("Log-Likelihood Evolution")

    plt.plot(naive_likelihoods, label="Naive Method", color="#1f77b4", linewidth=2)
    plt.plot(smart_likelihoods, label="Smart Method", color="#ff7f0e", linewidth=2)
    plt.xlabel("Iteration")
    plt.ylabel("Log-Likelihood")
    plt.legend()
    plt.grid(True)

    # Plot 2: Naive Method Components
    plt.subplot(1, 3, 2)
    plt.title("Naive Method Components")
    plt.scatter(
        samples[:, 0],
        samples[:, 1],
        alpha=0.1,
        color="gray",
        label="Data points",
    )
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for k in range(K):
        x = np.linspace(min(samples[:, 0]) - 1, max(samples[:, 0]) + 1, 100)
        y = np.linspace(min(samples[:, 1]) - 1, max(samples[:, 1]) + 1, 100)
        X, Y = np.meshgrid(x, y)
        pos = np.dstack((X, Y))
        # Use parameters extracted from naive_result
        rv = multivariate_normal(mu_hat[k], Sigma_hat[k])
        plt.contour(
            X,
            Y,
            rv.pdf(pos),
            levels=3,
            colors=colors[k],
            linestyles="-",
            alpha=0.7,
        )
        plt.scatter(
            mu_hat[k][0],
            mu_hat[k][1],
            color=colors[k],
            marker="x",
            s=100,
            label=f"Component {k+1}",
        )
    plt.legend()
    plt.grid(True)

    # Plot 3: Smart method components
    plt.subplot(1, 3, 3)
    plt.title("Smart Method Components")
    plt.scatter(
        samples[:, 0],
        samples[:, 1],
        alpha=0.1,
        color="gray",
        label="Data points",
    )
    for k in range(K):
        x = np.linspace(min(samples[:, 0]) - 1, max(samples[:, 0]) + 1, 100)
        y = np.linspace(min(samples[:, 1]) - 1, max(samples[:, 1]) + 1, 100)
        X, Y = np.meshgrid(x, y)
        pos = np.dstack((X, Y))

        # Use parameters extracted from smart_result
        mu_k = mu1hat.flatten() if k == 0 else (mu2hat.flatten() if k == 1 else mu3hat.flatten())
        Sigma_k = Sigma1hat if k == 0 else (Sigma2hat if k == 1 else Sigma3hat)

        rv_smart = multivariate_normal(mu_k, Sigma_k)
        plt.contour(
            X,
            Y,
            rv_smart.pdf(pos),
            levels=3,
            colors=colors[k],
            linestyles="-",
            alpha=0.7,
        )
        plt.scatter(
            mu_k[0],
            mu_k[1],
            color=colors[k],
            marker="x",
            s=100,
            label=f"Component {k+1}",
        )
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("method_comparison.png", dpi=300)
    plt.close()

    # Create a separate figure for log-likelihood evolution (redundant now, but kept for consistency)
    plt.figure(figsize=(10, 6))
    plt.plot(naive_likelihoods, label="Naive Method", color="#1f77b4", linewidth=2)
    plt.plot(smart_likelihoods, label="Smart Method", color="#ff7f0e", linewidth=2)
    plt.xlabel("Iteration")
    plt.ylabel("Log-Likelihood")
    plt.title("Log-Likelihood Evolution During Optimization")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("loglikelihood_evolution.png", dpi=300)
    plt.close()

    # --- Return results ---
    return {
        "naive": {
            "time": naive_time,
            "loglikelihood": naive_likelihoods[-1]
            if naive_likelihoods
            else None,  # Handle empty list case
            "parameters": (mu_hat, Sigma_hat, pi_hat_naive),
        },
        "smart": {
            "time": smart_time,
            "loglikelihood": smart_likelihoods[-1]
            if smart_likelihoods
            else None,  # Handle empty list case
            "parameters": (
                (mu1hat, mu2hat, mu3hat),
                (Sigma1hat, Sigma2hat, Sigma3hat),
                pi_hat_smart,
            ),
        },
    }


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)

    # Parameters
    N, D, K = 1000, 2, 3
    pi = [0.1, 0.6, 0.3]
    mu = [np.array([-4, 1]), np.array([0, 0]), np.array([2, -1])]
    Sigma = [
        np.array([[3, 0], [0, 1]]),
        np.array([[1, 1.0], [1, 3]]),
        0.5 * np.eye(2),
    ]

    # Generate data
    samples, components = generate_blobs(N, D, K, pi, mu, Sigma)

    # Compare methods
    results = compare_methods(samples, K)

    # Print results
    print("\nComparison Results:")
    print("------------------")
    print("Naive Method:")
    print(f"  Time: {results['naive']['time']:.2f} seconds")
    # Check if loglikelihood exists before printing
    if results["naive"]["loglikelihood"] is not None:
        print(f"  Log-Likelihood: {results['naive']['loglikelihood']:.2f}")
    else:
        print("  Log-Likelihood: Not available")

    print("\nSmart Method:")
    print(f"  Time: {results['smart']['time']:.2f} seconds")
    # Check if loglikelihood exists before printing
    if results["smart"]["loglikelihood"] is not None:
        print(f"  Log-Likelihood: {results['smart']['loglikelihood']:.2f}")
    else:
        print("  Log-Likelihood: Not available")

    # Print parameter comparison
    print("\nParameter Comparison:")
    print("--------------------")
    for k in range(K):
        print(f"\nComponent {k+1}:")
        print("Naive method:")
        print(f"  Mean: {results['naive']['parameters'][0][k]}")
        print(f"  Covariance:\n{results['naive']['parameters'][1][k]}")
        print(f"  Weight: {results['naive']['parameters'][2][k]:.3f}")

        print("\nSmart method:")
        # Make sure smart parameters access is correct
        mu_smart_k = results["smart"]["parameters"][0][k].flatten()
        Sigma_smart_k = results["smart"]["parameters"][1][k]
        pi_smart_k = results["smart"]["parameters"][2][k]
        print(f"  Mean: {mu_smart_k}")
        print(f"  Covariance:\n{Sigma_smart_k}")
        print(f"  Weight: {pi_smart_k:.3f}")
