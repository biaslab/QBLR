import argparse
import json
import time
from pathlib import Path

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import matplotlib.pyplot as plt

from src.gstmm.vi.models.logistic import BayesianLogisticRegression
from src.gstmm.vi.vi_distributions import StudentTDistribution
from src.gstmm.vi.bbvi import BBVI

def ensure_dir(directory):
    from pathlib import Path
    Path(directory).mkdir(parents=True, exist_ok=True) 

def main():
    parser = argparse.ArgumentParser(description="Run Bayesian Logistic Regression with BBVI (no score)")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "breast_cancer", "sonar"], help="Dataset to use")
    parser.add_argument("--epochs", type=int, default=300, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--beta", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--n_samples", type=int, default=10, help="MC samples per ELBO estimate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Data loading (reuse from bayesian_logistic.py)
    from bayesian_logistic import load_dataset
    key = jr.PRNGKey(args.seed)
    key, subkey = jr.split(key)
    dataset = load_dataset(subkey, args.dataset)
    x_train, y_train, x_test, y_test = dataset

    n_features = x_train.shape[1]
    param_dim = n_features + 1

    # Model and variational distribution
    model = BayesianLogisticRegression(input_dim=n_features)
    var_dist = StudentTDistribution(dim=param_dim, prior_a0=3.0, seed=args.seed)
    vi = BBVI(model, var_dist)

    # Training
    print("Starting BBVI training...")
    start_time = time.time()
    elbo_history = vi.fit((x_train, y_train), n_epochs=args.epochs, batch_size=args.batch_size, beta=args.beta, n_samples=args.n_samples, seed=args.seed)
    print(f"Training completed in {time.time() - start_time:.2f} seconds")

    # Evaluate
    mu = var_dist.mu
    sigma = var_dist.sigma
    # Predictive mean: use mean of q(z)
    y_pred_mean = model.predict_proba(-mu, x_test)
    y_pred_class = (y_pred_mean > 0.5).astype(int)
    accuracy = float(jnp.mean(y_pred_class == y_test))
    print(f"Test accuracy: {accuracy:.4f}")

    # Plot ELBO
    plt.figure(figsize=(8, 5))
    plt.plot(elbo_history)
    plt.xlabel("Epoch")
    plt.ylabel("ELBO")
    plt.title("ELBO during BBVI training (no score)")
    plt.tight_layout()
    ensure_dir("results/bbvi")
    plt.savefig("results/bbvi/elbo_curve.png")
    plt.close()

    # Save metrics
    metrics = {
        "accuracy": accuracy,
        "final_elbo": float(elbo_history[-1]),
        "n_features": n_features,
        "n_train_samples": x_train.shape[0],
        "n_test_samples": x_test.shape[0],
    }
    with open("results/bbvi/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print("Results saved to results/bbvi/")

if __name__ == "__main__":
    main() 