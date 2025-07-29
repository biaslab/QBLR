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
from src.gstmm.vi.bbvi_dog import BBVIDoG

def ensure_dir(directory):
    from pathlib import Path
    Path(directory).mkdir(parents=True, exist_ok=True) 

def main():
    parser = argparse.ArgumentParser(description="Run Bayesian Logistic Regression with BBVI or BBVIDoG")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "breast_cancer", "sonar"], help="Dataset to use")
    parser.add_argument("--epochs", type=int, default=300, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--beta", type=float, default=0.01, help="Learning rate (only used for BBVI, ignored for BBVIDoG)")
    parser.add_argument("--n_samples", type=int, default=10, help="MC samples per ELBO estimate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--method", type=str, default="bbvi", choices=["bbvi", "bbvi_dog"], 
                        help="Optimization method: 'bbvi' for fixed learning rate, 'bbvi_dog' for automatic DoG learning rate")
    parser.add_argument("--reps", type=float, default=1e-6, help="Initial distance parameter for BBVIDoG (prevents zero learning rate)")
    parser.add_argument("--eps", type=float, default=1e-8, help="Numerical stability constant for BBVIDoG")
    parser.add_argument("--posterior_eval", action="store_true", help="Enable posterior sampling evaluation and uncertainty quantification")
    parser.add_argument("--n_posterior_samples", type=int, default=50, help="Number of posterior samples for uncertainty estimation")
    args = parser.parse_args()

    # Data loading (reuse from bayesian_logistic.py)
    from bayesian_logistic import load_dataset
    key = jr.PRNGKey(args.seed)
    key, subkey = jr.split(key)
    dataset = load_dataset(subkey, args.dataset)
    x_train, y_train, x_test, y_test = dataset

    n_features = x_train.shape[1]
    param_dim = n_features + 1

    print(f"Dataset: {args.dataset}")
    print(f"Features: {n_features}, Train samples: {x_train.shape[0]}, Test samples: {x_test.shape[0]}")
    print(f"Method: {args.method.upper()}")
    if args.method == "bbvi":
        print(f"Learning rate: {args.beta}")
    else:
        print(f"Learning rate: automatic (DoG method)")
    print("=" * 60)

    # Model and variational distribution
    model = BayesianLogisticRegression(input_dim=n_features)
    var_dist = StudentTDistribution(dim=param_dim, prior_a0=3.0, seed=args.seed)
    
    # Choose optimization method and training approach
    start_time = time.time()
    
    if args.posterior_eval:
        # Use enhanced evaluation with posterior sampling
        if args.method == "bbvi":
            vi = BBVI(model, var_dist)
            print("Starting BBVI training with posterior evaluation...")
            elbo_history, evaluation_metrics = vi.fit_with_evaluation(
                (x_train, y_train), test_data=(x_test, y_test),
                n_epochs=args.epochs, batch_size=args.batch_size, 
                beta=args.beta, n_samples=args.n_samples, 
                n_posterior_samples=args.n_posterior_samples, seed=args.seed
            )
        else:  # bbvi_dog
            vi = BBVIDoG(model, var_dist, reps=args.reps, eps=args.eps)
            print("Starting BBVIDoG training with posterior evaluation...")
            elbo_history, evaluation_metrics = vi.fit_with_evaluation(
                (x_train, y_train), test_data=(x_test, y_test),
                n_epochs=args.epochs, batch_size=args.batch_size, 
                n_samples=args.n_samples, n_posterior_samples=args.n_posterior_samples, 
                seed=args.seed
            )
        
        # Extract metrics
        accuracy = evaluation_metrics['map_accuracy']
        posterior_metrics = evaluation_metrics
        
    else:
        # Standard training without posterior evaluation
        if args.method == "bbvi":
            vi = BBVI(model, var_dist)
            print("Starting BBVI training (fixed learning rate)...")
            elbo_history = vi.fit((x_train, y_train), n_epochs=args.epochs, batch_size=args.batch_size, 
                                 beta=args.beta, n_samples=args.n_samples, seed=args.seed)
        else:  # bbvi_dog
            vi = BBVIDoG(model, var_dist, reps=args.reps, eps=args.eps)
            print("Starting BBVIDoG training (automatic learning rate)...")
            elbo_history = vi.fit((x_train, y_train), n_epochs=args.epochs, batch_size=args.batch_size, 
                                 n_samples=args.n_samples, seed=args.seed)
        
        # Simple accuracy evaluation
        mu = var_dist.mu
        y_pred_mean = model.predict_proba(-mu, x_test)
        y_pred_class = (y_pred_mean > 0.5).astype(int)
        accuracy = float(jnp.mean(y_pred_class == y_test))
        print(f"Test accuracy: {accuracy:.4f}")
        posterior_metrics = None
    
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")

    # Plot ELBO
    plt.figure(figsize=(8, 5))
    plt.plot(elbo_history)
    plt.xlabel("Epoch")
    plt.ylabel("ELBO")
    if args.method == "bbvi":
        plt.title(f"ELBO during BBVI training (fixed LR={args.beta})")
    else:
        plt.title("ELBO during BBVIDoG training (automatic LR)")
    plt.tight_layout()
    
    # Save results in method-specific directory
    result_dir = f"results/{args.method}"
    ensure_dir(result_dir)
    plt.savefig(f"{result_dir}/elbo_curve.png")
    plt.close()

    # Save metrics
    metrics = {
        "method": args.method,
        "learning_rate": args.beta if args.method == "bbvi" else "automatic",
        "accuracy": accuracy,
        "final_elbo": float(elbo_history[-1]),
        "training_time": training_time,
        "n_features": n_features,
        "n_train_samples": x_train.shape[0],
        "n_test_samples": x_test.shape[0],
        "n_epochs": args.epochs,
        "batch_size": args.batch_size,
        "n_samples": args.n_samples,
        "posterior_eval_enabled": args.posterior_eval,
    }
    
    if args.method == "bbvi_dog":
        metrics.update({
            "reps": args.reps,
            "eps": args.eps
        })
    
    # Add posterior metrics if available
    if args.posterior_eval and posterior_metrics is not None:
        metrics.update({
            "n_posterior_samples": args.n_posterior_samples,
            "map_accuracy": posterior_metrics['map_accuracy'],
            "predictive_posterior_acc_mean": posterior_metrics['acc_sample_mean'],
            "predictive_posterior_acc_std": posterior_metrics['acc_sample_std'],
            "predictive_posterior_acc_sem": posterior_metrics['acc_sample_sem'],
            "predictive_entropy_mean": posterior_metrics['predictive_entropy_mean'],
            "predictive_entropy_std": posterior_metrics['predictive_entropy_std'],
            "uncertainty_gap": posterior_metrics['map_accuracy'] - posterior_metrics['acc_sample_mean']
        })
    
    with open(f"{result_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Results saved to {result_dir}/")

if __name__ == "__main__":
    main() 