import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler


# --- Utility Functions (Adapted from bayesian_logistic.py) ---
def ensure_dir(directory):
    """Create directory if it doesn't exist"""
    Path(directory).mkdir(parents=True, exist_ok=True)


def setup_run(dataset_name, prefix="baseline"):
    """
    Set up a new experimental run directory for baseline results.
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{prefix}_{dataset_name}_{timestamp}"

    results_dir = "results_baseline"  # Separate directory for baseline
    ensure_dir(results_dir)

    run_dir = os.path.join(results_dir, run_id)
    ensure_dir(run_dir)

    log_file = os.path.join(run_dir, "run.log")
    return run_dir, log_file


def log_message(log_file, message):
    """Log a message to both console and log file"""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] {message}"
    print(log_entry)
    with open(log_file, "a") as f:
        f.write(log_entry + "\n")


# --- Data Loading (Adapted from bayesian_logistic.py, using NumPy) ---
def load_dataset(rng: np.random.Generator, dataset_name="synthetic"):
    """
    Load a dataset for baseline logistic regression.

    Args:
        rng: NumPy random generator for reproducibility.
        dataset_name: Name of the dataset ('synthetic', 'breast_cancer', or 'sonar').

    Returns:
        Dataset tuple (x_train, y_train, x_test, y_test) as NumPy arrays.
    """
    if dataset_name == "synthetic":
        n_samples = 200
        center1 = rng.normal(size=2) * 2
        center2 = rng.normal(size=2) * 2
        x1 = rng.normal(size=(n_samples // 2, 2)) + center1
        x2 = rng.normal(size=(n_samples // 2, 2)) + center2
        x = np.vstack([x1, x2])
        y = np.hstack([np.zeros(n_samples // 2), np.ones(n_samples // 2)])

        # Shuffle
        perm = rng.permutation(n_samples)
        x, y = x[perm], y[perm]

        # Standardize synthetic data
        scaler = StandardScaler()
        x = scaler.fit_transform(x)

        # Split
        train_size = int(0.8 * n_samples)
        x_train, x_test = x[:train_size], x[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        return x_train, y_train, x_test, y_test

    elif dataset_name == "breast_cancer":
        data = load_breast_cancer()
        x = data.data
        y = data.target
        # Use RobustScaler and clipping as in the BLR script
        scaler = RobustScaler()
        x = scaler.fit_transform(x)
        x = np.clip(x, -5, 5)
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42,
        )
        return x_train, y_train, x_test, y_test

    elif dataset_name == "sonar":
        data = fetch_openml(
            name="sonar",
            version=1,
            as_frame=False,
            parser="liac-arff",
        )  # Use as_frame=False
        x = data.data
        y = (np.array(data.target) == "Mine").astype(
            int,
        )  # Assuming 'Mine' vs 'Rock' labels
        # Standardize
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42,
        )
        return x_train, y_train, x_test, y_test

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# --- Main Execution ---
def run_baseline_logistic(dataset_name, seed):
    """
    Run baseline MLE Logistic Regression.
    """
    run_dir, log_file = setup_run(dataset_name)
    log_message(
        log_file,
        f"Starting baseline Logistic Regression for dataset: {dataset_name}",
    )

    # Set random seed for NumPy
    rng = np.random.default_rng(seed)

    # Load data
    log_message(log_file, f"Loading dataset: {dataset_name}")
    try:
        x_train, y_train, x_test, y_test = load_dataset(rng, dataset_name)
        log_message(
            log_file,
            f"Dataset loaded: Train={x_train.shape}, Test={x_test.shape}",
        )
    except Exception as e:
        log_message(log_file, f"Error loading dataset: {e}")
        raise

    # Initialize and train model
    # Using default C=1.0 for L2 regularization, can be tuned
    model = LogisticRegression(
        penalty="l2",
        random_state=seed,
        solver="liblinear",
        C=1.0,
    )
    log_message(log_file, "Training baseline model...")
    start_time = time.time()
    try:
        model.fit(x_train, y_train)
    except Exception as e:
        log_message(log_file, f"Error during training: {e}")
        raise
    training_time = time.time() - start_time
    log_message(log_file, f"Training completed in {training_time:.2f} seconds")

    # Evaluate on test set
    y_pred = model.predict(x_test)
    y_pred_proba = model.predict_proba(x_test)[:, 1]  # Prob for positive class

    accuracy = accuracy_score(y_test, y_pred)
    try:
        logloss = log_loss(y_test, y_pred_proba)
    except ValueError:
        logloss = float("nan")  # Can happen if predictions are exactly 0 or 1

    log_message(log_file, f"Test Accuracy: {accuracy:.4f}")
    log_message(log_file, f"Test Log Loss: {logloss:.4f}")

    # Save metrics
    metrics = {
        "accuracy": accuracy,
        "log_loss": logloss,
        "training_time": training_time,
        "n_features": x_train.shape[1],
        "n_train_samples": x_train.shape[0],
        "n_test_samples": x_test.shape[0],
    }
    metrics_path = os.path.join(run_dir, "metrics.json")
    try:
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)
        log_message(log_file, f"Metrics saved to: {metrics_path}")
    except Exception as e:
        log_message(log_file, f"Error saving metrics: {e}")

    log_message(log_file, "Baseline experiment completed successfully.")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Run Baseline Logistic Regression experiment",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="synthetic",
        choices=["synthetic", "breast_cancer", "sonar"],
        help="Dataset to use (default: synthetic)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        run_baseline_logistic(args.dataset, args.seed)
    except Exception as e:
        print(f"Experiment failed: {e}")
        # Optionally log to a general error file if run setup failed
        raise e
