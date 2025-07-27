import argparse
import datetime
import json
import os
import time
from pathlib import Path

import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
from gstmm.vi.models.logistic import BayesianLogisticRegression
from gstmm.vi.natgrad import NaturalGradientVI
from gstmm.vi.vi_distributions import StudentTDistribution


# Create necessary directories
def ensure_dir(directory):
    """Create directory if it doesn't exist"""
    Path(directory).mkdir(parents=True, exist_ok=True)


# Default configuration
DEFAULT_CONFIG = {
    "synthetic": {
        "prior_a0": 3.0,
        "n_epochs": 300,
        "batch_size": 32,
        "beta": 0.01,
        "reduction_method": "PCA",
    },
    "breast_cancer": {
        "prior_a0": 3.0,
        "n_epochs": 300,
        "batch_size": 64,
        "beta": 0.00005,
        "reduction_method": "t-SNE",
    },
    "sonar": {
        "prior_a0": 3.0,
        "n_epochs": 500,
        "batch_size": 20,
        "beta": 0.0005,
        "reduction_method": "UMAP",
    },
}


def save_config(config, run_dir):
    """Save configuration to a file in the run directory"""
    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)


def load_config(config_path):
    """Load configuration from a JSON file"""
    if not os.path.exists(config_path):
        print(f"Config file {config_path} not found, using default config")
        return DEFAULT_CONFIG

    try:
        with open(config_path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading config file: {e}")
        print("Using default config")
        return DEFAULT_CONFIG


def setup_run(dataset_name, config=None):
    """
    Set up a new experimental run with directories and logging

    Args:
        dataset_name: Name of the dataset
        config: Optional configuration dict

    Returns:
        run_dir: Directory for this run
        config: Configuration for this run
        log_file: Path to log file
    """
    # Create timestamp for the run
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{dataset_name}_{timestamp}"

    # Create run directory
    results_dir = "results"
    ensure_dir(results_dir)

    run_dir = os.path.join(results_dir, run_id)
    ensure_dir(run_dir)

    # Create subdirectories
    plots_dir = os.path.join(run_dir, "plots")
    ensure_dir(plots_dir)

    # Set up logging
    log_file = os.path.join(run_dir, "run.log")

    # Get configuration
    if config is None:
        config = DEFAULT_CONFIG.get(dataset_name, DEFAULT_CONFIG["synthetic"])

    # Save configuration
    save_config({dataset_name: config}, run_dir)

    return run_dir, config, log_file


def log_message(log_file, message):
    """Log a message to both console and log file"""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] {message}"

    print(log_entry)

    with open(log_file, "a") as f:
        f.write(log_entry + "\n")


def visualize_high_dim_data(
    vi,
    dataset,
    dataset_name,
    reduction_method="t-SNE",
    plots_dir=".",
):
    """
    Create visualizations for high-dimensional datasets

    Args:
        vi: Trained NaturalGradientVI instance
        dataset: Dataset tuple (x_train, y_train, x_test, y_test)
        dataset_name: Name of the dataset
        reduction_method: Dimensionality reduction method ('PCA', 't-SNE', or 'UMAP')
        plots_dir: Directory to save plots
    """
    x_train, y_train, x_test, y_test = dataset
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    # Create figure with subplots
    plt.figure(figsize=(16, 14))

    # Combine train and test for dimensionality reduction
    all_data = jnp.vstack([x_train, x_test])
    all_labels = jnp.concatenate([y_train, y_test])

    # 1. Dimensionality reduction projection
    plt.subplot(2, 2, 1)

    # Check if reduction_method is valid
    valid_methods = ["PCA", "t-SNE", "UMAP"]
    if reduction_method not in valid_methods:
        print(
            f"Warning: Unknown reduction method '{reduction_method}'. Using t-SNE instead.",
        )
        reduction_method = "t-SNE"

    # Apply selected dimensionality reduction
    embedded = None
    title_prefix = ""

    if reduction_method == "PCA":
        # Apply PCA (fast and deterministic)
        reducer = PCA(n_components=2)
        embedded = reducer.fit_transform(all_data)
        title_prefix = "PCA"
        print("Computing PCA projection...")

        # Also compute explained variance for title
        explained_var = reducer.explained_variance_ratio_
        explained_var_txt = f"(explained var: {explained_var[0]:.2f}, {explained_var[1]:.2f})"

    elif reduction_method == "t-SNE":
        # Apply t-SNE (good for visualization, but stochastic)
        reducer = TSNE(
            n_components=2,
            random_state=42,
            perplexity=min(30, len(x_train) // 5),
        )
        print("Computing t-SNE embedding...")
        embedded = reducer.fit_transform(all_data)
        title_prefix = "t-SNE"
        explained_var_txt = ""

    elif reduction_method == "UMAP":
        # Try to use UMAP if available
        # Correct UMAP import
        import umap.umap_ as umap_module

        reducer = umap_module.UMAP(
            n_neighbors=min(15, len(x_train) // 5),
            min_dist=0.1,
            random_state=42,
        )
        print("Computing UMAP embedding...")
        embedded = reducer.fit_transform(all_data)
        title_prefix = "UMAP"
        explained_var_txt = ""

    # Separate train and test points
    train_embedded = embedded[: len(x_train)]
    test_embedded = embedded[len(x_train) :]

    # Plot training points
    for c in jnp.unique(y_train):
        mask = y_train == c
        plt.scatter(
            train_embedded[mask, 0],
            train_embedded[mask, 1],
            label=f"Train Class {c}",
            alpha=0.7,
            edgecolors="k",
        )

    # Plot test points with different marker
    for c in jnp.unique(y_test):
        mask = y_test == c
        plt.scatter(
            test_embedded[mask, 0],
            test_embedded[mask, 1],
            label=f"Test Class {c}",
            marker="s",
            alpha=0.9,
        )

    plt.legend()
    plt.xlabel(f"{title_prefix} Component 1")
    plt.ylabel(f"{title_prefix} Component 2")
    plt.title(f"{title_prefix} Projection of Data {explained_var_txt}".strip())

    # Add decision boundary if using PCA
    if reduction_method == "PCA" and embedded is not None:
        # Create a mesh grid in the embedded space
        h = 0.1
        margin = 0.5
        x_min, x_max = (
            train_embedded[:, 0].min() - margin,
            train_embedded[:, 0].max() + margin,
        )
        y_min, y_max = (
            train_embedded[:, 1].min() - margin,
            train_embedded[:, 1].max() + margin,
        )
        xx, yy = jnp.meshgrid(jnp.arange(x_min, x_max, h), jnp.arange(y_min, y_max, h))

        # Map back to original space (only possible with PCA)
        mesh_pca = jnp.c_[xx.ravel(), yy.ravel()]
        mesh_original = reducer.inverse_transform(mesh_pca)

        # Get predictions
        try:
            Z_mean, Z_std = vi.predict(mesh_original)
            Z_mean = Z_mean.reshape(xx.shape)

            # Plot the decision boundary as contour
            plt.contour(xx, yy, Z_mean, levels=[0.5], colors="k", linewidths=2)

            # Optionally: Add contours for probability
            plt.contourf(
                xx,
                yy,
                Z_mean,
                alpha=0.2,
                cmap=plt.cm.coolwarm,
                levels=jnp.linspace(0, 1, 11),
            )
        except Exception as e:
            print(f"Could not plot decision boundary: {e}")

    # 2. Feature importance (weight magnitudes)
    plt.subplot(2, 2, 2)

    # Get the mean of the variational distribution
    weights = vi.variational_dist.mu[:-1]  # Exclude bias
    weight_std = vi.variational_dist.sigma[:-1]

    # Sort weights by magnitude
    sorted_indices = jnp.argsort(jnp.abs(weights))
    top_n = 20  # Show top 20 features

    # Plot top features
    if len(weights) > top_n:
        indices = sorted_indices[-top_n:]
        # Sort by magnitude for better visualization
        indices = indices[jnp.argsort(jnp.abs(weights[indices]))]
        plt.bar(jnp.arange(top_n), jnp.abs(weights[indices]))
        plt.xticks(jnp.arange(top_n), indices, rotation=45)
    else:
        plt.bar(jnp.arange(len(weights)), jnp.abs(weights))

    plt.xlabel("Feature Index")
    plt.ylabel("|Weight|")
    plt.title("Top Feature Importance by Weight Magnitude")

    # 3. Weight posterior distributions for top 5 features
    plt.subplot(2, 2, 3)

    # Choose top 5 features by absolute weight
    if len(weights) > 5:
        top5_indices = sorted_indices[-5:]
        labels = [f"Feat {idx}" for idx in top5_indices]

        mean_vals = weights[top5_indices]
        std_vals = weight_std[top5_indices]

        # Sort by mean value for better visualization
        sort_idx = jnp.argsort(mean_vals)
        mean_vals = mean_vals[sort_idx]
        std_vals = std_vals[sort_idx]
        labels = [labels[i] for i in sort_idx]

        # Plot with error bars to show distribution
        plt.errorbar(
            jnp.arange(len(top5_indices)),
            mean_vals,
            yerr=2 * std_vals,
            fmt="o",
            capsize=5,
        )
        plt.xticks(jnp.arange(len(top5_indices)), labels, rotation=45)
    else:
        mean_vals = weights
        std_vals = weight_std
        plt.errorbar(
            jnp.arange(len(weights)),
            mean_vals,
            yerr=2 * std_vals,
            fmt="o",
            capsize=5,
        )

    plt.axhline(y=0, color="k", linestyle="-", alpha=0.3)
    plt.xlabel("Feature")
    plt.ylabel("Weight Value (Mean ± 2 Std)")
    plt.title("Top 5 Feature Weight Distributions")

    # 4. Uncertainty visualization for test predictions
    plt.subplot(2, 2, 4)

    # Get predictions and uncertainty for test points
    y_pred_mean, y_pred_std = vi.predict(x_test)

    # Create a 2D scatter plot of prediction vs uncertainty
    sc = plt.scatter(
        y_pred_mean,
        y_pred_std,
        c=y_test,
        cmap="coolwarm",
        alpha=0.7,
        edgecolors="k",
    )

    plt.axvline(x=0.5, color="black", linestyle="--")
    plt.colorbar(sc, label="True Class")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Prediction Uncertainty (std)")
    plt.title("Prediction Uncertainty vs Probability")

    plt.tight_layout()
    plt.savefig(
        os.path.join(plots_dir, f"blr_viz_{dataset_name}_{reduction_method}.png"),
    )
    plt.close()

    # Create a second figure for correlation matrix between top features
    if x_train.shape[1] > 2:
        plt.figure(figsize=(10, 8))

        # Get top features by weight magnitude
        top_n_corr = min(10, x_train.shape[1])
        top_indices = sorted_indices[-top_n_corr:]

        # Extract these features and compute correlation matrix
        top_features = x_train[:, top_indices]

        # Compute correlation matrix
        corr_matrix = np.corrcoef(top_features, rowvar=False)

        # Plot correlation matrix
        plt.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar(label="Correlation")
        plt.title(f"Correlation Matrix of Top {top_n_corr} Features")

        # Add feature indices as labels
        feature_labels = [f"F{idx}" for idx in top_indices]
        plt.xticks(range(len(feature_labels)), feature_labels, rotation=45)
        plt.yticks(range(len(feature_labels)), feature_labels)

        # Add correlation values as text
        for i in range(len(corr_matrix)):
            for j in range(len(corr_matrix)):
                plt.text(
                    j,
                    i,
                    f"{corr_matrix[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if abs(corr_matrix[i, j]) > 0.5 else "black",
                )

        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"blr_corr_{dataset_name}.png"))
        plt.close()


def run_blr_student_t_example(dataset, run_dir, config, log_file):
    """
    Run Bayesian Logistic Regression with Student's t approximation using
    natural gradient variational inference with enhanced posterior prediction analysis

    Args:
        dataset: Tuple of (x_train, y_train, x_test, y_test)
        run_dir: Directory to save results
        config: Configuration dictionary with hyperparameters
        log_file: Path to log file

    Returns:
        model: Trained BayesianLogisticRegression model
        vi: NaturalGradientVI instance
        elbo_values: ELBO values during training
        metrics: Dictionary with enhanced evaluation metrics including:
                - acc_mean: Posterior mean accuracy (MAP-like)
                - acc_sample_mean: Bayesian predictive accuracy 
                - acc_sample_std: Uncertainty in sample accuracy
                - predictive_entropy: Predictive uncertainty measure
                - calibration_gap: Difference between mean and sample accuracy
    """
    x_train, y_train, x_test, y_test = dataset
    plots_dir = os.path.join(run_dir, "plots")

    # Extract hyperparameters from config
    prior_a0 = config.get("prior_a0", 3.0)
    n_epochs = config.get("n_epochs", 500)
    batch_size = config.get("batch_size", 32)
    beta = config.get("beta", 0.01)
    reduction_method = config.get("reduction_method", "t-SNE")
    dataset_name = config.get("dataset_name", "unknown")

    # Log hyperparameters
    log_message(log_file, "Starting experiment with hyperparameters:")
    log_message(log_file, f"  prior_a0: {prior_a0}")
    log_message(log_file, f"  n_epochs: {n_epochs}")
    log_message(log_file, f"  batch_size: {batch_size}")
    log_message(log_file, f"  beta: {beta}")
    log_message(log_file, f"  reduction_method: {reduction_method}")
    log_message(log_file, f"  n_posterior_samples: {config.get('n_posterior_samples', 50)}")

    # Get dimensions
    n_features = x_train.shape[1]
    param_dim = n_features + 1  # weights + bias

    log_message(
        log_file,
        f"Dataset has {n_features} features, {x_train.shape[0]} training samples",
    )

    # Initialize model and variational distribution
    model = BayesianLogisticRegression(input_dim=n_features)
    var_dist = StudentTDistribution(dim=param_dim, prior_a0=prior_a0)

    # Initialize natural gradient VI
    vi = NaturalGradientVI(model, var_dist)

    # Start timing
    start_time = time.time()

    # Train model
    log_message(log_file, "Starting training...")
    elbo_values = vi.fit(
        (x_train, y_train),
        n_epochs=n_epochs,
        batch_size=batch_size,
        beta=beta,
        verbose=True,
    )

    # End timing
    training_time = time.time() - start_time
    log_message(log_file, f"Training completed in {training_time:.2f} seconds")

    # Enhanced evaluation with both Mean and Sample accuracy (addresses reviewer concerns)
    log_message(log_file, "Computing enhanced posterior predictions...")
    
    # 1. Posterior Mean Accuracy (MAP-like estimation)
    y_pred_mean, y_pred_std = vi.predict(x_test)
    y_pred_class_mean = (y_pred_mean > 0.5).astype(int)
    acc_mean = float(jnp.mean(y_pred_class_mean == y_test))
    
    # 2. Posterior Sample Accuracy (Bayesian predictive performance)
    n_posterior_samples = config.get("n_posterior_samples", 50)  # Enhanced from typical 10 samples
    key = jr.PRNGKey(42)  # Fixed seed for reproducibility
    
    acc_samples = []
    predictive_probs = []
    
    log_message(log_file, f"Generating {n_posterior_samples} posterior samples for robust evaluation...")
    
    for i in range(n_posterior_samples):
        key, subkey = jr.split(key)
        # Sample parameters from variational posterior
        z, _ = var_dist.sample_with_params(var_dist.mu, var_dist.sigma, var_dist.a, n_samples=1, key=subkey)
        z_vec = z[0] if z.ndim == 2 else z
        
        # Make predictions with sampled parameters
        probs = model.predict_proba(-z_vec, x_test)
        predictive_probs.append(probs)
        
        # Compute accuracy for this sample
        pred_class = (probs > 0.5).astype(int)
        acc = float(jnp.mean(pred_class == y_test))
        acc_samples.append(acc)
    
    # 3. Compute uncertainty metrics
    predictive_probs = jnp.stack(predictive_probs)  # (n_samples, n_test)
    
    # Predictive entropy (uncertainty measure)
    mean_probs = jnp.mean(predictive_probs, axis=0)
    predictive_entropy = -jnp.mean(
        mean_probs * jnp.log(mean_probs + 1e-8) + 
        (1 - mean_probs) * jnp.log(1 - mean_probs + 1e-8)
    )
    
    # Sample-based metrics
    acc_sample_mean = float(jnp.mean(jnp.array(acc_samples)))
    acc_sample_std = float(jnp.std(jnp.array(acc_samples)))
    acc_sample_sem = acc_sample_std / jnp.sqrt(n_posterior_samples)
    
    # Log enhanced results
    log_message(log_file, "=== ENHANCED POSTERIOR PREDICTION RESULTS ===")
    log_message(log_file, f"Acc_Mean (posterior mean): {acc_mean:.4f}")
    log_message(log_file, f"Acc_Sample (Bayesian): {acc_sample_mean:.4f} ± {acc_sample_std:.4f}")
    log_message(log_file, f"Acc_Sample SEM: {acc_sample_sem:.4f}")
    log_message(log_file, f"Predictive entropy: {predictive_entropy:.4f}")
    log_message(log_file, f"Calibration gap (Mean-Sample): {acc_mean - acc_sample_mean:.4f}")
    
    # Interpretation
    if abs(acc_mean - acc_sample_mean) < 0.02:
        log_message(log_file, "✓ Well-calibrated posterior (Mean ≈ Sample)")
    elif acc_mean > acc_sample_mean:
        log_message(log_file, "⚠ Posterior may be overconfident (Mean >> Sample)")
    else:
        log_message(log_file, "✓ Uncertainty averaging helps performance (Sample > Mean)")
    
    # Legacy compatibility
    accuracy = acc_mean  # For backward compatibility

    # Get final variational parameters
    var_params = var_dist.get_params()
    log_message(log_file, f"Final shape parameter a: {var_params['a']:.4f}")
    log_message(log_file, f"Final ELBO: {elbo_values[-1]:.4f}")

    # Save enhanced metrics (ensure all values are JSON-serializable)
    metrics = {
        # Enhanced posterior prediction metrics (addresses reviewer concerns)
        "acc_mean": float(acc_mean),
        "acc_sample_mean": float(acc_sample_mean),
        "acc_sample_std": float(acc_sample_std),
        "acc_sample_sem": float(acc_sample_sem),
        "predictive_entropy": float(predictive_entropy),
        "calibration_gap": float(acc_mean - acc_sample_mean),
        "n_posterior_samples": int(n_posterior_samples),
        
        # Legacy metrics
        "accuracy": float(accuracy),  # Same as acc_mean for backward compatibility
        
        # Training metrics
        "final_elbo": float(elbo_values[-1]),
        "shape_parameter": float(var_params["a"]),
        "training_time": float(training_time),
        
        # Dataset info
        "n_features": int(n_features),
        "n_train_samples": int(x_train.shape[0]),
        "n_test_samples": int(x_test.shape[0]),
    }

    # Save metrics to file
    metrics_path = os.path.join(run_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # Plot ELBO curve
    plt.figure(figsize=(10, 6))

    # Use actual epoch numbers based on ELBO collection points
    if len(elbo_values) == n_epochs:
        # ELBO was collected every epoch
        elbo_epochs = list(range(n_epochs))
    else:
        # ELBO was collected every 10 epochs (default behavior)
        elbo_epochs = list(range(0, n_epochs, 10))
        if (n_epochs - 1) % 10 != 0:  # Add final epoch if it's not already included
            elbo_epochs.append(n_epochs - 1)
    
    plt.plot(elbo_epochs, elbo_values)
    plt.xlabel("Epoch")
    plt.ylabel("ELBO")
    plt.title("ELBO during training")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(plots_dir, f"elbo_curve_{dataset_name}.png"))
    plt.close()

    # Plot data and decision boundary (for 2D data)
    if n_features == 2:
        plt.figure(figsize=(10, 8))

        # Create a mesh grid
        h = 0.05
        x_min, x_max = x_train[:, 0].min() - 1, x_train[:, 0].max() + 1
        y_min, y_max = x_train[:, 1].min() - 1, x_train[:, 1].max() + 1
        xx, yy = jnp.meshgrid(jnp.arange(x_min, x_max, h), jnp.arange(y_min, y_max, h))

        # Predict probabilities on the mesh grid
        grid = jnp.c_[xx.ravel(), yy.ravel()]
        Z_mean, Z_std = vi.predict(grid)
        Z_mean = Z_mean.reshape(xx.shape)

        # Plot the decision boundary
        plt.contourf(xx, yy, Z_mean, alpha=0.8, cmap=plt.cm.RdBu)

        # Plot the data points
        plt.scatter(
            x_train[:, 0],
            x_train[:, 1],
            c=y_train,
            edgecolors="k",
            cmap=plt.cm.RdBu,
        )
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        plt.title("Data and Decision Boundary")
        plt.colorbar(label="Probability")

        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"decision_boundary_{dataset_name}.png"))
        plt.close()
    else:
        # For high-dimensional data, create additional visualizations
        log_message(log_file, f"Generating visualizations with {reduction_method}...")
        visualize_high_dim_data(vi, dataset, dataset_name, reduction_method, plots_dir)

    return model, vi, elbo_values, metrics


def load_dataset(rng_key: jr.PRNGKey, dataset_name="synthetic"):
    """
    Load a dataset for Bayesian logistic regression

    Args:
        rng_key: JAX PRNG key for reproducibility. Note: For synthetic data,
                 we derive a NumPy seed from this for consistent splitting.
        dataset_name: Name of the dataset ('synthetic', 'breast_cancer', or 'sonar')

    Returns:
        Dataset tuple (x_train, y_train, x_test, y_test) as JAX arrays.
    """
    if dataset_name == "synthetic":
        n_samples = 200

        # Generate centers using JAX RNG
        rng_key, key1, key2 = jr.split(rng_key, 3)
        center1 = jr.normal(key1, (2,)) * 2
        center2 = jr.normal(key2, (2,)) * 2

        # Generate samples using JAX RNG
        rng_key, key1, key2 = jr.split(rng_key, 3)
        x1 = jr.normal(key1, (n_samples // 2, 2)) + center1
        x2 = jr.normal(key2, (n_samples // 2, 2)) + center2

        x = jnp.vstack([x1, x2])
        y = jnp.hstack([jnp.zeros(n_samples // 2), jnp.ones(n_samples // 2)])

        # --- Use NumPy for shuffling for consistency with baseline ---
        # Derive a seed integer from the JAX key for NumPy's RNG
        # WARNING: This is a simple way, might not be cryptographically secure
        # if that matters, but fine for reproducibility.
        seed_int = int(jr.randint(rng_key, (), 0, 2**31 - 1))  # Generate a seed integer
        np_rng = np.random.default_rng(seed_int)

        # Convert to NumPy for shuffling
        x_np = np.array(x)
        y_np = np.array(y)

        # Shuffle using NumPy RNG
        perm = np_rng.permutation(n_samples)
        x_np, y_np = x_np[perm], y_np[perm]

        # Standardize (using sklearn for simplicity here, or implement with JAX)
        # Need to import StandardScaler if not already done globally
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        x_np = scaler.fit_transform(x_np)

        # Split
        train_size = int(0.8 * n_samples)
        x_train_np, x_test_np = x_np[:train_size], x_np[train_size:]
        y_train_np, y_test_np = y_np[:train_size], y_np[train_size:]

        # Convert back to JAX arrays
        return (
            jnp.array(x_train_np),
            jnp.array(y_train_np),
            jnp.array(x_test_np),
            jnp.array(y_test_np),
        )

    elif dataset_name == "breast_cancer":
        # Load breast cancer dataset (requires scikit-learn)
        from sklearn.datasets import load_breast_cancer
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import RobustScaler, StandardScaler

        # Load data
        data = load_breast_cancer()
        x = data.data
        y = data.target

        # Apply more robust preprocessing for breast cancer dataset
        # 1. Use RobustScaler to handle outliers better
        scaler = RobustScaler()
        x = scaler.fit_transform(x)

        # 2. Clip values to prevent extreme values
        x = np.clip(x, -5, 5)

        # Split into train/test
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42,
        )

        return (
            jnp.array(x_train),
            jnp.array(y_train),
            jnp.array(x_test),
            jnp.array(y_test),
        )

    elif dataset_name == "sonar":
        # Load sonar dataset (requires scikit-learn)
        from sklearn.datasets import fetch_openml
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        # Load data
        data = fetch_openml(name="sonar", version=1, as_frame=True)
        x = data.data.values
        y = (data.target.values == "M").astype(int)  # Convert to binary

        # Standardize features
        scaler = StandardScaler()
        x = scaler.fit_transform(x)

        # Split into train/test
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42,
        )

        return (
            jnp.array(x_train),
            jnp.array(y_train),
            jnp.array(x_test),
            jnp.array(y_test),
        )

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Run Bayesian Logistic Regression experiment",
    )

    # Required arguments
    parser.add_argument(
        "--dataset",
        type=str,
        default="synthetic",
        choices=["synthetic", "breast_cancer", "sonar"],
        help="Dataset to use (default: synthetic)",
    )

    # Optional arguments
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file (default: None, use default config)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of epochs (overrides config)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size (overrides config)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Learning rate (overrides config)",
    )
    parser.add_argument(
        "--reduction",
        type=str,
        default=None,
        choices=["PCA", "t-SNE", "UMAP"],
        help="Dimensionality reduction method (overrides config)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--n_posterior_samples",
        type=int,
        default=50,
        help="Number of posterior samples for Bayesian prediction (default: 50)",
    )

    return parser.parse_args()


def main():
    """Main function to run the experiment"""
    # Parse arguments
    args = parse_args()

    # Set random seed for reproducibility
    key = jr.PRNGKey(args.seed)

    print("Running Bayesian Logistic Regression with Student's t approximation")
    print("Using natural gradient variational inference from Lin et al.")

    # Load dataset
    dataset_name = args.dataset
    print(f"Loading {dataset_name} dataset...")
    key, subkey = jr.split(key)
    dataset = load_dataset(subkey, dataset_name)

    # Set up the run
    if args.config:
        config_file = args.config
        config = load_config(config_file)
        dataset_config = config.get(dataset_name, DEFAULT_CONFIG[dataset_name])
    else:
        dataset_config = DEFAULT_CONFIG[dataset_name]

    # Override config with command line arguments if provided
    if args.epochs is not None:
        dataset_config["n_epochs"] = args.epochs
    if args.batch_size is not None:
        dataset_config["batch_size"] = args.batch_size
    if args.beta is not None:
        dataset_config["beta"] = args.beta
    if args.reduction is not None:
        dataset_config["reduction_method"] = args.reduction
    if args.n_posterior_samples is not None:
        dataset_config["n_posterior_samples"] = args.n_posterior_samples

    # Add dataset name to config
    dataset_config["dataset_name"] = dataset_name

    # Set up the run
    run_dir, updated_config, log_file = setup_run(dataset_name, dataset_config)

    try:
        # Run the experiment
        model, vi, elbo_values, metrics = run_blr_student_t_example(
            dataset,
            run_dir,
            updated_config,
            log_file,
        )

        # Also generate other visualizations if not the default
        if updated_config["reduction_method"] != "PCA":
            log_message(log_file, "Generating PCA visualization...")
            visualize_high_dim_data(
                vi,
                dataset,
                dataset_name,
                "PCA",
                os.path.join(run_dir, "plots"),
            )

        if updated_config["reduction_method"] != "t-SNE":
            log_message(log_file, "Generating t-SNE visualization...")
            visualize_high_dim_data(
                vi,
                dataset,
                dataset_name,
                "t-SNE",
                os.path.join(run_dir, "plots"),
            )

        if updated_config["reduction_method"] != "UMAP":
            try:
                log_message(log_file, "Generating UMAP visualization...")
                visualize_high_dim_data(
                    vi,
                    dataset,
                    dataset_name,
                    "UMAP",
                    os.path.join(run_dir, "plots"),
                )
            except ImportError:
                log_message(log_file, "UMAP not available, skipping UMAP visualization")

        # Print feature importance
        weights = jnp.abs(vi.variational_dist.mu[:-1])  # Exclude bias
        top_indices = jnp.argsort(weights)[-5:]  # Top 5 features
        log_message(log_file, "Top 5 most important features (by weight magnitude):")
        for i, idx in enumerate(top_indices[::-1]):
            log_message(log_file, f"  Feature {idx}: {weights[idx]:.4f}")

        log_message(log_file, "Experiment completed successfully!")
        log_message(log_file, f"Results saved to: {run_dir}")

    except Exception as e:
        log_message(log_file, f"Experiment failed: {e}")
        log_message(
            log_file,
            "Try adjusting hyperparameters (reduce beta or increase batch size)",
        )
        raise e


if __name__ == "__main__":
    main()
