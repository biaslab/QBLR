import os

# Set JAX to use float64 for better numerical stability
os.environ["JAX_ENABLE_X64"] = "1"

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
import pandas as pd
from gstmm.vi.models.logistic import BayesianLogisticRegression
from gstmm.vi.natgrad import NaturalGradientVI
from gstmm.vi.vi_distributions import NormalWishartDistribution


# Create necessary directories
def ensure_dir(directory):
    """Create directory if it doesn't exist"""
    Path(directory).mkdir(parents=True, exist_ok=True)


# Default configuration
DEFAULT_CONFIG = {
    "synthetic": {
        "n_epochs": 300,
        "batch_size": 50,  # Increased from 32 for better stability
        "beta": 0.001,  # Reduced from 0.01 for better stability
        "reduction_method": "PCA",
        "kappa0": 1.0,
        "nu0": None,  # Will be set to dim + 3
    },
    "breast_cancer": {
        "n_epochs": 300,
        "batch_size": 64,
        "beta": 0.00005,
        "reduction_method": "t-SNE",
        "kappa0": 1.0,
        "nu0": None,  # Will be set to dim + 3
    },
    "sonar": {
        "n_epochs": 500,
        "batch_size": 20,
        "beta": 0.001,  # Increased from 0.0005 as data is now normalized
        "reduction_method": "UMAP",
        "kappa0": 1.0,
        "nu0": None,  # Will be set to dim + 3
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

    # Set publication-quality plot parameters
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "figure.dpi": 300,
        }
    )

    # Create figure with subplots
    plt.figure(figsize=(16, 14), dpi=300)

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

    # Use a clearer color scheme
    colors = ["#1f77b4", "#ff7f0e"]  # Blue for class 0, orange for class 1

    # Plot training points
    for i, c in enumerate(jnp.unique(y_train)):
        mask = y_train == c
        plt.scatter(
            train_embedded[mask, 0],
            train_embedded[mask, 1],
            label=f"Train Class {c}",
            alpha=0.7,
            edgecolors="k",
            s=60,  # Larger points
            linewidth=0.7,
            color=colors[i] if i < len(colors) else None,
        )

    # Plot test points with different marker
    for i, c in enumerate(jnp.unique(y_test)):
        mask = y_test == c
        plt.scatter(
            test_embedded[mask, 0],
            test_embedded[mask, 1],
            label=f"Test Class {c}",
            marker="s",
            alpha=0.9,
            s=60,  # Larger points
            edgecolors="k",
            linewidth=0.7,
            color=colors[i] if i < len(colors) else None,
        )

    plt.legend(frameon=True, framealpha=0.9)
    plt.xlabel(f"{title_prefix} Component 1")
    plt.ylabel(f"{title_prefix} Component 2")
    plt.title(f"{title_prefix} Projection of Data {explained_var_txt}".strip())
    plt.grid(True, alpha=0.3, linestyle="--")

    # Add decision boundary if using PCA
    if reduction_method == "PCA" and embedded is not None:
        # Create a mesh grid in the embedded space
        h = 0.05  # Finer grid for smoother contours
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

    # Get the mean and std of the variational distribution
    weights, weight_std = vi.variational_dist.marginal_mean_std()
    weights = weights[:-1]  # Exclude bias
    weight_std = weight_std[:-1]  # Exclude bias

    # Sort weights by magnitude
    sorted_indices = jnp.argsort(jnp.abs(weights))
    top_n = 20  # Show top 20 features

    # Plot top features with better styling
    if len(weights) > top_n:
        indices = sorted_indices[-top_n:]
        # Sort by magnitude for better visualization
        indices = indices[jnp.argsort(jnp.abs(weights[indices]))]
        bars = plt.bar(jnp.arange(top_n), jnp.abs(weights[indices]), color="#1f77b4", alpha=0.8)
        plt.xticks(jnp.arange(top_n), indices, rotation=45)

        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                rotation=0,
                fontsize=9,
            )
    else:
        bars = plt.bar(jnp.arange(len(weights)), jnp.abs(weights), color="#1f77b4", alpha=0.8)

        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                rotation=0,
                fontsize=9,
            )

    plt.xlabel("Feature Index")
    plt.ylabel("|Weight|")
    plt.title("Top Feature Importance by Weight Magnitude")
    plt.grid(True, axis="y", alpha=0.3, linestyle="--")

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

        # Plot with error bars to show distribution - improved styling
        plt.errorbar(
            jnp.arange(len(top5_indices)),
            mean_vals,
            yerr=2 * std_vals,
            fmt="o",
            capsize=5,
            capthick=1.5,
            linewidth=2,
            color="#1f77b4",
            markersize=8,
            markeredgecolor="black",
            markeredgewidth=0.8,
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
            capthick=1.5,
            linewidth=2,
            color="#1f77b4",
            markersize=8,
            markeredgecolor="black",
            markeredgewidth=0.8,
        )

    plt.axhline(y=0, color="k", linestyle="-", alpha=0.3)
    plt.xlabel("Feature")
    plt.ylabel("Weight Value (Mean ± 2 Std)")
    plt.title("Top 5 Feature Weight Distributions")
    plt.grid(True, alpha=0.3, linestyle="--")

    # 4. Uncertainty visualization for test predictions
    plt.subplot(2, 2, 4)

    # Get predictions and uncertainty for test points
    y_pred_mean, y_pred_std = vi.predict(x_test)

    # Create a 2D scatter plot of prediction vs uncertainty with improved styling
    cmap = plt.cm.coolwarm
    sc = plt.scatter(
        y_pred_mean,
        y_pred_std,
        c=y_test,
        cmap=cmap,
        alpha=0.8,
        s=70,  # Larger points
        edgecolors="k",
        linewidths=0.7,
    )

    plt.axvline(x=0.5, color="black", linestyle="--", label="Decision boundary")
    cbar = plt.colorbar(sc, label="True Class")
    cbar.ax.tick_params(labelsize=10)

    plt.xlabel("Predicted Probability")
    plt.ylabel("Prediction Uncertainty (std)")
    plt.title("Prediction Uncertainty vs Probability")
    plt.grid(True, alpha=0.3, linestyle="--")
    plt.legend()

    plt.tight_layout()
    plt.savefig(
        os.path.join(plots_dir, f"blr_viz_{dataset_name}_{reduction_method}.png"),
        dpi=300,
        bbox_inches="tight",
    )
    # Also save in vector format for publication
    plt.savefig(
        os.path.join(plots_dir, f"blr_viz_{dataset_name}_{reduction_method}.pdf"),
        format="pdf",
        bbox_inches="tight",
    )
    plt.close()

    # Create a second figure for correlation matrix between top features
    if x_train.shape[1] > 2:
        plt.figure(figsize=(10, 8), dpi=300)

        # Get top features by weight magnitude
        top_n_corr = min(10, x_train.shape[1])
        top_indices = sorted_indices[-top_n_corr:]

        # Extract these features and compute correlation matrix
        top_features = x_train[:, top_indices]

        # Compute correlation matrix
        corr_matrix = np.corrcoef(top_features, rowvar=False)

        # Plot correlation matrix with improved styling
        plt.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
        cbar = plt.colorbar(label="Correlation")
        cbar.ax.tick_params(labelsize=10)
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
                    fontsize=9,
                )

        plt.tight_layout()
        plt.savefig(
            os.path.join(plots_dir, f"blr_corr_{dataset_name}.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.savefig(
            os.path.join(plots_dir, f"blr_corr_{dataset_name}.pdf"),
            format="pdf",
            bbox_inches="tight",
        )
        plt.close()

    # Save dimensionality reduction data for custom plotting
    if embedded is not None:
        np.save(os.path.join(plots_dir, f"{reduction_method}_embedded_data.npy"), embedded)
        np.save(os.path.join(plots_dir, f"{reduction_method}_labels.npy"), all_labels)

        # Save train/test split indices
        train_indices = np.arange(len(x_train))
        test_indices = np.arange(len(x_test)) + len(x_train)
        np.save(os.path.join(plots_dir, "train_indices.npy"), train_indices)
        np.save(os.path.join(plots_dir, "test_indices.npy"), test_indices)


def run_blr_normal_wishart_example(
    dataset, run_dir, config, log_file, skip_horizontal_space_projection=False
):
    """
    Run Bayesian Logistic Regression with Normal-Wishart approximation using
    natural gradient variational inference

    Args:
        dataset: Tuple of (x_train, y_train, x_test, y_test)
        run_dir: Directory to save results
        config: Configuration dictionary with hyperparameters
        log_file: Path to log file

    Returns:
        model: Trained BayesianLogisticRegression model
        vi: NaturalGradientVI instance
        elbo_values: ELBO values during training
        metrics: Dictionary of evaluation metrics
    """
    x_train, y_train, x_test, y_test = dataset
    plots_dir = os.path.join(run_dir, "plots")

    # Extract hyperparameters from config
    n_epochs = config.get("n_epochs", 500)
    batch_size = config.get("batch_size", 32)
    beta = config.get("beta", 0.01)
    reduction_method = config.get("reduction_method", "t-SNE")
    dataset_name = config.get("dataset_name", "unknown")
    kappa0 = config.get("kappa0", 0.01)

    # Get dimensions
    n_features = x_train.shape[1]
    param_dim = n_features + 1  # weights + bias

    # Set nu0 based on dimension if not provided
    nu0 = config.get("nu0", param_dim + 3)

    # Log hyperparameters
    log_message(log_file, "Starting experiment with hyperparameters:")
    log_message(log_file, f"  n_epochs: {n_epochs}")
    log_message(log_file, f"  batch_size: {batch_size}")
    log_message(log_file, f"  beta: {beta}")
    log_message(log_file, f"  reduction_method: {reduction_method}")
    log_message(log_file, f"  kappa0: {kappa0}")
    log_message(log_file, f"  nu0: {nu0}")

    log_message(
        log_file,
        f"Dataset has {n_features} features, {x_train.shape[0]} training samples",
    )

    # Initialize model and variational distribution
    model = BayesianLogisticRegression(input_dim=n_features)
    var_dist = NormalWishartDistribution(
        dim=param_dim,
        kappa0=kappa0,
        nu0=nu0,
        skip_horizontal_space_projection=skip_horizontal_space_projection,
    )

    # Initialize natural gradient VI with full Hessian (required for Normal-Wishart)
    vi = NaturalGradientVI(model, var_dist, hessian_diag=False)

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
        test_data=(x_test, y_test),  # Pass test data for accuracy reporting
    )

    # If we received both ELBO and test accuracies, unpack them
    if isinstance(elbo_values, tuple) and len(elbo_values) == 2:
        elbo_values, test_accuracies = elbo_values
    else:
        test_accuracies = None

    # End timing
    training_time = time.time() - start_time
    log_message(log_file, f"Training completed in {training_time:.2f} seconds")

    # Evaluate on test set
    y_pred_mean, y_pred_std = vi.predict(x_test)

    # Compute accuracy
    y_pred_class = (y_pred_mean > 0.5).astype(int)
    accuracy = float(jnp.mean(y_pred_class == y_test))

    log_message(log_file, f"Test accuracy: {accuracy:.4f}")

    # Get final variational parameters
    var_params = var_dist.get_var_params()
    format_var_params = [f"{key}: {value:.3g}" for key, value in var_params.items()]
    log_message(
        log_file,
        f"Final params: {', '.join(format_var_params)}",
    )
    log_message(log_file, f"Final ELBO: {elbo_values[-1]:.4f}")

    # Save metrics
    metrics = {
        "accuracy": accuracy,
        "final_elbo": float(elbo_values[-1]),
        "final_kappa": float(var_params["kappa"]),
        "final_nu": float(var_params["nu"]),
        "training_time": training_time,
        "n_features": n_features,
        "n_train_samples": x_train.shape[0],
        "n_test_samples": x_test.shape[0],
    }

    # Add test accuracies at reporting intervals if available
    if test_accuracies is not None:
        # Create a dictionary mapping epoch numbers to test accuracies
        # Create x values that match the ELBO collection points FIRST
        elbo_epochs = list(range(0, n_epochs, 10))
        if (n_epochs - 1) % 10 != 0:  # Add final epoch if it's not already included
            elbo_epochs.append(n_epochs - 1)

        test_acc_dict = {
            f"test_acc_epoch_{epoch}": float(acc)
            for epoch, acc in zip(elbo_epochs, test_accuracies)
        }
        metrics.update(test_acc_dict)

    # Save metrics to file
    metrics_path = os.path.join(run_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # Create x values that match the ELBO collection points if not already created
    if "elbo_epochs" not in locals():
        elbo_epochs = list(range(0, n_epochs, 10))
        if (n_epochs - 1) % 10 != 0:  # Add final epoch if it's not already included
            elbo_epochs.append(n_epochs - 1)

    # Save ELBO values and epochs to CSV for easy plotting
    elbo_data_path = os.path.join(run_dir, "elbo_data.csv")
    elbo_df = pd.DataFrame(
        {
            "epoch": elbo_epochs,
            "elbo": elbo_values,
        }
    )

    # Add test accuracies if available
    if test_accuracies is not None:
        elbo_df["test_accuracy"] = test_accuracies

    # Save to CSV
    elbo_df.to_csv(elbo_data_path, index=False)
    log_message(log_file, f"ELBO data saved to {elbo_data_path} for custom plotting")

    # Save raw numpy arrays for even more flexibility
    np.save(os.path.join(run_dir, "elbo_epochs.npy"), np.array(elbo_epochs))
    np.save(os.path.join(run_dir, "elbo_values.npy"), np.array(elbo_values))
    if test_accuracies is not None:
        np.save(os.path.join(run_dir, "test_accuracies.npy"), np.array(test_accuracies))

    # Plot ELBO curve
    plt.figure(figsize=(10, 6), dpi=300)  # Increase DPI to 300 for high resolution

    # Set font sizes for publication quality
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
        }
    )

    # Plot with higher quality styling
    plt.plot(
        elbo_epochs,
        elbo_values,
        linewidth=2,
        color="#1f77b4",
        marker="o",
        markersize=4,
        markeredgecolor="black",
        markeredgewidth=0.5,
    )
    plt.xlabel("Epoch")
    plt.ylabel("ELBO")
    plt.title("ELBO during training")
    plt.grid(True, alpha=0.3, linestyle="--")

    # Add tight layout for better spacing
    plt.tight_layout()

    # Save with high resolution
    plt.savefig(
        os.path.join(plots_dir, f"elbo_curve_{dataset_name}.png"), dpi=300, bbox_inches="tight"
    )
    # Also save in vector format for publication
    plt.savefig(
        os.path.join(plots_dir, f"elbo_curve_{dataset_name}.pdf"), format="pdf", bbox_inches="tight"
    )
    plt.close()

    # Plot test accuracy curve if available
    if test_accuracies is not None:
        plt.figure(figsize=(10, 6), dpi=300)  # Increase DPI for high resolution

        # Set font sizes for publication quality (same as above)
        plt.rcParams.update(
            {
                "font.size": 12,
                "axes.titlesize": 14,
                "axes.labelsize": 13,
                "xtick.labelsize": 11,
                "ytick.labelsize": 11,
                "legend.fontsize": 11,
            }
        )

        plt.plot(
            elbo_epochs,
            test_accuracies,
            linewidth=2,
            color="#1f77b4",
            marker="o",
            markersize=4,
            markeredgecolor="black",
            markeredgewidth=0.5,
        )
        plt.xlabel("Epoch")
        plt.ylabel("Test Accuracy")
        plt.title("Test Accuracy during training")
        plt.grid(True, alpha=0.3, linestyle="--")
        # Add a horizontal line at 0.5 for reference (random guessing)
        plt.axhline(y=0.5, color="r", linestyle="--", alpha=0.5, label="Random")
        plt.legend()

        # Save with high resolution
        plt.savefig(
            os.path.join(plots_dir, f"test_accuracy_{dataset_name}.png"),
            dpi=300,
            bbox_inches="tight",
        )
        # Also save in vector format for publication
        plt.savefig(
            os.path.join(plots_dir, f"test_accuracy_{dataset_name}.pdf"),
            format="pdf",
            bbox_inches="tight",
        )
        plt.close()

    # Plot data and decision boundary (for 2D data)
    if n_features == 2:
        plt.figure(figsize=(10, 8), dpi=300)  # Higher DPI for better resolution

        # Use the same publication-quality settings
        plt.rcParams.update(
            {
                "font.size": 12,
                "axes.titlesize": 14,
                "axes.labelsize": 13,
                "xtick.labelsize": 11,
                "ytick.labelsize": 11,
                "legend.fontsize": 11,
            }
        )

        # Create a mesh grid
        h = 0.05  # Finer grid for smoother plotting
        x_min, x_max = x_train[:, 0].min() - 1, x_train[:, 0].max() + 1
        y_min, y_max = x_train[:, 1].min() - 1, x_train[:, 1].max() + 1
        xx, yy = jnp.meshgrid(jnp.arange(x_min, x_max, h), jnp.arange(y_min, y_max, h))

        # Predict probabilities on the mesh grid
        grid = jnp.c_[xx.ravel(), yy.ravel()]
        Z_mean, Z_std = vi.predict(grid)
        Z_mean = Z_mean.reshape(xx.shape)

        # Plot the decision boundary with better color map
        contour = plt.contourf(xx, yy, Z_mean, alpha=0.8, cmap=plt.cm.RdBu_r, levels=12)

        # Plot the data points with better styling
        scatter = plt.scatter(
            x_train[:, 0],
            x_train[:, 1],
            c=y_train,
            edgecolors="k",
            cmap=plt.cm.RdBu_r,
            s=60,  # Larger point size
            alpha=0.8,
            linewidth=0.8,
        )
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        plt.title("Data and Decision Boundary")
        cbar = plt.colorbar(contour, label="Probability")
        cbar.ax.tick_params(labelsize=10)  # Adjust colorbar label size

        # Add contour lines for the decision boundary at p=0.5
        plt.contour(
            xx,
            yy,
            Z_mean,
            levels=[0.5],
            colors="k",
            linestyles="-",
            linewidths=2,
        )

        plt.tight_layout()
        plt.savefig(
            os.path.join(plots_dir, f"decision_boundary_{dataset_name}.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.savefig(
            os.path.join(plots_dir, f"decision_boundary_{dataset_name}.pdf"),
            format="pdf",
            bbox_inches="tight",
        )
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

        # Standardize the full dataset before splitting
        x_mean = x.mean(0, keepdims=True)
        x_std = x.std(0, keepdims=True) + 1e-6
        x = (x - x_mean) / x_std

        # --- Use NumPy for shuffling for consistency with baseline ---
        # Derive a seed integer from the JAX key for NumPy's RNG
        seed_int = int(jr.randint(rng_key, (), 0, 2**31 - 1))
        np_rng = np.random.default_rng(seed_int)

        # Convert to NumPy for shuffling
        x_np = np.array(x)
        y_np = np.array(y)

        # Shuffle using NumPy RNG
        perm = np_rng.permutation(n_samples)
        x_np, y_np = x_np[perm], y_np[perm]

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
        # Load breast cancer dataset
        from sklearn.datasets import load_breast_cancer
        from sklearn.model_selection import train_test_split

        # Load data
        data = load_breast_cancer()
        x = data.data
        y = data.target

        # Split into train/test first (to avoid data leakage)
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42,
        )

        # Standardize features (z-score normalization)
        x_mean = np.mean(x_train, axis=0, keepdims=True)
        x_std = np.std(x_train, axis=0, keepdims=True) + 1e-6

        x_train = (x_train - x_mean) / x_std
        x_test = (x_test - x_mean) / x_std  # Use training set stats

        return (
            jnp.array(x_train),
            jnp.array(y_train),
            jnp.array(x_test),
            jnp.array(y_test),
        )

    elif dataset_name == "sonar":
        # Load sonar dataset
        from sklearn.datasets import fetch_openml
        from sklearn.model_selection import train_test_split

        # Load data
        data = fetch_openml(name="sonar", version=1, as_frame=True)
        x = data.data.values
        y = (data.target.values == "M").astype(int)  # Convert to binary

        # Split into train/test first (to avoid data leakage)
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42,
        )

        # Standardize features (z-score normalization)
        x_mean = np.mean(x_train, axis=0, keepdims=True)
        x_std = np.std(x_train, axis=0, keepdims=True) + 1e-6

        x_train = (x_train - x_mean) / x_std
        x_test = (x_test - x_mean) / x_std  # Use training set stats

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
        description="Run Bayesian Logistic Regression experiment with Normal-Wishart",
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
        "--kappa0",
        type=float,
        default=None,
        help="Initial kappa value (overrides config)",
    )
    parser.add_argument(
        "--nu0",
        type=float,
        default=None,
        help="Initial nu value (overrides config)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--skip_horizontal_space_projection",
        action="store_true",
        help="Skip horizontal space projection (horizontal space projection is used by default)",
    )

    return parser.parse_args()


def main():
    """Main function to run the experiment"""
    # Parse arguments
    args = parse_args()

    # Set random seed for reproducibility
    key = jr.PRNGKey(args.seed)

    print("Running Bayesian Logistic Regression with Normal-Wishart approximation")
    print("Using natural gradient variational inference")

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
    if args.kappa0 is not None:
        dataset_config["kappa0"] = args.kappa0
    if args.nu0 is not None:
        dataset_config["nu0"] = args.nu0

    # Add dataset name to config
    dataset_config["dataset_name"] = dataset_name

    # Set up the run
    run_dir, updated_config, log_file = setup_run(dataset_name, dataset_config)

    # Determine whether to skip horizontal space projection (default is to use it)
    skip_projection = args.skip_horizontal_space_projection

    try:
        print(f"Running with skip_horizontal_space_projection: {skip_projection}")
        # Run the experiment
        model, vi, elbo_values, metrics = run_blr_normal_wishart_example(
            dataset,
            run_dir,
            updated_config,
            log_file,
            skip_projection,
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
        weights, _ = vi.variational_dist.marginal_mean_std()
        weights = jnp.abs(weights[:-1])  # Exclude bias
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
