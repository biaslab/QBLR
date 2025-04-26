import jax.numpy as jnp
import matplotlib.pyplot as plt
import jax.random as jr

from gstmm.vi.models.logistic import BayesianLogisticRegression
from gstmm.vi.vi_distributions import StudentTDistribution
from gstmm.vi.natgrad import NaturalGradientVI



def visualize_high_dim_data(vi, dataset, dataset_name, reduction_method="t-SNE"):
    """
    Create visualizations for high-dimensional datasets
    
    Args:
        vi: Trained NaturalGradientVI instance
        dataset: Dataset tuple (x_train, y_train, x_test, y_test)
        dataset_name: Name of the dataset
        reduction_method: Dimensionality reduction method ('PCA', 't-SNE', or 'UMAP')
    """
    x_train, y_train, x_test, y_test = dataset
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    
    # Create figure with subplots
    plt.figure(figsize=(16, 14))
    
    # Combine train and test for dimensionality reduction
    all_data = jnp.vstack([x_train, x_test])
    all_labels = jnp.concatenate([y_train, y_test])
    
    # 1. Dimensionality reduction projection
    plt.subplot(2, 2, 1)
    
    # Check if reduction_method is valid
    valid_methods = ['PCA', 't-SNE', 'UMAP']
    if reduction_method not in valid_methods:
        print(f"Warning: Unknown reduction method '{reduction_method}'. Using t-SNE instead.")
        reduction_method = 't-SNE'
    
    # Apply selected dimensionality reduction
    embedded = None
    title_prefix = ""
    
    if reduction_method == 'PCA':
        # Apply PCA (fast and deterministic)
        reducer = PCA(n_components=2)
        embedded = reducer.fit_transform(all_data)
        title_prefix = "PCA"
        print("Computing PCA projection...")
        
        # Also compute explained variance for title
        explained_var = reducer.explained_variance_ratio_
        explained_var_txt = f"(explained var: {explained_var[0]:.2f}, {explained_var[1]:.2f})"
        
    elif reduction_method == 't-SNE':
        # Apply t-SNE (good for visualization, but stochastic)
        reducer = TSNE(n_components=2, random_state=42, 
                      perplexity=min(30, len(x_train)//5))
        print("Computing t-SNE embedding...")
        embedded = reducer.fit_transform(all_data)
        title_prefix = "t-SNE"
        explained_var_txt = ""
        
    elif reduction_method == 'UMAP':
        # Try to use UMAP if available
        # Correct UMAP import
        import umap
        reducer = umap.UMAP(n_neighbors=min(15, len(x_train)//5), 
                                  min_dist=0.1, random_state=42)
        print("Computing UMAP embedding...")
        embedded = reducer.fit_transform(all_data)
        title_prefix = "UMAP"
        explained_var_txt = ""
    
    # Separate train and test points
    train_embedded = embedded[:len(x_train)]
    test_embedded = embedded[len(x_train):]
    
    # Plot training points
    for c in jnp.unique(y_train):
        mask = (y_train == c)
        plt.scatter(train_embedded[mask, 0], train_embedded[mask, 1], 
                   label=f'Train Class {c}', alpha=0.7, edgecolors='k')
    
    # Plot test points with different marker
    for c in jnp.unique(y_test):
        mask = (y_test == c)
        plt.scatter(test_embedded[mask, 0], test_embedded[mask, 1], 
                   label=f'Test Class {c}', marker='s', alpha=0.9)
    
    plt.legend()
    plt.xlabel(f'{title_prefix} Component 1')
    plt.ylabel(f'{title_prefix} Component 2')
    plt.title(f'{title_prefix} Projection of Data {explained_var_txt}'.strip())
    
    # Add decision boundary if using PCA
    if reduction_method == 'PCA' and embedded is not None:
        # Create a mesh grid in the embedded space
        h = 0.1
        margin = 0.5
        x_min, x_max = train_embedded[:, 0].min() - margin, train_embedded[:, 0].max() + margin
        y_min, y_max = train_embedded[:, 1].min() - margin, train_embedded[:, 1].max() + margin
        xx, yy = jnp.meshgrid(jnp.arange(x_min, x_max, h),
                            jnp.arange(y_min, y_max, h))
        
        # Map back to original space (only possible with PCA)
        mesh_pca = jnp.c_[xx.ravel(), yy.ravel()]
        mesh_original = reducer.inverse_transform(mesh_pca)
        
        # Get predictions
        try:
            Z_mean, Z_std = vi.predict(mesh_original)
            Z_mean = Z_mean.reshape(xx.shape)
            
            # Plot the decision boundary as contour
            plt.contour(xx, yy, Z_mean, levels=[0.5], colors='k', linewidths=2)
            
            # Optionally: Add contours for probability
            plt.contourf(xx, yy, Z_mean, alpha=0.2, cmap=plt.cm.coolwarm, levels=jnp.linspace(0, 1, 11))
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
        
    plt.xlabel('Feature Index')
    plt.ylabel('|Weight|')
    plt.title('Top Feature Importance by Weight Magnitude')
    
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
        plt.errorbar(jnp.arange(len(top5_indices)), 
                     mean_vals, yerr=2*std_vals, fmt='o', capsize=5)
        plt.xticks(jnp.arange(len(top5_indices)), labels, rotation=45)
    else:
        mean_vals = weights
        std_vals = weight_std
        plt.errorbar(jnp.arange(len(weights)), mean_vals, yerr=2*std_vals, fmt='o', capsize=5)
    
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.xlabel('Feature')
    plt.ylabel('Weight Value (Mean ± 2 Std)')
    plt.title('Top 5 Feature Weight Distributions')
    
    # 4. Uncertainty visualization for test predictions
    plt.subplot(2, 2, 4)
    
    # Get predictions and uncertainty for test points
    y_pred_mean, y_pred_std = vi.predict(x_test)
    
    # Create a 2D scatter plot of prediction vs uncertainty
    sc = plt.scatter(y_pred_mean, y_pred_std, c=y_test, cmap='coolwarm', 
                   alpha=0.7, edgecolors='k')
    
    plt.axvline(x=0.5, color='black', linestyle='--')
    plt.colorbar(sc, label='True Class')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Prediction Uncertainty (std)')
    plt.title('Prediction Uncertainty vs Probability')
    
    plt.tight_layout()
    plt.savefig(f"blr_viz_{dataset_name}_{reduction_method}.png")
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
        import numpy as np
        corr_matrix = np.corrcoef(top_features, rowvar=False)
        
        # Plot correlation matrix
        plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        plt.colorbar(label='Correlation')
        plt.title(f'Correlation Matrix of Top {top_n_corr} Features')
        
        # Add feature indices as labels
        feature_labels = [f"F{idx}" for idx in top_indices]
        plt.xticks(range(len(feature_labels)), feature_labels, rotation=45)
        plt.yticks(range(len(feature_labels)), feature_labels)
        
        # Add correlation values as text
        for i in range(len(corr_matrix)):
            for j in range(len(corr_matrix)):
                plt.text(j, i, f"{corr_matrix[i, j]:.2f}", 
                        ha="center", va="center", 
                        color="white" if abs(corr_matrix[i, j]) > 0.5 else "black")
        
        plt.tight_layout()
        plt.savefig(f"blr_corr_{dataset_name}.png")
        plt.close()


def run_blr_student_t_example(dataset, prior_a0=3.0, n_epochs=500, batch_size=32, beta=0.01, dataset_name="synthetic", reduction_method="t-SNE"):
    """
    Run Bayesian Logistic Regression with Student's t approximation using 
    natural gradient variational inference
    
    Args:
        dataset: Tuple of (x_train, y_train, x_test, y_test)
        prior_a0: Shape parameter for Student's t prior
        n_epochs: Number of training epochs
        batch_size: Mini-batch size
        beta: Step size for natural gradient updates
        dataset_name: Name of the dataset
        reduction_method: Method for dimensionality reduction ('PCA', 't-SNE', 'UMAP')
        
    Returns:
        model: Trained BayesianLogisticRegression model
        vi: NaturalGradientVI instance
        elbo_values: ELBO values during training
    """
    x_train, y_train, x_test, y_test = dataset
    
    # Get dimensions
    n_features = x_train.shape[1]
    param_dim = n_features + 1  # weights + bias
    
    # Initialize model and variational distribution
    model = BayesianLogisticRegression(input_dim=n_features, prior_a0=prior_a0)
    var_dist = StudentTDistribution(dim=param_dim, prior_a0=prior_a0)
    
    # Initialize natural gradient VI
    vi = NaturalGradientVI(model, var_dist)
    
    # Train model
    elbo_values = vi.fit(
        (x_train, y_train),
        n_epochs=n_epochs,
        batch_size=batch_size,
        beta=beta,
        verbose=True
    )
    
    # Evaluate on test set
    y_pred_mean, y_pred_std = vi.predict(x_test)
    
    # Compute accuracy
    y_pred_class = (y_pred_mean > 0.5).astype(int)
    accuracy = jnp.mean(y_pred_class == y_test)
    
    print(f"Test accuracy: {accuracy:.4f}")
    
    # Get final variational parameters
    var_params = var_dist.get_params()
    print(f"Final shape parameter a: {var_params['a']:.4f}")
    
    # Plot ELBO curve
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    # Create x values that match the ELBO collection points
    elbo_epochs = list(range(0, n_epochs, 10))
    if (n_epochs - 1) % 10 != 0:  # Add final epoch if it's not already included
        elbo_epochs.append(n_epochs - 1)
    plt.plot(elbo_epochs, elbo_values)
    plt.xlabel('Epoch')
    plt.ylabel('ELBO')
    plt.title('ELBO during training')
    
    # Plot data and decision boundary (for 2D data)
    if n_features == 2:
        plt.subplot(1, 2, 2)
        
        # Create a mesh grid
        h = 0.05
        x_min, x_max = x_train[:, 0].min() - 1, x_train[:, 0].max() + 1
        y_min, y_max = x_train[:, 1].min() - 1, x_train[:, 1].max() + 1
        xx, yy = jnp.meshgrid(jnp.arange(x_min, x_max, h),
                             jnp.arange(y_min, y_max, h))
        
        # Predict probabilities on the mesh grid
        grid = jnp.c_[xx.ravel(), yy.ravel()]
        Z_mean, Z_std = vi.predict(grid)
        Z_mean = Z_mean.reshape(xx.shape)
        
        # Plot the decision boundary
        plt.contourf(xx, yy, Z_mean, alpha=0.8, cmap=plt.cm.RdBu)
        
        # Plot the data points
        plt.scatter(x_train[:, 0], x_train[:, 1], c=y_train, 
                   edgecolors='k', cmap=plt.cm.RdBu)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.title('Data and Decision Boundary')
    else:
        # For high-dimensional data, create additional visualizations
        visualize_high_dim_data(vi, dataset, dataset_name, reduction_method)
        
    plt.tight_layout()
    plt.savefig(f"blr_student_t_{dataset_name}.png")
    plt.close()
    
    return model, vi, elbo_values

def load_dataset(rng: jr.PRNGKey, dataset_name="synthetic"):
    """
    Load a dataset for Bayesian logistic regression
    
    Args:
        rng: JAX PRNG key for reproducibility
        dataset_name: Name of the dataset ('synthetic', 'breast_cancer', or 'sonar')
        
    Returns:
        Dataset tuple (x_train, y_train, x_test, y_test)
    """
    if dataset_name == "synthetic":
        # Generate synthetic 2D dataset for visualization
        n_samples = 200
        # rng = jr.PRNGKey(42) # Removed: Use passed key
        
        # Generate class centers
        rng, key1, key2 = jr.split(rng, 3)
        center1 = jr.normal(key1, (2,)) * 2
        center2 = jr.normal(key2, (2,)) * 2
        
        # Generate samples from each class
        rng, key1, key2 = jr.split(rng, 3)
        x1 = jr.normal(key1, (n_samples // 2, 2)) + center1
        x2 = jr.normal(key2, (n_samples // 2, 2)) + center2
        
        # Combine samples and create labels
        x = jnp.vstack([x1, x2])
        y = jnp.hstack([jnp.zeros(n_samples // 2), jnp.ones(n_samples // 2)])
        
        # Shuffle the data
        rng, key = jr.split(rng)
        perm = jr.permutation(key, n_samples)
        x, y = x[perm], y[perm]
        
        # Split into train/test
        train_size = int(0.8 * n_samples)
        x_train, x_test = x[:train_size], x[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        return x_train, y_train, x_test, y_test
        
    elif dataset_name == "breast_cancer":
        # Load breast cancer dataset (requires scikit-learn)
        from sklearn.datasets import load_breast_cancer
        from sklearn.preprocessing import StandardScaler, RobustScaler
        from sklearn.model_selection import train_test_split
        
        # Load data
        data = load_breast_cancer()
        x = data.data
        y = data.target
        
        # Apply more robust preprocessing for breast cancer dataset
        # 1. Use RobustScaler to handle outliers better
        scaler = RobustScaler()
        x = scaler.fit_transform(x)
        
        # 2. Clip values to prevent extreme values
        import numpy as np
        x = np.clip(x, -5, 5)
        
        # Split into train/test
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42
        )
        
        return jnp.array(x_train), jnp.array(y_train), jnp.array(x_test), jnp.array(y_test)
            
    elif dataset_name == "sonar":
        # Load sonar dataset (requires scikit-learn)
        from sklearn.datasets import fetch_openml
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        
        # Load data
        data = fetch_openml(name='sonar', version=1, as_frame=True)
        x = data.data.values
        y = (data.target.values == 'M').astype(int)  # Convert to binary
        
        # Standardize features
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        
        # Split into train/test
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42
        )
        
        return jnp.array(x_train), jnp.array(y_train), jnp.array(x_test), jnp.array(y_test)
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def main():
    """Main function to run the experiment"""
    # Set random seed for reproducibility
    # jr.seed(42) # Removed: Use PRNGKey instead
    key = jr.PRNGKey(42)
    
    print("Running Bayesian Logistic Regression with Student's t approximation")
    print("Using natural gradient variational inference from Lin et al.")
    
    # Load dataset
    dataset_name = "breast_cancer"  # Change to "breast_cancer" or "sonar" if desired
    print(f"Loading {dataset_name} dataset...")
    key, subkey = jr.split(key)
    dataset = load_dataset(subkey, dataset_name)
    
    # Set hyperparameters based on dataset
    if dataset_name == "synthetic":
        prior_a0 = 3.0
        n_epochs = 300
        batch_size = 32
        beta = 0.01  # Learning rate
    elif dataset_name == "breast_cancer":
        prior_a0 = 3.0
        n_epochs = 300  # Reduce epochs to avoid overfitting
        batch_size = 64  # Larger batch size for more stable gradients
        beta = 0.00005  # Much smaller learning rate for stability (10x smaller)
    elif dataset_name == "sonar":
        prior_a0 = 3.0
        n_epochs = 500
        batch_size = 20  # Larger batch size for stability
        beta = 0.0005   # Much smaller learning rate for stability
    else:
        # Default values
        prior_a0 = 3.0
        n_epochs = 300
        batch_size = 32
        beta = 0.01
    
    # Run experiment
    print("Running experiment...")
    print(f"Using hyperparameters: prior_a0={prior_a0}, n_epochs={n_epochs}, batch_size={batch_size}, beta={beta}")
    
    try:
        # First run with t-SNE visualization (default)
        print("\n=== Running with t-SNE visualization ===")
        model, vi, elbo_values = run_blr_student_t_example(
            dataset,
            prior_a0=prior_a0,
            n_epochs=n_epochs,
            batch_size=batch_size,
            beta=beta,
            dataset_name=dataset_name,
            reduction_method="t-SNE"
        )
        
        # Also generate PCA visualization
        print("\n=== Generating PCA visualization ===")
        visualize_high_dim_data(vi, dataset, dataset_name, reduction_method="PCA")
        
        # Generate UMAP visualization
        print("\n=== Generating UMAP visualization ===")
        visualize_high_dim_data(vi, dataset, dataset_name, reduction_method="UMAP")
        
        # Print final ELBO
        print(f"Final ELBO: {elbo_values[-1]:.4f}")
        
        # Print shape parameter
        a = vi.variational_dist.a
        print(f"Final shape parameter a: {a:.4f}")
        
        # Print feature importance
        weights = jnp.abs(vi.variational_dist.mu[:-1])  # Exclude bias
        top_indices = jnp.argsort(weights)[-5:]  # Top 5 features
        print("\nTop 5 most important features (by weight magnitude):")
        for i, idx in enumerate(top_indices[::-1]):
            print(f"  Feature {idx}: {weights[idx]:.4f}")
        
        print("\nExperiment completed successfully!")
    except ValueError as e:
        print(f"Experiment failed: {e}")
        print("Try adjusting hyperparameters (reduce beta or increase batch size)")


if __name__ == "__main__":
    main()