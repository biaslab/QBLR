import jax.numpy as jnp
import matplotlib.pyplot as plt
import jax.random as jr

from gstmm.vi.models.logistic import BayesianLogisticRegression
from gstmm.vi.vi_distributions import StudentTDistribution
from gstmm.vi.natgrad import NaturalGradientVI



def run_blr_student_t_example(dataset, prior_a0=3.0, n_epochs=500, batch_size=32, beta=0.01):
    """
    Run Bayesian Logistic Regression with Student's t approximation using 
    natural gradient variational inference
    
    Args:
        dataset: Tuple of (x_train, y_train, x_test, y_test)
        prior_a0: Shape parameter for Student's t prior
        n_epochs: Number of training epochs
        batch_size: Mini-batch size
        beta: Step size for natural gradient updates
        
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
    plt.plot(jnp.arange(0, n_epochs, 10), elbo_values)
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
        
    plt.tight_layout()
    plt.show()
    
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
        try:
            from sklearn.datasets import load_breast_cancer
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import train_test_split
            
            # Load data
            data = load_breast_cancer()
            x = data.data
            y = data.target
            
            # Standardize features
            scaler = StandardScaler()
            x = scaler.fit_transform(x)
            
            # Split into train/test
            x_train, x_test, y_train, y_test = train_test_split(
                x, y, test_size=0.2, random_state=42
            )
            
            return jnp.array(x_train), jnp.array(y_train), jnp.array(x_test), jnp.array(y_test)
            
        except ImportError:
            print("scikit-learn is required to load the breast cancer dataset.")
            print("Using synthetic data instead.")
            return load_dataset(rng, "synthetic")
            
    elif dataset_name == "sonar":
        # Load sonar dataset (requires scikit-learn)
        try:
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
            
        except ImportError:
            print("scikit-learn is required to load the sonar dataset.")
            print("Using synthetic data instead.")
            return load_dataset(rng, "synthetic")
    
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
    dataset_name = "synthetic"  # Change to "breast_cancer" or "sonar" if desired
    print(f"Loading {dataset_name} dataset...")
    key, subkey = jr.split(key)
    dataset = load_dataset(subkey, dataset_name)
    
    # Run experiment
    print("Running experiment...")
    model, vi, elbo_values = run_blr_student_t_example(
        dataset,
        prior_a0=3.0,
        n_epochs=300,
        batch_size=32,
        beta=0.01
    )
    
    # Print final ELBO
    print(f"Final ELBO: {elbo_values[-1]:.4f}")
    
    # Print shape parameter
    a = vi.variational_dist.a
    print(f"Final shape parameter a: {a:.4f}")
    
    print("Experiment completed successfully!")


if __name__ == "__main__":
    main()