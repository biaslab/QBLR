import math
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from typing import Tuple, Dict, Any


def compute_posterior_predictive_samples(model, var_dist, X_test, y_test, n_samples=50, key=None):
    """
    Compute predictive posterior accuracy by averaging predictions over posterior samples.
    
    This is the true Bayesian approach: sample multiple parameter sets from the posterior,
    make predictions with each, and average the results. This accounts for parameter
    uncertainty and typically gives better calibrated predictions than the MAP approach.
    
    Args:
        model: Bayesian model (e.g., BayesianLogisticRegression)
        var_dist: Variational distribution (StudentT or NormalWishart)
        X_test: Test features
        y_test: Test labels
        n_samples: Number of posterior samples
        key: PRNG key
        
    Returns:
        Dict containing accuracy samples, predictive probabilities, and uncertainty metrics
    """
    if key is None:
        key = jr.PRNGKey(0)
    
    acc_samples = []
    predictive_probs = []
    
    # Determine distribution type and sampling method
    is_student_t = hasattr(var_dist, 'sigma') and hasattr(var_dist, 'a')  # Student-T
    is_normal_wishart = hasattr(var_dist, 'Psi') and hasattr(var_dist, 'kappa')  # Normal-Wishart
    
    for i in range(n_samples):
        key, subkey = jr.split(key)
        
        if is_student_t:
            # Student-T distribution sampling
            z, _ = var_dist.sample_with_params(
                var_dist.mu, var_dist.sigma, var_dist.a, 
                n_samples=1, key=subkey
            )
        elif is_normal_wishart:
            # Normal-Wishart distribution sampling
            z, _ = var_dist.sample_with_params(
                var_dist.mu, var_dist.Psi, var_dist.kappa, var_dist.nu, 
                n_samples=1, key=subkey
            )
        else:
            raise ValueError("Unknown variational distribution type")
        
        # Extract single sample vector
        z_vec = z[0] if z.ndim == 2 else z
        
        # Compute predictions (note the negative sign for logistic regression)
        probs = model.predict_proba(-z_vec, X_test)
        predictive_probs.append(probs)
        
        # Compute accuracy for this sample
        acc = float(jnp.mean((probs > 0.5) == y_test))
        acc_samples.append(acc)
    
    # Stack predictive probabilities
    predictive_probs = jnp.stack(predictive_probs)  # (n_samples, n_test)
    
    # Compute uncertainty metrics
    predictive_entropy = compute_predictive_entropy(predictive_probs)
    
    # Compute accuracy statistics
    acc_stats = compute_accuracy_statistics(acc_samples)
    
    return {
        'acc_samples': acc_samples,
        'predictive_probs': predictive_probs,
        **predictive_entropy,  # Unpack entropy metrics to top level
        **acc_stats
    }


def compute_predictive_entropy(predictive_probs):
    """
    Compute predictive entropy from probability samples.
    
    Args:
        predictive_probs: Array of shape (n_samples, n_test) with probability predictions
        
    Returns:
        Dict with entropy statistics
    """
    # Compute entropy for each test point
    entropy_per_point = -jnp.mean(
        predictive_probs * jnp.log(predictive_probs + 1e-8) + 
        (1 - predictive_probs) * jnp.log(1 - predictive_probs + 1e-8), 
        axis=0
    )
    
    return {
        'predictive_entropy_mean': float(jnp.mean(entropy_per_point)),
        'predictive_entropy_std': float(jnp.std(entropy_per_point)),
        'predictive_entropy_per_point': entropy_per_point
    }


def compute_accuracy_statistics(acc_samples):
    """
    Compute accuracy statistics from posterior samples.
    
    Args:
        acc_samples: List of accuracy values from different posterior samples
        
    Returns:
        Dict with accuracy statistics
    """
    if len(acc_samples) == 0:
        return {
            'acc_sample_mean': np.nan,
            'acc_sample_std': np.nan,
            'acc_sample_sem': np.nan,
            'n_samples': 0
        }
    
    acc_mean = float(np.mean(acc_samples))
    acc_std = float(np.std(acc_samples))
    acc_sem = float(acc_std / math.sqrt(len(acc_samples))) if len(acc_samples) > 0 else 0.0
    
    return {
        'acc_sample_mean': acc_mean,
        'acc_sample_std': acc_std,
        'acc_sample_sem': acc_sem,
        'n_samples': len(acc_samples)
    }


def compute_map_accuracy(model, var_dist, X_test, y_test):
    """
    Compute MAP-like accuracy using posterior mean parameters as a point estimate.
    
    This treats the posterior mean (mu) as a single "best" parameter estimate
    and makes predictions with it, similar to a deterministic/MLE approach.
    
    Args:
        model: Bayesian model
        var_dist: Variational distribution
        X_test: Test features  
        y_test: Test labels
        
    Returns:
        MAP accuracy value
    """
    # Use posterior mean (mu) as MAP estimate
    mu = var_dist.mu
    y_pred_mean = model.predict_proba(-mu, X_test)
    y_pred_class = (y_pred_mean > 0.5).astype(int)
    accuracy = float(jnp.mean(y_pred_class == y_test))
    return accuracy


def format_posterior_metrics(map_acc, posterior_metrics):
    """
    Format posterior metrics for display.
    
    Args:
        map_acc: MAP accuracy (using posterior mean parameters)
        posterior_metrics: Dict from compute_posterior_predictive_samples
        
    Returns:
        Formatted string with metrics
    """
    return (
        f"MAP Accuracy: {map_acc:.4f} | "
        f"Predictive Posterior Accuracy: {posterior_metrics['acc_sample_mean']:.4f} ± {posterior_metrics['acc_sample_std']:.4f} | "
        f"Pred. Entropy: {posterior_metrics['predictive_entropy_mean']:.4f}"
    ) 