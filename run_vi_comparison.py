import time
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import jax.random as jr
from sklearn.datasets import load_breast_cancer, fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import math
from typing import Dict, List, Tuple, Any
from scipy import stats

from src.gstmm.vi.models.logistic import BayesianLogisticRegression
from gstmm.vi.vi_distributions import StudentTDistribution, NormalWishartDistribution
from src.gstmm.vi.bbvi import BBVI
from src.gstmm.vi.natgrad import NaturalGradientVI

# ---- ENHANCED DATASET LOADERS WITH MULTIPLE SPLITS ----
def load_breast_cancer_dataset_single(random_state=42):
    """Single split version for backward compatibility"""
    data = load_breast_cancer()
    X = data.data
    y = data.target
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    return X_train, y_train, X_test, y_test

def load_breast_cancer_multiple_splits(n_splits=5, test_size=0.2, base_seed=42):
    """Multiple splits version"""
    data = load_breast_cancer()
    X = data.data
    y = data.target
    X = StandardScaler().fit_transform(X)
    
    splits = []
    for i in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=base_seed + i
        )
        splits.append((X_train, y_train, X_test, y_test))
    return splits

def load_sonar_dataset_single(random_state=42):
    """Single split version for backward compatibility"""
    data = fetch_openml(name="sonar", version=1, as_frame=True)
    X = data.data.values
    y = (data.target.values == "M").astype(int)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    return X_train, y_train, X_test, y_test

def load_sonar_multiple_splits(n_splits=5, test_size=0.2, base_seed=42):
    """Multiple splits version"""
    data = fetch_openml(name="sonar", version=1, as_frame=True)
    X = data.data.values
    y = (data.target.values == "M").astype(int)
    X = StandardScaler().fit_transform(X)
    
    splits = []
    for i in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=base_seed + i
        )
        splits.append((X_train, y_train, X_test, y_test))
    return splits

def load_spambase_dataset_single(random_state=42):
    """Single split version for backward compatibility"""
    data = fetch_openml(name="spambase", version=1, as_frame=True)
    X = data.data.values
    y = data.target.astype(int).values
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    return X_train, y_train, X_test, y_test

def load_spambase_multiple_splits(n_splits=5, test_size=0.2, base_seed=42):
    """Multiple splits version"""
    data = fetch_openml(name="spambase", version=1, as_frame=True)
    X = data.data.values
    y = data.target.astype(int).values
    X = StandardScaler().fit_transform(X)
    
    splits = []
    for i in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=base_seed + i
        )
        splits.append((X_train, y_train, X_test, y_test))
    return splits

def load_diabetes_dataset_single(random_state=42):
    """Single split version for backward compatibility"""
    data = fetch_openml(name="diabetes", version=1, as_frame=True)
    X = data.data.values
    # Map 'tested_negative' -> 0, 'tested_positive' -> 1
    y = data.target.replace({'tested_negative': 0, 'tested_positive': 1}).astype(int).values
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    return X_train, y_train, X_test, y_test

def load_diabetes_multiple_splits(n_splits=5, test_size=0.2, base_seed=42):
    """Multiple splits version"""
    data = fetch_openml(name="diabetes", version=1, as_frame=True)
    X = data.data.values
    # Map 'tested_negative' -> 0, 'tested_positive' -> 1
    y = data.target.replace({'tested_negative': 0, 'tested_positive': 1}).astype(int).values
    X = StandardScaler().fit_transform(X)
    
    splits = []
    for i in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=base_seed + i
        )
        splits.append((X_train, y_train, X_test, y_test))
    return splits

# Backward compatibility - keep original function names
def load_breast_cancer_dataset():
    return load_breast_cancer_dataset_single()

def load_sonar_dataset():
    return load_sonar_dataset_single()

def load_spambase_dataset():
    return load_spambase_dataset_single()

def load_diabetes_dataset():
    return load_diabetes_dataset_single()

def load_mammographic_masses_dataset():
    data = fetch_openml(data_id=151, as_frame=True)
    X_df = data.data
    # Convert all columns to numeric, coercing errors to NaN
    X = X_df.apply(pd.to_numeric, errors='coerce').values
    y_raw = data.target
    # Remove rows with any NaN in X
    mask = ~np.isnan(X).any(axis=1)
    X, y_raw = X[mask], y_raw[mask]
    print("Unique target values in mammographic_masses:", y_raw.value_counts().to_dict())
    y = y_raw.replace({
        '0': 0, '1': 1,
        'benign': 0, 'malignant': 1,
        'B': 0, 'M': 1,
        'DOWN': 0, 'UP': 1,
        0: 0, 1: 1
    })
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(f"Unmapped target values in mammographic_masses: {set(y.unique())}")
    y = y.astype(int).values
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, y_train, X_test, y_test

DATASETS = {
    "breast_cancer": load_breast_cancer_dataset,
    "sonar": load_sonar_dataset,
    "spambase": load_spambase_dataset,
    "diabetes": load_diabetes_dataset,
}

DATASETS_MULTIPLE_SPLITS = {
    "breast_cancer": load_breast_cancer_multiple_splits,
    "sonar": load_sonar_multiple_splits,
    "spambase": load_spambase_multiple_splits,
    "diabetes": load_diabetes_multiple_splits,
}

METHODS = [
    "bbvi",
    "natgrad_studentt",
    "natgrad_nw",
]

def run_method(method, X_train, y_train, X_test, y_test, n_epochs=10, seed=0, starting_lr=1e-6):
    """Original single-run method - kept for backward compatibility"""
    key = jr.PRNGKey(seed)
    n_features = X_train.shape[1]
    param_dim = n_features + 1

    if method == "bbvi":
        model = BayesianLogisticRegression(input_dim=n_features)
        var_dist = StudentTDistribution(dim=param_dim, prior_a0=3.0, seed=seed)
        vi = BBVI(model, var_dist)
        vi.fit((X_train, y_train), n_epochs=n_epochs, batch_size=32, beta=starting_lr, n_samples=10, seed=seed, verbose=False)
        mu = var_dist.mu
        acc_mean = float(jnp.mean((model.predict_proba(-mu, X_test) > 0.5) == y_test))
        acc_samples = []
        for i in range(10):
            key, subkey = jr.split(key)
            z, _ = var_dist.sample_with_params(var_dist.mu, var_dist.sigma, var_dist.a, n_samples=1, key=subkey)
            z_vec = z[0] if z.ndim == 2 else z
            acc = float(jnp.mean((model.predict_proba(-z_vec, X_test) > 0.5) == y_test))
            acc_samples.append(acc)
        acc_sample_mean = np.mean(acc_samples)
        acc_sample_std = np.std(acc_samples)
        acc_mean_sem = acc_sample_std / math.sqrt(len(acc_samples))
        return acc_mean, acc_sample_mean, acc_sample_std, acc_mean_sem

    elif method == "natgrad_studentt":
        model = BayesianLogisticRegression(input_dim=n_features)
        var_dist = StudentTDistribution(dim=param_dim, prior_a0=3.0, seed=seed)
        vi = NaturalGradientVI(model, var_dist)
        vi.fit((X_train, y_train), n_epochs=n_epochs, batch_size=32, beta=starting_lr, verbose=False)
        mu = var_dist.mu
        acc_mean = float(jnp.mean((model.predict_proba(-mu, X_test) > 0.5) == y_test))
        acc_samples = []
        for i in range(10):
            key, subkey = jr.split(key)
            z, _ = var_dist.sample_with_params(var_dist.mu, var_dist.sigma, var_dist.a, n_samples=1, key=subkey)
            z_vec = z[0] if z.ndim == 2 else z
            acc = float(jnp.mean((model.predict_proba(-z_vec, X_test) > 0.5) == y_test))
            acc_samples.append(acc)
        acc_sample_mean = np.mean(acc_samples)
        acc_sample_std = np.std(acc_samples)
        acc_mean_sem = acc_sample_std / math.sqrt(len(acc_samples))
        return acc_mean, acc_sample_mean, acc_sample_std, acc_mean_sem

    elif method == "natgrad_nw":
        model = BayesianLogisticRegression(input_dim=n_features)
        var_dist = NormalWishartDistribution(dim=param_dim, kappa0=1.0, nu0=param_dim+3, seed=seed)
        vi = NaturalGradientVI(model, var_dist, hessian_diag=False)
        vi.fit((X_train, y_train), n_epochs=n_epochs, batch_size=32, beta=starting_lr, verbose=False)
        mu, std = var_dist.marginal_mean_std()
        acc_mean = float(jnp.mean((model.predict_proba(mu, X_test) > 0.5) == y_test))
        acc_samples = []
        for i in range(10):
            key, subkey = jr.split(key)
            z, _ = var_dist.sample_with_params(var_dist.mu, var_dist.Psi, var_dist.kappa, var_dist.nu, n_samples=1, key=subkey)
            z_vec = z[0] if z.ndim == 2 else z
            acc = float(jnp.mean((model.predict_proba(-z_vec, X_test) > 0.5) == y_test))
            acc_samples.append(acc)
        acc_sample_mean = np.mean(acc_samples)
        acc_sample_std = np.std(acc_samples)
        acc_mean_sem = acc_sample_std / math.sqrt(len(acc_samples))
        return acc_mean, acc_sample_mean, acc_sample_std, acc_mean_sem

    else:
        raise ValueError(f"Unknown method: {method}")

def run_method_enhanced(method: str, X_train: np.ndarray, y_train: np.ndarray, 
                       X_test: np.ndarray, y_test: np.ndarray, 
                       n_epochs: int = 10, seed: int = 0, starting_lr: float = 1e-6,
                       split_id: int = 0, n_posterior_samples: int = 10, 
                       track_elbo: bool = False) -> Dict[str, Any]:
    """Enhanced method runner with additional metrics, metadata, and optional ELBO tracking"""
    key = jr.PRNGKey(seed)
    n_features = X_train.shape[1]
    param_dim = n_features + 1
    
    start_time = time.time()
    
    result = {
        'method': method,
        'split_id': split_id,
        'seed': seed,
        'n_features': n_features,
        'n_train': len(y_train),
        'n_test': len(y_test),
        'n_epochs': n_epochs,
        'starting_lr': starting_lr,
    }

    try:
        if method == "bbvi":
            model = BayesianLogisticRegression(input_dim=n_features)
            var_dist = StudentTDistribution(dim=param_dim, prior_a0=3.0, seed=seed)
            vi = BBVI(model, var_dist)
            
            # Track ELBO if requested
            if track_elbo:
                elbo_history = vi.fit((X_train, y_train), n_epochs=n_epochs, batch_size=32, 
                                    beta=starting_lr, n_samples=10, seed=seed, verbose=False)
                result['elbo_history'] = elbo_history
                result['final_elbo'] = float(elbo_history[-1]) if elbo_history else np.nan
            else:
                vi.fit((X_train, y_train), n_epochs=n_epochs, batch_size=32, beta=starting_lr, 
                      n_samples=10, seed=seed, verbose=False)
                result['elbo_history'] = []
                result['final_elbo'] = np.nan
                
            mu = var_dist.mu
            acc_mean = float(jnp.mean((model.predict_proba(-mu, X_test) > 0.5) == y_test))
            
            # Enhanced posterior sampling with uncertainty quantification
            acc_samples = []
            predictive_probs = []
            for i in range(n_posterior_samples):
                key, subkey = jr.split(key)
                z, _ = var_dist.sample_with_params(var_dist.mu, var_dist.sigma, var_dist.a, n_samples=1, key=subkey)
                z_vec = z[0] if z.ndim == 2 else z
                probs = model.predict_proba(-z_vec, X_test)
                predictive_probs.append(probs)
                acc = float(jnp.mean((probs > 0.5) == y_test))
                acc_samples.append(acc)
            
            # Compute uncertainty metrics
            predictive_probs = jnp.stack(predictive_probs)  # (n_samples, n_test)
            predictive_entropy = -jnp.mean(
                predictive_probs * jnp.log(predictive_probs + 1e-8) + 
                (1 - predictive_probs) * jnp.log(1 - predictive_probs + 1e-8), 
                axis=0
            )
            
            result.update({
                'acc_mean': acc_mean,
                'acc_sample_mean': float(np.mean(acc_samples)),
                'acc_sample_std': float(np.std(acc_samples)),
                'acc_sample_sem': float(np.std(acc_samples) / math.sqrt(len(acc_samples))),
                'predictive_entropy_mean': float(jnp.mean(predictive_entropy)),
                'predictive_entropy_std': float(jnp.std(predictive_entropy)),
                'convergence_status': 'success',
            })

        elif method == "natgrad_studentt":
            model = BayesianLogisticRegression(input_dim=n_features)
            var_dist = StudentTDistribution(dim=param_dim, prior_a0=3.0, seed=seed)
            vi = NaturalGradientVI(model, var_dist)
            
            # Track ELBO - NaturalGradientVI.fit() returns elbo_values
            if track_elbo:
                elbo_history = vi.fit((X_train, y_train), n_epochs=n_epochs, batch_size=32, beta=starting_lr, verbose=False, elbo_log_freq=1)
                result['elbo_history'] = elbo_history
                result['final_elbo'] = float(elbo_history[-1]) if elbo_history else np.nan
            else:
                vi.fit((X_train, y_train), n_epochs=n_epochs, batch_size=32, beta=starting_lr, verbose=False)
                result['elbo_history'] = []
                result['final_elbo'] = np.nan
                
            mu = var_dist.mu
            acc_mean = float(jnp.mean((model.predict_proba(-mu, X_test) > 0.5) == y_test))
            
            # Enhanced posterior sampling with uncertainty quantification
            acc_samples = []
            predictive_probs = []
            for i in range(n_posterior_samples):
                key, subkey = jr.split(key)
                z, _ = var_dist.sample_with_params(var_dist.mu, var_dist.sigma, var_dist.a, n_samples=1, key=subkey)
                z_vec = z[0] if z.ndim == 2 else z
                probs = model.predict_proba(-z_vec, X_test)
                predictive_probs.append(probs)
                acc = float(jnp.mean((probs > 0.5) == y_test))
                acc_samples.append(acc)
            
            # Compute uncertainty metrics
            predictive_probs = jnp.stack(predictive_probs)  # (n_samples, n_test)
            predictive_entropy = -jnp.mean(
                predictive_probs * jnp.log(predictive_probs + 1e-8) + 
                (1 - predictive_probs) * jnp.log(1 - predictive_probs + 1e-8), 
                axis=0
            )
                
            result.update({
                'acc_mean': acc_mean,
                'acc_sample_mean': float(np.mean(acc_samples)),
                'acc_sample_std': float(np.std(acc_samples)),
                'acc_sample_sem': float(np.std(acc_samples) / math.sqrt(len(acc_samples))),
                'predictive_entropy_mean': float(jnp.mean(predictive_entropy)),
                'predictive_entropy_std': float(jnp.std(predictive_entropy)),
                'convergence_status': 'success',
            })

        elif method == "natgrad_nw":
            model = BayesianLogisticRegression(input_dim=n_features)
            
            # For horizontal space projection ablation
            if track_elbo:
                # Run with and without horizontal space projection
                var_dist_with = NormalWishartDistribution(dim=param_dim, kappa0=1.0, nu0=param_dim+3, 
                                                         seed=seed, skip_horizontal_space_projection=False)
                var_dist_without = NormalWishartDistribution(dim=param_dim, kappa0=1.0, nu0=param_dim+3, 
                                                           seed=seed, skip_horizontal_space_projection=True)
                
                vi_with = NaturalGradientVI(model, var_dist_with, hessian_diag=False)
                vi_without = NaturalGradientVI(model, var_dist_without, hessian_diag=False)
                
                # Run with projection
                try:
                    elbo_with = vi_with.fit((X_train, y_train), n_epochs=n_epochs, batch_size=32, beta=starting_lr, verbose=False, elbo_log_freq=1)
                    result['convergence_with_projection'] = 'success'
                    result['elbo_history_with_projection'] = elbo_with
                    
                    mu_with, std_with = var_dist_with.marginal_mean_std()
                    acc_mean_with = float(jnp.mean((model.predict_proba(mu_with, X_test) > 0.5) == y_test))
                    result['acc_mean_with_projection'] = acc_mean_with
                except Exception as e:
                    result['convergence_with_projection'] = 'failed'
                    result['acc_mean_with_projection'] = np.nan
                    result['elbo_history_with_projection'] = []
                    print(f"With projection failed: {str(e)}")
                
                # Run without projection
                try:
                    elbo_without = vi_without.fit((X_train, y_train), n_epochs=n_epochs, batch_size=32, beta=starting_lr, verbose=False, elbo_log_freq=1)
                    result['convergence_without_projection'] = 'success'
                    result['elbo_history_without_projection'] = elbo_without
                    
                    mu_without, std_without = var_dist_without.marginal_mean_std()
                    acc_mean_without = float(jnp.mean((model.predict_proba(mu_without, X_test) > 0.5) == y_test))
                    result['acc_mean_without_projection'] = acc_mean_without
                except Exception as e:
                    result['convergence_without_projection'] = 'failed'
                    result['acc_mean_without_projection'] = np.nan
                    result['elbo_history_without_projection'] = []
                    print(f"Without projection failed: {str(e)}")
                
                # Use the successful run for main results
                if result['convergence_with_projection'] == 'success':
                    var_dist = var_dist_with
                    mu, std = mu_with, std_with
                    acc_mean = acc_mean_with
                    result['elbo_history'] = result['elbo_history_with_projection']
                    result['final_elbo'] = float(result['elbo_history'][-1]) if result['elbo_history'] else np.nan
                elif result['convergence_without_projection'] == 'success':
                    var_dist = var_dist_without  
                    mu, std = mu_without, std_without
                    acc_mean = acc_mean_without
                    result['elbo_history'] = result['elbo_history_without_projection']
                    result['final_elbo'] = float(result['elbo_history'][-1]) if result['elbo_history'] else np.nan
                else:
                    raise Exception("Both projection variants failed")
            else:
                # Standard run with projection
                var_dist = NormalWishartDistribution(dim=param_dim, kappa0=1.0, nu0=param_dim+3, seed=seed)
                vi = NaturalGradientVI(model, var_dist, hessian_diag=False)
                elbo_history = vi.fit((X_train, y_train), n_epochs=n_epochs, batch_size=32, beta=starting_lr, verbose=False, elbo_log_freq=1)
                mu, std = var_dist.marginal_mean_std()
                acc_mean = float(jnp.mean((model.predict_proba(mu, X_test) > 0.5) == y_test))
                result['elbo_history'] = elbo_history
                result['final_elbo'] = float(elbo_history[-1]) if elbo_history else np.nan
            
            # Enhanced posterior sampling with uncertainty quantification
            acc_samples = []
            predictive_probs = []
            for i in range(n_posterior_samples):
                key, subkey = jr.split(key)
                z, _ = var_dist.sample_with_params(var_dist.mu, var_dist.Psi, var_dist.kappa, var_dist.nu, n_samples=1, key=subkey)
                z_vec = z[0] if z.ndim == 2 else z
                probs = model.predict_proba(-z_vec, X_test)
                predictive_probs.append(probs)
                acc = float(jnp.mean((probs > 0.5) == y_test))
                acc_samples.append(acc)
            
            # Compute uncertainty metrics
            predictive_probs = jnp.stack(predictive_probs)  # (n_samples, n_test)
            predictive_entropy = -jnp.mean(
                predictive_probs * jnp.log(predictive_probs + 1e-8) + 
                (1 - predictive_probs) * jnp.log(1 - predictive_probs + 1e-8), 
                axis=0
            )
                
            result.update({
                'acc_mean': acc_mean,
                'acc_sample_mean': float(np.mean(acc_samples)),
                'acc_sample_std': float(np.std(acc_samples)),
                'acc_sample_sem': float(np.std(acc_samples) / math.sqrt(len(acc_samples))),
                'predictive_entropy_mean': float(jnp.mean(predictive_entropy)),
                'predictive_entropy_std': float(jnp.std(predictive_entropy)),
                'convergence_status': 'success',
            })

        else:
            raise ValueError(f"Unknown method: {method}")
            
    except Exception as e:
        print(f"Error in method {method}, split {split_id}, seed {seed}: {str(e)}")
        result.update({
            'acc_mean': np.nan,
            'acc_sample_mean': np.nan,
            'acc_sample_std': np.nan,
            'acc_sample_sem': np.nan,
            'predictive_entropy_mean': np.nan,
            'predictive_entropy_std': np.nan,
            'convergence_status': 'failed',
            'error_message': str(e),
            'elbo_history': [],
            'final_elbo': np.nan,
        })
    
    result['training_time'] = time.time() - start_time
    return result

def run_multiple_splits_experiment(dataset_name: str, n_splits: int = 5, n_seeds_per_split: int = 3, 
                                  n_epochs: int = 8000, starting_lr: float = 1e-6,
                                  n_posterior_samples: int = 50, track_elbo: bool = False) -> List[Dict[str, Any]]:
    """Run experiment across multiple train/test splits and seeds"""
    print(f"\n{'='*60}")
    print(f"Running Multiple Splits Experiment: {dataset_name}")
    print(f"  - {n_splits} train/test splits")
    print(f"  - {n_seeds_per_split} seeds per split")  
    print(f"  - {len(METHODS)} methods")
    print(f"  - Total runs: {n_splits * n_seeds_per_split * len(METHODS)}")
    if track_elbo:
        print(f"  - ELBO tracking: ENABLED")
        print(f"  - Horizontal projection ablation: ENABLED for QBLR")
    print(f"{'='*60}")
    
    if dataset_name not in DATASETS_MULTIPLE_SPLITS:
        raise ValueError(f"Dataset {dataset_name} not supported for multiple splits")
    
    # Get all train/test splits
    splits = DATASETS_MULTIPLE_SPLITS[dataset_name](n_splits=n_splits)
    
    all_results = []
    total_runs = 0
    successful_runs = 0
    
    for split_id, (X_train, y_train, X_test, y_test) in enumerate(splits):
        print(f"\n--- Split {split_id + 1}/{n_splits} ---")
        print(f"Train size: {len(y_train)}, Test size: {len(y_test)}")
        
        for seed in range(n_seeds_per_split):
            for method in METHODS:
                total_runs += 1
                print(f"  Running {method} (split={split_id+1}, seed={seed+1})...", end=" ")
                
                result = run_method_enhanced(
                    method=method,
                    X_train=X_train, y_train=y_train,
                    X_test=X_test, y_test=y_test,
                    n_epochs=n_epochs,
                    seed=seed,
                    starting_lr=starting_lr,
                    split_id=split_id,
                    n_posterior_samples=n_posterior_samples,
                    track_elbo=track_elbo
                )
                
                result['dataset'] = dataset_name
                all_results.append(result)
                
                if result['convergence_status'] == 'success':
                    successful_runs += 1
                    success_msg = f"✓ acc_mean={result['acc_mean']:.3f}, time={result['training_time']:.1f}s"
                    if track_elbo and method == "natgrad_nw":
                        # Show horizontal projection ablation results
                        with_proj = result.get('convergence_with_projection', 'N/A')
                        without_proj = result.get('convergence_without_projection', 'N/A')
                        success_msg += f", proj: {with_proj}/{without_proj}"
                    print(success_msg)
                else:
                    print(f"✗ Failed: {result.get('error_message', 'Unknown error')}")
    
    print(f"\nExperiment completed: {successful_runs}/{total_runs} successful runs")
    return all_results

def compute_statistical_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute statistical summary across splits and seeds"""
    summary = {}
    
    # Group results by dataset and method
    grouped = {}
    for result in results:
        if result['convergence_status'] != 'success':
            continue
            
        key = (result['dataset'], result['method'])
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(result)
    
    # Compute statistics for each group
    for (dataset, method), group_results in grouped.items():
        if len(group_results) == 0:
            continue
            
        # Extract metrics
        acc_means = [r['acc_mean'] for r in group_results]
        acc_sample_means = [r['acc_sample_mean'] for r in group_results]
        acc_sample_stds = [r['acc_sample_std'] for r in group_results]
        training_times = [r['training_time'] for r in group_results]
        
        n_runs = len(group_results)
        confidence_level = 0.95
        alpha = 1 - confidence_level
        
        # Compute statistics with confidence intervals
        def compute_stats(values):
            if len(values) == 0:
                return {'mean': np.nan, 'std': np.nan, 'sem': np.nan, 'ci_lower': np.nan, 'ci_upper': np.nan}
            
            mean_val = np.mean(values)
            std_val = np.std(values, ddof=1) if len(values) > 1 else 0.0
            sem_val = std_val / np.sqrt(len(values)) if len(values) > 0 else 0.0
            
            # Confidence interval using t-distribution
            if len(values) > 1:
                t_critical = stats.t.ppf(1 - alpha/2, df=len(values)-1)
                margin_error = t_critical * sem_val
                ci_lower = mean_val - margin_error
                ci_upper = mean_val + margin_error
            else:
                ci_lower = ci_upper = mean_val
                
            return {
                'mean': mean_val,
                'std': std_val, 
                'sem': sem_val,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'n': len(values)
            }
        
        summary[(dataset, method)] = {
            'acc_mean_stats': compute_stats(acc_means),
            'acc_sample_mean_stats': compute_stats(acc_sample_means),
            'acc_sample_std_stats': compute_stats(acc_sample_stds),
            'training_time_stats': compute_stats(training_times),
            'n_successful_runs': n_runs,
            'success_rate': n_runs / (len([r for r in results if r['dataset'] == dataset and r['method'] == method])),
        }
    
    return summary

def perform_significance_tests(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Perform statistical significance tests between methods"""
    # Group results by dataset and method
    grouped = {}
    for result in results:
        if result['convergence_status'] != 'success':
            continue
            
        dataset = result['dataset']
        method = result['method']
        
        if dataset not in grouped:
            grouped[dataset] = {}
        if method not in grouped[dataset]:
            grouped[dataset][method] = []
            
        grouped[dataset][method].append(result['acc_mean'])
    
    significance_results = {}
    
    for dataset in grouped:
        significance_results[dataset] = {}
        methods = list(grouped[dataset].keys())
        
        # Pairwise t-tests between methods
        for i, method1 in enumerate(methods):
            for j, method2 in enumerate(methods):
                if i >= j:  # Only test each pair once
                    continue
                    
                values1 = grouped[dataset][method1]
                values2 = grouped[dataset][method2]
                
                if len(values1) > 1 and len(values2) > 1:
                    # Welch's t-test (unequal variances)
                    t_stat, p_value = stats.ttest_ind(values1, values2, equal_var=False)
                    
                    significance_results[dataset][f"{method1}_vs_{method2}"] = {
                        'p_value': p_value,
                        't_statistic': t_stat,
                        'significant_005': p_value < 0.05,
                        'significant_001': p_value < 0.01,
                        'mean_diff': np.mean(values1) - np.mean(values2),
                        'n1': len(values1),
                        'n2': len(values2)
                    }
    
    return significance_results

def create_enhanced_results_table(summary: Dict[str, Any], significance_tests: Dict[str, Any]) -> pd.DataFrame:
    """Create enhanced results table with statistics"""
    rows = []
    
    for (dataset, method), stats in summary.items():
        acc_mean_stats = stats['acc_mean_stats']
        acc_sample_stats = stats['acc_sample_mean_stats']
        time_stats = stats['training_time_stats']
        
        # Format confidence intervals
        acc_mean_ci = f"[{acc_mean_stats['ci_lower']:.3f}, {acc_mean_stats['ci_upper']:.3f}]"
        acc_sample_ci = f"[{acc_sample_stats['ci_lower']:.3f}, {acc_sample_stats['ci_upper']:.3f}]"
        
        row = {
            'Dataset': dataset,
            'Method': method,
            'Acc_Mean': f"{acc_mean_stats['mean']:.3f} ± {acc_mean_stats['std']:.3f}",
            'Acc_Mean_CI': acc_mean_ci,
            'Acc_Sample': f"{acc_sample_stats['mean']:.3f} ± {acc_sample_stats['std']:.3f}",
            'Acc_Sample_CI': acc_sample_ci,
            'Time_s': f"{time_stats['mean']:.1f} ± {time_stats['std']:.1f}",
            'N_Runs': stats['n_successful_runs'],
            'Success_Rate': f"{stats['success_rate']:.2f}",
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    return df

def main_single_split():
    """Original main function - kept for backward compatibility"""
    results = []
    n_epochs = 8000  # Set small for quick check; increase for final runs

    for dataset_name, loader in DATASETS.items():
        print(f"=== Dataset: {dataset_name} ===")
        X_train, y_train, X_test, y_test = loader()
        for method in METHODS:
            print(f"  > Method: {method}")
            t0 = time.time()
            acc_mean, acc_sample_mean, acc_sample_std, acc_mean_sem = run_method(
                method, X_train, y_train, X_test, y_test, n_epochs=n_epochs, seed=42
            )
            print(f"    acc_mean={acc_mean:.4f}  acc_sample_mean={acc_sample_mean:.4f} ± {acc_sample_std:.4f}  (time: {time.time()-t0:.1f}s)")
            results.append({
                "dataset": dataset_name,
                "method": method,
                "acc_mean": acc_mean,
                "acc_sample_mean": acc_sample_mean,
                "acc_sample_std": acc_sample_std,
                "acc_mean_sem": acc_mean_sem,
                "n_test_samples": len(y_test),
            })

    df = pd.DataFrame(results)
    df.to_csv("reproduce_plots/main_table/vi_comparison_table.csv", index=False)
    print("\n=== Results Table ===")
    print(df)
    print("\nLaTeX Table:")
    print(df.to_latex(index=False, float_format="%.4f"))

def main_multiple_splits(n_splits: int = 5, n_seeds_per_split: int = 3, n_epochs: int = 8000, 
                        starting_lr: float = 1e-6, n_posterior_samples: int = 50, 
                        track_elbo: bool = False):
    """Enhanced main function with multiple splits and statistical analysis"""
    print("🎯 ENHANCED VI COMPARISON WITH MULTIPLE SPLITS")
    print(f"Configuration: {n_splits} splits × {n_seeds_per_split} seeds × {len(METHODS)} methods")
    print(f"Epochs: {n_epochs}, Learning rate: {starting_lr}")
    print(f"Posterior samples: {n_posterior_samples}")
    if track_elbo:
        print("🔍 ELBO tracking and convergence analysis: ENABLED")
        print("📊 Horizontal space projection ablation: ENABLED for QBLR")
    
    all_results = []
    
    # Run experiments for each dataset
    for dataset_name in DATASETS_MULTIPLE_SPLITS.keys():
        dataset_results = run_multiple_splits_experiment(
            dataset_name=dataset_name,
            n_splits=n_splits,
            n_seeds_per_split=n_seeds_per_split,
            n_epochs=n_epochs,
            starting_lr=starting_lr,
            n_posterior_samples=n_posterior_samples,
            track_elbo=track_elbo
        )
        all_results.extend(dataset_results)
    
    # Compute statistical summaries
    print("\n📊 Computing Statistical Summaries...")
    summary = compute_statistical_summary(all_results)
    significance_tests = perform_significance_tests(all_results)
    
    # Create enhanced results table
    enhanced_df = create_enhanced_results_table(summary, significance_tests)
    
    # Save results
    print("\n💾 Saving Results...")
    
    # Save detailed results
    detailed_df = pd.DataFrame(all_results)
    if track_elbo:
        detailed_df.to_csv("vi_comparison_detailed_results_with_elbo.csv", index=False)
        enhanced_df.to_csv("vi_comparison_enhanced_summary_with_elbo.csv", index=False)
    else:
        detailed_df.to_csv("vi_comparison_detailed_results.csv", index=False)
        enhanced_df.to_csv("vi_comparison_enhanced_summary.csv", index=False)
    
    # Save significance tests
    significance_df_rows = []
    for dataset, tests in significance_tests.items():
        for comparison, test_result in tests.items():
            significance_df_rows.append({
                'dataset': dataset,
                'comparison': comparison,
                **test_result
            })
    if significance_df_rows:
        significance_df = pd.DataFrame(significance_df_rows)
        if track_elbo:
            significance_df.to_csv("vi_comparison_significance_tests_with_elbo.csv", index=False)
        else:
            significance_df.to_csv("vi_comparison_significance_tests.csv", index=False)
    
    # Display results
    print("\n📋 ENHANCED RESULTS SUMMARY")
    print("="*80)
    print(enhanced_df.to_string(index=False))
    
    print(f"\n📈 STATISTICAL SIGNIFICANCE TESTS")
    print("="*80)
    if significance_df_rows:
        for dataset in significance_tests:
            print(f"\n{dataset.upper()}:")
            for comparison, test in significance_tests[dataset].items():
                sig_marker = "***" if test['significant_001'] else ("**" if test['significant_005'] else "")
                print(f"  {comparison}: p={test['p_value']:.4f} {sig_marker} (diff={test['mean_diff']:.3f})")
    
    # Display additional insights if ELBO tracking was enabled
    if track_elbo:
        print(f"\n🔍 ELBO TRACKING AND CONVERGENCE ANALYSIS")
        print("="*80)
        analyze_convergence_results(all_results)
        
        print(f"\n📊 HORIZONTAL SPACE PROJECTION ABLATION (QBLR)")
        print("="*80)
        analyze_projection_ablation_results(all_results)
    
    filename_suffix = "_with_elbo" if track_elbo else ""
    print(f"\n✅ All results saved:")
    print(f"  - Detailed results: vi_comparison_detailed_results{filename_suffix}.csv")
    print(f"  - Summary table: vi_comparison_enhanced_summary{filename_suffix}.csv")
    print(f"  - Significance tests: vi_comparison_significance_tests{filename_suffix}.csv")
    
    return all_results, summary, significance_tests

def analyze_convergence_results(results: List[Dict[str, Any]]):
    """Analyze convergence patterns across methods"""
    method_convergence = {}
    
    for result in results:
        method = result['method']
        if method not in method_convergence:
            method_convergence[method] = {'success': 0, 'failed': 0, 'total': 0}
        
        method_convergence[method]['total'] += 1
        if result['convergence_status'] == 'success':
            method_convergence[method]['success'] += 1
        else:
            method_convergence[method]['failed'] += 1
    
    for method, stats in method_convergence.items():
        success_rate = stats['success'] / stats['total'] * 100
        print(f"  {method}: {success_rate:.1f}% success rate ({stats['success']}/{stats['total']} runs)")

def analyze_projection_ablation_results(results: List[Dict[str, Any]]):
    """Analyze horizontal space projection ablation results for QBLR"""
    qblr_results = [r for r in results if r['method'] == 'natgrad_nw' and 'convergence_with_projection' in r]
    
    if not qblr_results:
        print("  No projection ablation data available")
        return
    
    with_proj_success = sum(1 for r in qblr_results if r.get('convergence_with_projection') == 'success')
    without_proj_success = sum(1 for r in qblr_results if r.get('convergence_without_projection') == 'success')
    total_ablation_runs = len(qblr_results)
    
    print(f"  With projection: {with_proj_success}/{total_ablation_runs} successful ({with_proj_success/total_ablation_runs*100:.1f}%)")
    print(f"  Without projection: {without_proj_success}/{total_ablation_runs} successful ({without_proj_success/total_ablation_runs*100:.1f}%)")
    
    # Analyze performance differences
    with_proj_accs = [r['acc_mean_with_projection'] for r in qblr_results if not np.isnan(r.get('acc_mean_with_projection', np.nan))]
    without_proj_accs = [r['acc_mean_without_projection'] for r in qblr_results if not np.isnan(r.get('acc_mean_without_projection', np.nan))]
    
    if with_proj_accs and without_proj_accs:
        with_proj_mean = np.mean(with_proj_accs)
        without_proj_mean = np.mean(without_proj_accs)
        print(f"  Performance with projection: {with_proj_mean:.3f} ± {np.std(with_proj_accs):.3f}")
        print(f"  Performance without projection: {without_proj_mean:.3f} ± {np.std(without_proj_accs):.3f}")
        print(f"  Projection benefit: {with_proj_mean - without_proj_mean:.3f}")

def main():
    """Main function with option to run single or multiple splits"""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--multiple-splits":
        # Enhanced mode with multiple splits
        n_splits = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
        n_epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 1000  # Reduced for testing
        
        # Check for ELBO tracking flag
        track_elbo = "--track-elbo" in sys.argv
        
        main_multiple_splits(
            n_splits=n_splits, 
            n_seeds_per_split=n_seeds, 
            n_epochs=n_epochs,
            starting_lr=1e-6,
            n_posterior_samples=50,
            track_elbo=track_elbo
        )
    else:
        # Original mode for backward compatibility
        main_single_split()

if __name__ == "__main__":
    main() 