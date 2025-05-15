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

from src.gstmm.vi.models.logistic import BayesianLogisticRegression
from gstmm.vi.vi_distributions import StudentTDistribution, NormalWishartDistribution
from src.gstmm.vi.bbvi import BBVI
from src.gstmm.vi.natgrad import NaturalGradientVI

# ---- DATASET LOADERS ----
def load_breast_cancer_dataset():
    data = load_breast_cancer()
    X = data.data
    y = data.target
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, y_train, X_test, y_test

def load_sonar_dataset():
    data = fetch_openml(name="sonar", version=1, as_frame=True)
    X = data.data.values
    y = (data.target.values == "M").astype(int)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, y_train, X_test, y_test

def load_spambase_dataset():
    data = fetch_openml(name="spambase", version=1, as_frame=True)
    X = data.data.values
    y = data.target.astype(int).values
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, y_train, X_test, y_test

def load_diabetes_dataset():
    data = fetch_openml(name="diabetes", version=1, as_frame=True)
    X = data.data.values
    # Map 'tested_negative' -> 0, 'tested_positive' -> 1
    y = data.target.replace({'tested_negative': 0, 'tested_positive': 1}).astype(int).values
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, y_train, X_test, y_test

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

METHODS = [
    "bbvi",
    "natgrad_studentt",
    "natgrad_nw",
]

def run_method(method, X_train, y_train, X_test, y_test, n_epochs=10, seed=0, starting_lr=1e-6):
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

def main():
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

if __name__ == "__main__":
    main() 