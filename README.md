# Repository to implement The Quotient Bayesian Learning Rule

This repository implements Bayesian Logistic Regression using two approaches:
1. Student's t variational approximation with natural gradient variational inference (based on the work of Lin et al.)
2. Normal-Wishart approximation (Quotient Bayesian Learning Rule)

## Installation

```bash
uv sync
```

Test the installation with pytest:

```bash
make test
```

## Usage

To run main experiment file just do `python run_vi_comparison.py`

### Student's t Implementation

1. **Default run with synthetic data**:
```bash
python bayesian_logistic.py
```

2. **With specific dataset**:
```bash
python bayesian_logistic.py --dataset breast_cancer
# or
python bayesian_logistic.py --dataset sonar
```

3. **With custom parameters**:
```bash
python bayesian_logistic.py --dataset breast_cancer --epochs 500 --batch_size 64 --beta 0.00005
```

4. **With custom config file**:
```bash
python bayesian_logistic.py --dataset breast_cancer --config path/to/config.json
```

### Normal-Wishart Implementation

1. **Default run with synthetic data**:
```bash
python bayesian_logistic_nw.py
```

2. **With specific dataset**:
```bash
python bayesian_logistic_nw.py --dataset breast_cancer
```

3. **With custom parameters**:
```bash
python bayesian_logistic_nw.py --dataset sonar --epochs 500 --batch_size 20 --beta 0.0005 --reduction UMAP
```

Quick example with synthetic data (good for sanity checks as it has a perfect linear boundary):
```bash
python bayesian_logistic_nw.py --dataset synthetic --epochs 100 --batch_size 10 --beta 5e-5
```

## Command Line Arguments

Arguments available for both implementations:

- `--dataset`: Choose between "synthetic", "breast_cancer", or "sonar" (default: synthetic)
- `--config`: Path to a custom config file
- `--epochs`: Number of training epochs
- `--batch_size`: Batch size for training
- `--beta`: Learning rate
- `--reduction`: Dimensionality reduction method for visualization ("PCA", "t-SNE", or "UMAP")
- `--seed`: Random seed for reproducibility (default: 42)

Additional parameters for Normal-Wishart implementation:
- `--kappa0`: Initial kappa value for the Normal-Wishart distribution
- `--nu0`: Initial nu value for the Normal-Wishart distribution

## Default Configurations

### Student's t Implementation
```python
DEFAULT_CONFIG = {
    "synthetic": {
        "prior_a0": 3.0,
        "n_epochs": 300,
        "batch_size": 32,
        "beta": 0.01,
        "reduction_method": "PCA"
    },
    "breast_cancer": {
        "prior_a0": 3.0,
        "n_epochs": 300,
        "batch_size": 64,
        "beta": 0.00005,
        "reduction_method": "t-SNE"
    },
    "sonar": {
        "prior_a0": 3.0,
        "n_epochs": 500,
        "batch_size": 20,
        "beta": 0.0005,
        "reduction_method": "UMAP"
    }
}
```

### Normal-Wishart Implementation
```python
DEFAULT_CONFIG = {
    "synthetic": {
        "n_epochs": 300,
        "batch_size": 32,
        "beta": 0.01,
        "reduction_method": "PCA",
        "kappa0": 0.01,
        "nu0": None  # Will be set to dim + 3
    },
    "breast_cancer": {
        "n_epochs": 300,
        "batch_size": 64,
        "beta": 0.00005,
        "reduction_method": "t-SNE",
        "kappa0": 0.01,
        "nu0": None  # Will be set to dim + 3
    },
    "sonar": {
        "n_epochs": 500,
        "batch_size": 20,
        "beta": 0.0005,
        "reduction_method": "UMAP",
        "kappa0": 0.01,
        "nu0": None  # Will be set to dim + 3
    }
}
```

## Output

Results are saved in a timestamped directory under `results/` with:
- Training metrics in `metrics.json`
- ELBO curve plot
- Decision boundary plot (for 2D data)
- Feature importance visualizations
- Correlation matrix plot
- Log file with training progress

## Recommended Parameters

### Lin's Method
```bash
python bayesian_logistic.py --dataset sonar --beta 0.0009 --batch_size 256
```

### Normal-Wishart Method
```bash
python bayesian_logistic_nw.py --dataset sonar --beta 0.0005 --batch_size 20
```
