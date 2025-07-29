# Repository to implement The Quotient Bayesian Learning Rule

This repository implements Bayesian Logistic Regression using two approaches:
1. Student's t variational approximation with natural gradient variational inference (based on the work of Lin et al.)
2. Normal-Wishart approximation (Quotient Bayesian Learning Rule)

**🎯 For complete reviewer response workflow, see [Complete Reviewer Response Workflow](#-complete-reviewer-response-workflow) section below.**

## Installation

```bash
uv sync
```

Test the installation with pytest:

```bash
make test
```

## Usage

### Enhanced Multiple Splits Experiment (Recommended)

```bash
# Quick enhanced experiment with ELBO tracking
uv run python run_vi_comparison.py --multiple-splits 3 2 1000 --track-elbo

# Full publication experiment
uv run python run_vi_comparison.py --multiple-splits 5 3 8000 --track-elbo
```

See complete workflow below for the full reviewer response pipeline.

**What this generates:**
- `vi_comparison_detailed_results.csv` - Individual run results
- `vi_comparison_enhanced_summary.csv` - Statistical summary with confidence intervals
- `vi_comparison_significance_tests.csv` - Statistical significance tests between methods

**Key features:**
- Multiple random train/test splits for robust evaluation
- Statistical significance testing between methods  
- Confidence intervals for all metrics
- Enhanced posterior sampling (50 samples vs original 10)
- Both MAP-like and Bayesian predictive performance metrics

### Generate LaTeX Table for Paper

```bash
# Generate publication-ready LaTeX table
uv run python convert_results_to_latex.py
```

See complete workflow below for detailed usage.

### Legacy Single Split Mode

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

### Understanding the Results

**When Acc_Mean ≈ Acc_Sample:**
- Well-calibrated posterior with appropriate uncertainty
- Method has converged to a reliable parameter estimate

**When Acc_Mean >> Acc_Sample:**
- Posterior may be overconfident or poorly calibrated
- High epistemic uncertainty in predictions
- May indicate convergence issues

**When Acc_Sample > Acc_Mean:**
- Uncertainty averaging helps performance
- Posterior captures beneficial parameter diversity

## 🎯 Complete Reviewer Response Workflow

### Step 1: Generate Robust Statistical Results

For publication-quality results with multiple train/test splits:

```bash
# Recommended: 5 splits × 3 seeds × 8000 epochs with ELBO tracking
uv run python run_vi_comparison.py --multiple-splits 5 3 8000 --track-elbo

# Quick test: 3 splits × 2 seeds × 1000 epochs  
uv run python run_vi_comparison.py --multiple-splits 3 2 1000 --track-elbo

# Results automatically saved to timestamped directory:
# results/all_datasets_all_methods_with_elbo_YYYYMMDD_HHMMSS/
#   ├── vi_comparison_detailed_results.csv
#   ├── vi_comparison_enhanced_summary.csv
#   ├── vi_comparison_significance_tests.csv
#   ├── vi_comparison_latex_table.txt      # Ready-to-copy LaTeX table
#   ├── elbo_plots/                        # Essential ELBO plots for reviewers
#   │   ├── elbo_method_across_datasets_*.png
#   │   └── horizontal_projection_ablation.png
#   └── experiment_metadata.json
```

### Step 2: Publication Materials (Automatically Generated!)

```bash
# Everything is automatically saved in the timestamped directory:
# results/all_datasets_all_methods_with_elbo_YYYYMMDD_HHMMSS/
#   ├── vi_comparison_latex_table.txt      # Ready-to-copy LaTeX table
#   └── elbo_plots/                        # Essential ELBO plots for reviewers
#       ├── elbo_method_across_datasets_*.png
#       └── horizontal_projection_ablation.png

# Manual table generation (optional):
uv run python convert_results_to_latex.py

# Manual ELBO plots with additional analysis (optional)
uv run python create_elbo_plots.py --all
```

### Step 3: Optional Additional Analysis

If reviewers request more detailed analysis:

```bash
# Add combined ELBO comparison plots
uv run python create_elbo_plots.py --combined

# Add individual method-dataset detailed plots
uv run python create_elbo_plots.py --individual

# Add convergence analysis
uv run python create_elbo_plots.py --convergence

# Generate all possible plots
uv run python create_elbo_plots.py --all
```

## 📁 Results Organization

All experiments automatically save results to timestamped directories:

```
results/
├── all_datasets_all_methods_20250127_162345/     # Multiple splits without ELBO
├── all_datasets_all_methods_with_elbo_20250127_163021/  # With ELBO tracking
├── single_split_legacy_20250127_164512/          # Legacy single split mode
└── bayesian_logistic_synthetic_20250127_165234/  # Individual runs
```

**Benefits:**
- **No overwriting** - Each run gets its own directory
- **Complete reproducibility** - All parameters saved in `experiment_metadata.json`
- **Easy comparison** - Compare different configurations side-by-side
- **Backward compatibility** - Key files also saved to root directory

## 📋 Reviewer Response Materials

After running the complete workflow, you'll have:

### 📊 **Statistical Evidence (Addresses Concern 1)**
- `vi_comparison_enhanced_summary_with_elbo.csv` - Statistical summary with confidence intervals
- `vi_comparison_significance_tests_with_elbo.csv` - Statistical significance testing
- LaTeX table output - Copy-paste ready for paper

### 📈 **ELBO Visualization (Addresses Concern 2)**  
- **Method-across-datasets subplots** - 3 figures showing each method's consistency across all datasets
- **Horizontal projection ablation** - Evidence for QBLR stabilization technique
- **Optional**: Combined comparison plots and detailed convergence analysis

### 🎲 **Posterior Predictions (Addresses Concern 3)**
- **Acc_Mean**: MAP-like performance (posterior mean parameters)
- **Acc_Sample**: Bayesian predictive performance (uncertainty averaging)  
- **Enhanced sampling**: 50 posterior samples (vs original 10)
- **Uncertainty quantification**: Predictive entropy and calibration metrics

## 🚀 Quick Rebuttal Setup

For urgent rebuttal preparation:

```bash
# Complete reviewer response in 1 command:
uv run python run_vi_comparison.py --multiple-splits 3 2 1000 --track-elbo

# Results ready in ~15-30 minutes depending on your machine
# Everything auto-generated: LaTeX table + essential ELBO plots + statistics
# All files saved in timestamped results directory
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
