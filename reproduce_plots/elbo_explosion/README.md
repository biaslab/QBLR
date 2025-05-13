# ELBO Explosion Visualization

This directory contains scripts for generating high-resolution, publication-quality plots comparing ELBO convergence with and without horizontal space projection.

## DATA

The data for the plots is stored in the `data` directory.

It can be recreated by running the `bayesian_logistic_nw.py` script with the `skip_horizontal` and `horizontal` flags.

```bash
python bayesian_logistic_nw.py --dataset breast_cancer --epochs 8000 --batch_size 50 --beta 1.5e-4
python bayesian_logistic_nw.py --dataset breast_cancer --epochs 8000 --batch_size 50 --beta 1.5e-4 --skip_horizontal_space_projection           
```

## Files

- `generate_plot.py`: Creates basic side-by-side plots from CSV data
- `combine_plots.py`: Creates more complex multi-panel figures for paper presentation
- `with_projection.csv`: Place your ELBO data from experiments with horizontal space projection here
- `without_projection.csv`: Place your ELBO data from experiments without horizontal space projection here

## CSV Format

Both CSV files should follow this format:

```
epoch,elbo[,test_accuracy]
0,-123.45[,0.75]
10,-100.32[,0.78]
...
```

Where:
- `epoch`: Training epoch number
- `elbo`: ELBO value at that epoch
- `test_accuracy`: (Optional) Test accuracy at that epoch

## Usage

1. Copy your experiment output CSV files to this directory with these names:
   - `with_projection.csv`: For runs WITH horizontal space projection
   - `without_projection.csv`: For runs WITHOUT horizontal space projection

2. Generate basic side-by-side plots:
   ```
   python generate_plot.py
   ```

3. Generate paper-quality plots with multiple panels:
   ```
   python combine_plots.py
   ```

## Plot Types

### Basic Plots (from `generate_plot.py`)

- `elbo_comparison.png/pdf`: Simple side-by-side comparison
- `elbo_comparison_smoothed.png/pdf`: Smoothed version of the comparison
- `elbo_convergence.png/pdf`: Both curves on the same plot

### Paper Figures (from `combine_plots.py`)

- `paper_figure.png/pdf`: Comprehensive 2x2 grid with:
  - Overview plot of both curves
  - Detailed view of "with projection" ELBO
  - Detailed view of "without projection" ELBO
  - Convergence rate comparison

- `simplified_figure.png/pdf`: Clean side-by-side comparison optimized for paper presentation

## Customization

If you need to customize the plots, you can edit the scripts or import their functions in your own code:

```python
from generate_plot import plot_elbos_side_by_side
from combine_plots import create_paper_figure

# Use with your own parameters
plot_elbos_side_by_side("path/to/data1.csv", "path/to/data2.csv", 
                        "custom_output", 
                        title1="My Custom Title 1",
                        title2="My Custom Title 2")
```

All plots are saved in both PNG (bitmap) and PDF (vector) formats for maximum flexibility in publication. 
