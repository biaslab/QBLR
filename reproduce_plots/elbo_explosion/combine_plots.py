import os

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, ScalarFormatter

# Publication-quality settings
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "Times New Roman"],
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "text.usetex": False,  # Set to True if you have LaTeX installed
    }
)


def load_elbo_data(csv_path):
    """Load ELBO data from a CSV file."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    return df


def create_paper_figure(csv_with_projection, csv_without_projection, output_path="paper_figure"):
    """
    Create a comprehensive figure for the paper showing ELBO convergence behavior.

    Args:
        csv_with_projection: Path to CSV with horizontal space projection
        csv_without_projection: Path to CSV without horizontal space projection
        output_path: Base path to save the output figure
    """
    # Load data
    try:
        df_with = load_elbo_data(csv_with_projection)
        df_without = load_elbo_data(csv_without_projection)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Create figure with a 2x2 grid layout
    fig = plt.figure(figsize=(12, 10))

    # Use GridSpec for more control over layout
    gs = gridspec.GridSpec(
        2, 2, figure=fig, height_ratios=[1, 1], width_ratios=[1, 1], hspace=0.3, wspace=0.3
    )

    # 1. Overview plot (both curves together) - top left
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(
        df_with["epoch"], df_with["elbo"], linewidth=1.5, color="#1f77b4", label="With Projection"
    )
    ax1.plot(
        df_without["epoch"],
        df_without["elbo"],
        linewidth=1.5,
        color="#d62728",
        label="Without Projection",
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("ELBO")
    ax1.set_title("ELBO Convergence Comparison")
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.legend()

    # 2. Detail view of "With Projection" - top right
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df_with["epoch"], df_with["elbo"], linewidth=1.5, color="#1f77b4")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("ELBO")
    ax2.set_title("With Horizontal Space Projection")
    ax2.grid(True, alpha=0.3, linestyle="--")

    # Use scientific notation for y-axis
    ax2.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    # 3. Detail view of "Without Projection" - bottom left
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df_without["epoch"], df_without["elbo"], linewidth=1.5, color="#d62728")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("ELBO")
    ax3.set_title("Without Horizontal Space Projection")
    ax3.grid(True, alpha=0.3, linestyle="--")

    # Use scientific notation for y-axis
    ax3.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax3.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    # 4. Convergence rate comparison (smoothed derivatives) - bottom right
    ax4 = fig.add_subplot(gs[1, 1])

    # Calculate smoothed derivatives (rate of change of ELBO)
    window_size = 5
    df_with["smooth_elbo"] = (
        df_with["elbo"].rolling(window=window_size, center=True).mean().fillna(df_with["elbo"])
    )
    df_without["smooth_elbo"] = (
        df_without["elbo"]
        .rolling(window=window_size, center=True)
        .mean()
        .fillna(df_without["elbo"])
    )

    # Calculate rate of change (simple difference)
    df_with["delta"] = df_with["smooth_elbo"].diff() / df_with["epoch"].diff()
    df_without["delta"] = df_without["smooth_elbo"].diff() / df_without["epoch"].diff()

    # Plot derivatives (drop first row which has NaN due to diff)
    ax4.plot(
        df_with["epoch"][1:],
        df_with["delta"][1:],
        linewidth=1.5,
        color="#1f77b4",
        label="With Projection",
    )
    ax4.plot(
        df_without["epoch"][1:],
        df_without["delta"][1:],
        linewidth=1.5,
        color="#d62728",
        label="Without Projection",
    )

    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("ELBO Change Rate")
    ax4.set_title("Convergence Rate Comparison")
    ax4.grid(True, alpha=0.3, linestyle="--")
    ax4.legend()

    # Set overall title
    plt.suptitle(
        "ELBO Convergence Analysis with and without Horizontal Space Projection", fontsize=16
    )

    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Make room for suptitle

    # Save the figure in both PNG and PDF formats
    plt.savefig(f"{output_path}.png", bbox_inches="tight")
    plt.savefig(f"{output_path}.pdf", format="pdf", bbox_inches="tight")

    print(f"Paper figure saved to {output_path}.png and {output_path}.pdf")


def create_simplified_figure(
    csv_with_projection, csv_without_projection, output_path="simplified_figure"
):
    """
    Create a simplified side-by-side comparison of ELBO values,
    optimized for publication with no markers for maximum clarity.

    Args:
        csv_with_projection: Path to CSV with horizontal space projection
        csv_without_projection: Path to CSV without horizontal space projection
        output_path: Base path to save the output figure
    """
    try:
        df_with = load_elbo_data(csv_with_projection)
        df_without = load_elbo_data(csv_without_projection)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Create a 1x2 figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey="row")

    # Plot data with thicker lines and no markers
    ax1.plot(df_with["epoch"], df_with["elbo"], linewidth=2.0, color="#1f77b4")
    ax2.plot(df_without["epoch"], df_without["elbo"], linewidth=2.0, color="#d62728")

    # Style the plots
    ax1.set_title("With Horizontal Space Projection")
    ax2.set_title("Without Horizontal Space Projection")

    ax1.set_xlabel("Epoch")
    ax2.set_xlabel("Epoch")

    ax1.set_ylabel("ELBO")

    # Add grid lines
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax2.grid(True, alpha=0.3, linestyle="--")

    # Ensure y-axis has scientific notation
    for ax in [ax1, ax2]:
        ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    # Add super title
    plt.suptitle("Comparison of ELBO Values", fontsize=16)

    # Tight layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save the plots in high resolution
    plt.savefig(f"{output_path}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{output_path}.pdf", format="pdf", bbox_inches="tight")

    print(f"Simplified figure saved to {output_path}.png and {output_path}.pdf")


if __name__ == "__main__":
    # Example usage - replace with your actual file paths
    csv_with_projection = "with_projection.csv"
    csv_without_projection = "without_projection.csv"

    # Generate both figures
    create_paper_figure(csv_with_projection, csv_without_projection, "paper_figure")
    create_simplified_figure(csv_with_projection, csv_without_projection, "simplified_figure")

    print("\nTo use this script with your own CSV files:")
    print("python combine_plots.py")
    print("\nEdit the script to specify your CSV file paths.")
