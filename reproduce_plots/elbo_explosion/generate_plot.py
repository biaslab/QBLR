import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# Publication-quality settings
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman', 'Times New Roman'],
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'text.usetex': False,  # Set to True if you have LaTeX installed
})

def load_elbo_data(csv_path):
    """Load ELBO data from a CSV file."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    return df

def plot_elbos_side_by_side(csv_path1, csv_path2, output_path, 
                           title1="With Horizontal Space Projection", 
                           title2="Without Horizontal Space Projection",
                           figsize=(12, 5), smooth=False, window_size=5):
    """
    Create a side-by-side plot of two ELBO curves.
    
    Args:
        csv_path1: Path to first CSV file containing ELBO data
        csv_path2: Path to second CSV file containing ELBO data
        output_path: Path to save the output plot
        title1: Title for the first subplot
        title2: Title for the second subplot
        figsize: Figure size (width, height) in inches
        smooth: Whether to apply smoothing to the ELBO values
        window_size: Window size for smoothing if smooth=True
    """
    # Load data
    try:
        df1 = load_elbo_data(csv_path1)
        df2 = load_elbo_data(csv_path2)
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Create figure with two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    
    # Optional smoothing
    if smooth:
        elbo1 = df1['elbo'].rolling(window=window_size, center=True).mean().fillna(df1['elbo'])
        elbo2 = df2['elbo'].rolling(window=window_size, center=True).mean().fillna(df2['elbo'])
    else:
        elbo1 = df1['elbo']
        elbo2 = df2['elbo']
    
    # Plot ELBO values without markers (just lines for high resolution)
    ax1.plot(df1['epoch'], elbo1, linewidth=1.5, color='#1f77b4')
    ax2.plot(df2['epoch'], elbo2, linewidth=1.5, color='#d62728')  # Different color for contrast
    
    # Add titles and labels
    ax1.set_title(title1)
    ax2.set_title(title2)
    
    ax1.set_xlabel("Epoch")
    ax2.set_xlabel("Epoch")
    
    ax1.set_ylabel("ELBO")
    # ax2.set_ylabel("ELBO")  # Not needed since y-axis is shared
    
    # Add grids
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # Ensure x-axis ticks are integers
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    # Add tight layout and super title
    plt.suptitle("Comparison of ELBO Convergence", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust for the super title
    
    # Save the plot in both PNG and PDF formats
    plt.savefig(f"{output_path}.png", bbox_inches='tight')
    plt.savefig(f"{output_path}.pdf", format='pdf', bbox_inches='tight')
    
    print(f"Plot saved to {output_path}.png and {output_path}.pdf")

def plot_for_paper(csv_with_projection, csv_without_projection, output_dir="."):
    """
    Generate publication-quality plots for the paper.
    
    Args:
        csv_with_projection: Path to CSV file with horizontal space projection
        csv_without_projection: Path to CSV file without horizontal space projection
        output_dir: Directory to save output plots
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate side-by-side plot with default settings
    plot_elbos_side_by_side(
        csv_with_projection,
        csv_without_projection,
        os.path.join(output_dir, "elbo_comparison")
    )
    
    # Generate side-by-side plot with smoothing
    plot_elbos_side_by_side(
        csv_with_projection,
        csv_without_projection,
        os.path.join(output_dir, "elbo_comparison_smoothed"),
        smooth=True,
        window_size=5
    )
    
    # Generate zoomed-in plot focusing on convergence
    try:
        df1 = load_elbo_data(csv_with_projection)
        df2 = load_elbo_data(csv_without_projection)
        
        # Create a figure for zoomed-in comparison
        plt.figure(figsize=(10, 6))
        
        # Plot both curves on the same plot
        plt.plot(df1['epoch'], df1['elbo'], linewidth=1.5, color='#1f77b4', 
                 label="With Horizontal Space Projection")
        plt.plot(df2['epoch'], df2['elbo'], linewidth=1.5, color='#d62728', 
                 label="Without Horizontal Space Projection")
        
        # Add features
        plt.xlabel("Epoch")
        plt.ylabel("ELBO")
        plt.title("ELBO Convergence Comparison")
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.legend()
        
        # Tight layout
        plt.tight_layout()
        
        # Save
        convergence_path = os.path.join(output_dir, "elbo_convergence")
        plt.savefig(f"{convergence_path}.png", bbox_inches='tight')
        plt.savefig(f"{convergence_path}.pdf", format='pdf', bbox_inches='tight')
        
        print(f"Convergence plot saved to {convergence_path}.png and {convergence_path}.pdf")
        plt.close()
        
    except Exception as e:
        print(f"Error generating convergence plot: {e}")

if __name__ == "__main__":
    # Example usage - replace with your actual file paths
    csv_with_projection = "reproduce_plots/elbo_explosion/data/elbo_data_skip_horizontal.csv" 
    csv_without_projection = "reproduce_plots/elbo_explosion/data/elbo_horizontal.csv"
    
    # Simple side-by-side plot
    output_path = "reproduce_plots/elbo_explosion/plots/elbo_comparison"
    plot_elbos_side_by_side(csv_with_projection, csv_without_projection, output_path)