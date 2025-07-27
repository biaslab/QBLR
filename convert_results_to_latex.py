#!/usr/bin/env python3
"""
Convert enhanced VI comparison results to LaTeX table format.
"""
import pandas as pd
import re

def parse_mean_std(value_str):
    """Parse 'mean ± std' format and return (mean, std)"""
    # Handle format like "0.702 ± 0.008"
    match = re.match(r'([\d.]+)\s*±\s*([\d.]+)', str(value_str))
    if match:
        return float(match.group(1)), float(match.group(2))
    else:
        # Fallback: try to parse just the number
        try:
            return float(value_str), 0.0
        except:
            return 0.0, 0.0

def create_latex_table(results, table_title, metric_description):
    """Create a single LaTeX table from results"""
    # Method mapping from your paper
    method_mapping = {
        'bbvi': 'BBVI-NS',
        'natgrad_studentt': 'NG-LIN', 
        'natgrad_nw': 'NG-Ours'
    }
    
    # Dataset mapping and ordering
    dataset_mapping = {
        'breast_cancer': 'Breast cancer',
        'diabetes': 'Diabetes', 
        'sonar': 'Sonar',
        'spambase': 'Spambase'
    }
    
    # Target column order from your table
    target_datasets = ['breast_cancer', 'diabetes', 'sonar', 'spambase']
    target_methods = ['bbvi', 'natgrad_studentt', 'natgrad_nw']
    
    print(f"\n% {table_title}")
    print("\\begin{table}[!ht]")
    print("    \\centering")
    print("    \\begin{tabular}{lllll}")
    print("\\toprule")
    
    # Header row
    header = "dataset & " + " & ".join([dataset_mapping[d] for d in target_datasets]) + " \\\\"
    print(header)
    print("method &  &  &  &  \\\\")
    print("\\midrule")
    
    # Data rows
    for method in target_methods:
        method_name = method_mapping[method]
        row_data = [method_name]
        
        for dataset in target_datasets:
            if method in results and dataset in results[method]:
                mean_acc, std_acc = results[method][dataset]
                # Format as in your table: 0.9649 $\pm$ 0.0172
                formatted = f"{mean_acc:.4f} $\\pm$ {std_acc:.4f}"
                row_data.append(formatted)
            else:
                row_data.append("N/A")
        
        row_str = " & ".join(row_data) + " \\\\"
        print(f" {row_str}")
    
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")

def convert_to_combined_latex_table(csv_file="vi_comparison_enhanced_summary.csv"):
    """Convert to a single table showing both metrics side by side"""
    
    # Read the enhanced summary
    df = pd.read_csv(csv_file)
    
    # Method mapping from your paper
    method_mapping = {
        'bbvi': 'BBVI-NS',
        'natgrad_studentt': 'NG-LIN', 
        'natgrad_nw': 'NG-Ours'
    }
    
    # Dataset mapping and ordering
    dataset_mapping = {
        'breast_cancer': 'Breast cancer',
        'diabetes': 'Diabetes', 
        'sonar': 'Sonar',
        'spambase': 'Spambase'
    }
    
    # Target column order from your table
    target_datasets = ['breast_cancer', 'diabetes', 'sonar', 'spambase']
    target_methods = ['bbvi', 'natgrad_studentt', 'natgrad_nw']
    
    # Create result matrices for both metrics
    results = {}
    
    for _, row in df.iterrows():
        dataset = row['Dataset']
        method = row['Method']
        
        if dataset in target_datasets and method in target_methods:
            # Parse both metrics
            acc_mean_str = row['Acc_Mean']
            mean_acc_mean, std_acc_mean = parse_mean_std(acc_mean_str)
            
            acc_sample_str = row['Acc_Sample']
            mean_acc_sample, std_acc_sample = parse_mean_std(acc_sample_str)
            
            if method not in results:
                results[method] = {}
            results[method][dataset] = {
                'mean': (mean_acc_mean, std_acc_mean),
                'sample': (mean_acc_sample, std_acc_sample)
            }
    
    print("\\begin{table}[!ht]")
    print("    \\centering")
    print("    \\begin{tabular}{llllll}")
    print("\\toprule")
    
    # Header row with metric indicators
    header = "Method & Metric & " + " & ".join([dataset_mapping[d] for d in target_datasets]) + " \\\\"
    print(header)
    print("\\midrule")
    
    # Data rows - each method gets two rows (one for each metric)
    for method in target_methods:
        method_name = method_mapping[method]
        
        # Row 1: Acc_Mean
        row_data_mean = [f"\\multirow{{2}}{{*}}{{{method_name}}}", "Mean"]
        for dataset in target_datasets:
            if method in results and dataset in results[method]:
                mean_acc, std_acc = results[method][dataset]['mean']
                formatted = f"{mean_acc:.4f} $\\pm$ {std_acc:.4f}"
                row_data_mean.append(formatted)
            else:
                row_data_mean.append("N/A")
        row_str_mean = " & ".join(row_data_mean) + " \\\\"
        print(f" {row_str_mean}")
        
        # Row 2: Acc_Sample  
        row_data_sample = ["", "Sample"]
        for dataset in target_datasets:
            if method in results and dataset in results[method]:
                mean_acc, std_acc = results[method][dataset]['sample']
                formatted = f"{mean_acc:.4f} $\\pm$ {std_acc:.4f}"
                row_data_sample.append(formatted)
            else:
                row_data_sample.append("N/A")
        row_str_sample = " & ".join(row_data_sample) + " \\\\"
        print(f" {row_str_sample}")
        
        # Add spacing between methods
        if method != target_methods[-1]:  # Don't add after last method
            print(" \\midrule")
    
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")

def convert_to_latex_tables(csv_file="vi_comparison_enhanced_summary.csv"):
    """Convert CSV results to LaTeX table format showing both metrics"""
    
    # Read the enhanced summary
    df = pd.read_csv(csv_file)
    
    # Target column order from your table
    target_datasets = ['breast_cancer', 'diabetes', 'sonar', 'spambase']
    target_methods = ['bbvi', 'natgrad_studentt', 'natgrad_nw']
    
    # Create result matrices for both metrics
    acc_mean_results = {}
    acc_sample_results = {}
    
    for _, row in df.iterrows():
        dataset = row['Dataset']
        method = row['Method']
        
        if dataset in target_datasets and method in target_methods:
            # Parse Acc_Mean (posterior mean accuracy)
            acc_mean_str = row['Acc_Mean']
            mean_acc_mean, std_acc_mean = parse_mean_std(acc_mean_str)
            
            # Parse Acc_Sample (posterior sample accuracy)
            acc_sample_str = row['Acc_Sample']
            mean_acc_sample, std_acc_sample = parse_mean_std(acc_sample_str)
            
            # Store Acc_Mean results
            if method not in acc_mean_results:
                acc_mean_results[method] = {}
            acc_mean_results[method][dataset] = (mean_acc_mean, std_acc_mean)
            
            # Store Acc_Sample results  
            if method not in acc_sample_results:
                acc_sample_results[method] = {}
            acc_sample_results[method][dataset] = (mean_acc_sample, std_acc_sample)
    
    # Print comparison of what each metric means
    print("="*80)
    print("METRICS EXPLANATION:")
    print("="*80)
    print("Acc_Mean:   MAP-like performance using posterior mean parameters")
    print("Acc_Sample: Bayesian predictive performance averaging over uncertainty")
    print("="*80)
    
    # Generate both tables
    create_latex_table(acc_mean_results, 
                      "Table 1: MAP-like Performance (Acc_Mean)", 
                      "Accuracy using posterior mean parameters")
    
    create_latex_table(acc_sample_results,
                      "Table 2: Bayesian Predictive Performance (Acc_Sample)", 
                      "Accuracy averaged over posterior samples")
    
    print("\n" + "="*80)
    print("INSIGHTS FROM BOTH METRICS:")
    print("="*80)
    print("• Both metrics provide complementary information")
    print("• Acc_Mean shows point estimation quality")
    print("• Acc_Sample shows uncertainty-aware prediction")
    print("• Gap between them indicates posterior calibration")
    print("="*80)

def main():
    """Main function"""
    print("Converting enhanced CSV results to LaTeX table format...")
    
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--separate":
        print("\nGenerating separate tables for each metric...")
        print("="*80)
        print("BOTH METRICS ARE IMPORTANT:")
        print("="*80)
        print("• Acc_Mean:   MAP-like performance (point estimation)")
        print("• Acc_Sample: Bayesian predictive performance (uncertainty-aware)")
        print("• Together they show the complete picture of method performance")
        print("="*80)
        convert_to_latex_tables()
    else:
        print("\nGenerating combined table with both metrics...")
        print("="*80)
        print("BOTH METRICS ARE IMPORTANT:")
        print("="*80)
        print("• Mean:   MAP-like performance (posterior mean parameters)")
        print("• Sample: Bayesian predictive performance (uncertainty averaging)")
        print("• The gap between them reveals posterior calibration quality")
        print("="*80)
        convert_to_combined_latex_table()
    
    print(f"\n✅ LaTeX table generated successfully!")
    print("Both metrics together provide the complete performance picture.")

if __name__ == "__main__":
    main() 