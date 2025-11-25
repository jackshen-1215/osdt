import numpy as np
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

def fit_piecewise_polynomial(indices, values):
    """Fits a piecewise cubic polynomial to the data."""
    if len(indices) < 2:
        print("Warning: Not enough data points to fit a curve.")
        return None
    try:
        interp_func = PchipInterpolator(indices, values)
        return interp_func
    except Exception as e:
        print(f"Could not fit piecewise polynomial: {e}")
        return None

def visualize_block_confidence(npz_file_path, model_name, metric, output_file):
    """
    Loads confidence data and creates a plot of a specified confidence metric per block
    with a piecewise cubic fit.
    """
    if not os.path.exists(npz_file_path):
        print(f"Error: File not found at {npz_file_path}")
        return

    try:
        data = np.load(npz_file_path, allow_pickle=True)
    except Exception as e:
        print(f"Error loading .npz file: {e}")
        return

    all_problems_data = data.get('all_problems_block_confidences')
    if all_problems_data is None:
        print("Error: The .npz file must contain 'all_problems_block_confidences'.")
        return
    if len(all_problems_data) == 0:
        print("The loaded confidence data is empty. Nothing to analyze.")
        return

    base_filename = os.path.splitext(os.path.basename(npz_file_path))[0]
    try:
        benchmark_name = base_filename.split('_seed')[0]
        if 'GPQA-main' in benchmark_name:
            benchmark_name = 'GPQA'
    except IndexError:
        benchmark_name = "Unknown Benchmark"

    processed_data = []
    for problem_idx, problem_blocks in enumerate(all_problems_data):
        for block_idx, block_steps in enumerate(problem_blocks):
            for step_idx, step_confs in enumerate(block_steps):
                for conf in step_confs:
                    processed_data.append({
                        'confidence': conf,
                        'problem': problem_idx,
                        'block': block_idx,
                    })
    
    if not processed_data:
        print("No confidence scores were recorded. Exiting.")
        return

    df = pd.DataFrame(processed_data)
    
    # Calculate chosen metric per block
    metric_name_map = {
        "average": "Average",
        "q1": "Q1 (25th Percentile)",
        "q2": "Median",
        "q3": "Q3 (75th Percentile)",
        "minimum_whiskers": "Minimum Whiskers (Q1 - 1.5*IQR)"
    }
    metric_name_for_plot = metric_name_map.get(metric, "Unknown Metric")

    if metric == 'average':
        confidence_per_block = df.groupby('block')['confidence'].mean()
    elif metric == 'q1':
        confidence_per_block = df.groupby('block')['confidence'].quantile(0.25)
    elif metric == 'q2':
        confidence_per_block = df.groupby('block')['confidence'].median()
    elif metric == 'q3':
        confidence_per_block = df.groupby('block')['confidence'].quantile(0.75)
    elif metric == 'minimum_whiskers':
        q1 = df.groupby('block')['confidence'].quantile(0.25)
        q3 = df.groupby('block')['confidence'].quantile(0.75)
        iqr = q3 - q1
        confidence_per_block = q1 - 1.5 * iqr
    else:
        # This case should not be reached due to argparse `choices`
        print(f"Error: Unknown metric '{metric}'. Exiting.")
        return
        
    if confidence_per_block.empty:
        print(f"Could not compute {metric_name_for_plot} confidence per block. Exiting.")
        return
        
    block_indices = confidence_per_block.index.values
    confidences = confidence_per_block.values

    # Fit a curve to the confidence data
    fit_function = fit_piecewise_polynomial(block_indices, confidences)

    plt.style.use('seaborn-v0_8-whitegrid')
    # Make figure more compact and suitable for papers
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot original data points
    ax.scatter(block_indices, confidences, color='blue', label=f'Original {metric_name_for_plot} Data', zorder=5)
    
    # Plot fitted curve
    if fit_function:
        x_smooth = np.linspace(block_indices.min(), block_indices.max(), 300)
        y_smooth = fit_function(x_smooth)
        ax.plot(x_smooth, y_smooth, color='red', linestyle='--', label='Piecewise Cubic Fit')
    
    # Increase font sizes for readability in papers
    title_fontsize = 16
    label_fontsize = 16
    legend_fontsize = 12
    tick_fontsize = 14

    # ax.set_title(f'{metric_name_for_plot} blockwise confidence for {benchmark_name} on {model_name}', fontsize=title_fontsize)
    ax.set_xlabel('Block Index', fontsize=label_fontsize, labelpad=10)
    ax.set_ylabel(f'{metric_name_for_plot} Confidence', fontsize=label_fontsize, labelpad=10)
    # ax.legend(fontsize=legend_fontsize)
    ax.grid(True, which='both', linestyle=':', linewidth=0.5)
    ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)
    
    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    
    plt.savefig(
        output_file,
        bbox_inches='tight',      # trim whitespace
        pad_inches=0.02,          # a hair of padding so labels don’t get cut off
        dpi=200                   # optional: higher‐res if you want
    )
    
    # plt.savefig(output_file)
    print(f"\nSaved block confidence plot to {output_file}")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Visualize block-wise model confidence scores from an NPZ file.")
    parser.add_argument("npz_file_path", type=str, help="Path to the .npz file containing confidence data.")
    parser.add_argument("--model_name", type=str, required=True, help="Name of the model being visualized (for plot title).")
    parser.add_argument("--metric", type=str, default="minimum_whiskers", choices=["average", "q1", "q2", "q3", "minimum_whiskers"], help="Metric to plot: 'average', 'q1' (25th percentile), 'q2' (median), 'q3' (75th percentile), or 'minimum_whiskers' (q1 - 1.5 * IQR).")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the output plot image file.")
    args = parser.parse_args()
    
    visualize_block_confidence(args.npz_file_path, args.model_name, args.metric, args.output_file)

if __name__ == "__main__":
    main()