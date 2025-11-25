import numpy as np
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import PchipInterpolator

def fit_piecewise_polynomial(indices, values):
    """Fits a piecewise cubic polynomial to the data."""
    if len(indices) < 2:
        return None
    try:
        return PchipInterpolator(indices, values)
    except Exception as e:
        print(f"Warning: Could not fit piecewise polynomial: {e}")
        return None

def visualize_stepwise_confidence_2d(df, model_name, benchmark_name, metric, output_file):
    """
    Creates a 2D plot of a specified confidence metric per step, for single-block data.
    """
    metric_name_map = {
        "average": "Average",
        "q1": "Q1 (25th Percentile)",
        "q2": "Median (Q2)",
        "q3": "Q3 (75th Percentile)",
        "minimum_whiskers": "Minimum Whiskers (Q1 - 1.5*IQR)",
    }
    metric_name_for_plot = metric_name_map.get(metric, "Unknown Metric")

    if metric == 'average':
        confidence_per_step = df.groupby('step')['confidence'].mean()
    elif metric == 'q1':
        confidence_per_step = df.groupby('step')['confidence'].quantile(0.25)
    elif metric == 'q2':
        confidence_per_step = df.groupby('step')['confidence'].median()
    elif metric == 'q3':
        confidence_per_step = df.groupby('step')['confidence'].quantile(0.75)
    elif metric == 'minimum_whiskers':
        q1 = df.groupby('step')['confidence'].quantile(0.25)
        q3 = df.groupby('step')['confidence'].quantile(0.75)
        iqr = q3 - q1
        confidence_per_step = q1 - 1.5 * iqr
    else:
        print(f"Error: Unknown metric '{metric}'. Exiting.")
        return
        
    if confidence_per_step.empty:
        print(f"Could not compute {metric_name_for_plot} confidence per step. Exiting.")
        return
        
    step_indices = confidence_per_step.index.values
    confidences = confidence_per_step.values

    # Fit a curve to the confidence data
    fit_function = fit_piecewise_polynomial(step_indices, confidences)

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot original data points
    ax.scatter(step_indices, confidences, color='blue', label=f'Original {metric_name_for_plot} Data', zorder=5)
    
    # Plot fitted curve
    if fit_function:
        x_smooth = np.linspace(step_indices.min(), step_indices.max(), 300)
        y_smooth = fit_function(x_smooth)
        ax.plot(x_smooth, y_smooth, color='red', linestyle='--', label='Piecewise Cubic Fit')
    
    title_fontsize = 18
    label_fontsize = 22
    tick_fontsize = 18
    legend_fontsize = 14

    # ax.set_title(f'{metric_name_for_plot} Stepwise Confidence for {benchmark_name} on {model_name}', fontsize=title_fontsize)
    ax.set_xlabel('Step Index', fontsize=label_fontsize, labelpad=10)
    ax.set_ylabel(f'{metric_name_for_plot} Confidence', fontsize=label_fontsize, labelpad=10)
    # ax.legend(fontsize=legend_fontsize)
    ax.grid(True, which='both', linestyle=':', linewidth=0.5)
    ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)
    
    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])

    plt.savefig(
        output_file,
        bbox_inches='tight',      # trim whitespace
        pad_inches=0.4,          # a hair of padding so labels don't get cut off
        dpi=200                   # optional: higher‐res if you want
    )
    
    # plt.savefig(output_file)
    print(f"\nSaved 2D stepwise confidence plot to {output_file}")
    plt.close(fig)

def visualize_step_block_heatmap(grouped_data, model_name, benchmark_name, metric_name_for_plot, output_file, normalize=False):
    """
    Creates a 2D heatmap of a confidence metric with steps on the x-axis and blocks on the y-axis.
    """
    heatmap_data = grouped_data.unstack(level='step')

    if normalize:
        min_vals = heatmap_data.min(axis=1)
        max_vals = heatmap_data.max(axis=1)
        range_vals = max_vals - min_vals
        range_vals[range_vals == 0] = 1
        heatmap_data = heatmap_data.subtract(min_vals, axis=0).divide(range_vals, axis=0)
        metric_name_for_plot = f"Normalized {metric_name_for_plot}"

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(16, 10))

    im = ax.imshow(heatmap_data.to_numpy(), cmap='viridis', aspect='auto', interpolation='bilinear')

    cbar = fig.colorbar(im)
    cbar.set_label(f'{metric_name_for_plot} Confidence', fontsize=20, labelpad=25)
    cbar.ax.tick_params(labelsize=16)

    title_fontsize = 22
    label_fontsize = 22
    tick_fontsize = 18

    # ax.set_title(f'{metric_name_for_plot} Step-Blockwise Confidence for {benchmark_name} on {model_name}', fontsize=title_fontsize, pad=20)
    ax.set_xlabel('Step Index', fontsize=label_fontsize, labelpad=20)
    ax.set_ylabel('Block Index', fontsize=label_fontsize, labelpad=20)
    ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)
    
    # Y-axis ticks
    block_labels = heatmap_data.index.values
    y_tick_positions = np.arange(len(block_labels))

    if len(block_labels) > 20:
        block_interval = max(1, len(block_labels) // 15)
        y_tick_positions = y_tick_positions[::block_interval]
        block_labels = block_labels[::block_interval]

    ax.set_yticks(y_tick_positions)
    ax.set_yticklabels(block_labels)

    # X-axis ticks
    step_labels = heatmap_data.columns.values
    tick_positions = np.arange(len(step_labels))

    if len(step_labels) > 20:
        step_interval = max(1, len(step_labels) // 15)
        tick_positions = tick_positions[::step_interval]
        step_labels = step_labels[::step_interval]
        
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(step_labels)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    plt.tight_layout(rect=[0.05, 0.15, 0.95, 0.95])

    plt.savefig(
        output_file,
        bbox_inches='tight',
        pad_inches=0.4,
        dpi=200
    )
    
    print(f"\nSaved 2D heatmap plot to {output_file}")
    plt.close(fig)

def visualize_step_block_confidence(npz_file_path, model_name, metric, output_file, normalize=False):
    """
    Loads confidence data and creates a 3D plot of a specified confidence metric
    against step and block indices.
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
                        'block': block_idx,
                        'step': step_idx
                    })
    
    if not processed_data:
        print("No confidence scores were recorded. Exiting.")
        return

    df = pd.DataFrame(processed_data)

    # --- Check for single-block data ---
    num_blocks = df['block'].nunique()
    
    if num_blocks == 1:
        print("Single block detected. Generating 2D stepwise confidence plot.")
        visualize_stepwise_confidence_2d(df, model_name, benchmark_name, metric, output_file)
        return # End execution here

    # --- Metric Calculation (for 3D plot) ---
    print(f"{num_blocks} blocks detected. Generating 2D heatmap plot.")
    metric_name_map = {
        "average": "Average",
        "q1": "Q1 (25th Percentile)",
        "q2": "Median (Q2)",
        "q3": "Q3 (75th Percentile)",
        "minimum_whiskers": "Minimum Whiskers (Q1 - 1.5*IQR)",
    }
    metric_name_for_plot = metric_name_map.get(metric, "Unknown Metric")
    
    if metric == 'average':
        grouped_data = df.groupby(['block', 'step'])['confidence'].mean()
    elif metric == 'q1':
        grouped_data = df.groupby(['block', 'step'])['confidence'].quantile(0.25)
    elif metric == 'q2':
        grouped_data = df.groupby(['block', 'step'])['confidence'].median()
    elif metric == 'q3':
        grouped_data = df.groupby(['block', 'step'])['confidence'].quantile(0.75)
    elif metric == 'minimum_whiskers':
        q1 = df.groupby(['block', 'step'])['confidence'].quantile(0.25)
        q3 = df.groupby(['block', 'step'])['confidence'].quantile(0.75)
        iqr = q3 - q1
        grouped_data = q1 - 1.5 * iqr
    else:
        print(f"Unknown metric: {metric}")
        return

    if grouped_data.empty:
        print("No data to plot.")
        return

    visualize_step_block_heatmap(grouped_data, model_name, benchmark_name, metric_name_for_plot, output_file, normalize)

def main():
    parser = argparse.ArgumentParser(description="Visualize step and block-wise model confidence scores as a 3D plot.")
    parser.add_argument("npz_file_path", type=str, help="Path to the .npz file containing confidence data.")
    parser.add_argument("--model_name", type=str, required=True, help="Name of the model being visualized (for plot title).")
    parser.add_argument("--metric", type=str, default="minimum_whiskers", choices=["average", "q1", "q2", "q3", "minimum_whiskers"], help="Metric to plot on the Z-axis.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the output plot image file.")
    parser.add_argument("--normalize", action="store_true", help="Normalize data per block for better color contrast in heatmaps.")
    args = parser.parse_args()

    visualize_step_block_confidence(args.npz_file_path, args.model_name, args.metric, args.output_file, args.normalize)

if __name__ == "__main__":
    main()