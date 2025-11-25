import os
import subprocess
import re
import argparse
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import textwrap

BENCHMARK_CONFIG = {
    'gsm8k': {
        'script': 'evaluate_gsm8k_osdt.py',
        'name': 'GSM8K'
    },
    'humaneval': {
        'script': 'evaluate_humaneval_osdt.py',
        'name': 'HumanEval'
    },
    'gpqa': {
        'script': 'evaluate_gpqa_main_osdt.py',
        'name': 'GPQA'
    }
}

METRIC_MARKERS = {
    'average': 'o',
    'q1': 's',
    'q2': 'X',
    'q3': 'D',
    'minimum_whiskers': 'v'
}

def run_metric_evaluations(args):
    """
    Runs the evaluation for each combination of hyperparameters across all specified metrics.
    """
    os.makedirs(args.log_dir, exist_ok=True)
    bench_info = BENCHMARK_CONFIG[args.benchmark]
    script_name = bench_info['script']
    
    dynamic_modes_to_test = ['step_block', 'block']

    for dynamic_mode in dynamic_modes_to_test:
        print(f"\n--- Testing Dynamic Mode: {dynamic_mode} ---")
        for metric in args.metrics_to_test:
            print(f"\n--- Starting evaluations for metric: {metric} on {bench_info['name']} (Mode: {dynamic_mode}) ---")
            combinations = []
            for cap in args.caps:
                for epsilon in args.epsilons:
                    combinations.append((cap, epsilon))

            print(f"Found {len(combinations)} combinations for this metric...")
            for cap, epsilon in tqdm(combinations, desc=f"Metric sweep ({metric}, {dynamic_mode})"):
                log_file_name = f"{bench_info['name']}_osdt_bs{args.batch_size}_{dynamic_mode}_threshold_{metric}_cap{cap}_eps{epsilon}_seed5.log"
                log_path = os.path.join(args.log_dir, log_file_name)

                if os.path.exists(log_path) and not args.overwrite_logs:
                    print(f"Log file exists, skipping: {log_file_name}")
                    continue

                command = [
                    'python', script_name,
                    '--batch_size', str(args.batch_size),
                    '--dynamic_mode', dynamic_mode,
                    '--decoding_strategy', 'threshold',
                    '--threshold_metric', metric,
                    '--threshold_cap', str(cap),
                    '--epsilon_ratio', str(epsilon),
                    '--num_runs', '1',
                    '--start_seed', '5',
                    '--log_dir', args.log_dir
                ]
                if args.limit and args.limit > 0:
                    command.extend(['--limit', str(args.limit)])
                
                try:
                    subprocess.run(command, check=True, text=True, capture_output=True)
                except subprocess.CalledProcessError as e:
                    print(f"Error running evaluation for mode={dynamic_mode}, metric={metric}, cap={cap}, eps={epsilon}: {e.stderr}")

def parse_metric_logs(args):
    """
    Parses all metric comparison log files.
    """
    results = []
    log_prefix = BENCHMARK_CONFIG[args.benchmark]['name']
    log_files = [f for f in os.listdir(args.log_dir) if f.endswith('.log') and f.startswith(log_prefix)]

    print(f"\nFound {len(log_files)} log files to parse...")
    for log_file in tqdm(log_files, desc="Parsing logs"):
        with open(os.path.join(args.log_dir, log_file), 'r') as f:
            content = f.read()
            acc_match = re.search(r'(?:Accuracy|Pass Rate \(pass@1\)): ([\d.]+)%', content)
            tps_match = re.search(r'Average Tokens/s: ([\d.]+)', content)
            
            if not (acc_match and tps_match):
                continue
            
            # Correctly capture all parameters from the log filename
            metric_match = re.search(r'threshold_([a-zA-Z0-9_]+?)_cap', log_file)
            mode_match = re.search(r'_(step_block|block)_threshold', log_file)
            cap_match = re.search(r'cap([\d.]+)', log_file)
            eps_match = re.search(r'eps([\d.]+)', log_file)

            if metric_match and cap_match and eps_match and mode_match:
                results.append({
                    'metric': metric_match.group(1),
                    'dynamic_mode': mode_match.group(1),
                    'threshold_cap': float(cap_match.group(1)),
                    'epsilon_ratio': float(eps_match.group(1)),
                    'accuracy': float(acc_match.group(1)),
                    'throughput': float(tps_match.group(1))
                })
    
    return pd.DataFrame(results)

def plot_metric_results(df, args):
    """
    Generates a single plot visualizing the metric comparison sweep.
    """
    os.makedirs(args.output_dir, exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    bench_name = BENCHMARK_CONFIG[args.benchmark]['name']

    fig, ax = plt.subplots(figsize=(20, 10))

    # --- Plot Results (5D Scatter) ---
    if not df.empty:
        # Normalize sizes for better visibility
        min_size = 50
        max_size = 500
        size_range = max_size - min_size
        caps = df['threshold_cap']
        
        if len(caps.unique()) <= 1:
            df['plot_size'] = min_size + size_range / 2
        else:
            df['plot_size'] = min_size + size_range * (caps - caps.min()) / (caps.max() - caps.min())
        
        for metric, marker in METRIC_MARKERS.items():
            metric_df = df[df['metric'] == metric]
            if not metric_df.empty:
                step_block_df = metric_df[metric_df['dynamic_mode'] == 'step_block']
                block_df = metric_df[metric_df['dynamic_mode'] == 'block']
                
                has_labeled = False
                if not step_block_df.empty:
                    ax.scatter(
                        step_block_df['throughput'], step_block_df['accuracy'], 
                        s=step_block_df['plot_size'], c=step_block_df['epsilon_ratio'], cmap='viridis',
                        marker=marker, label=metric, alpha=0.8, edgecolors='black', linewidth=1.0, linestyle='solid'
                    )
                    has_labeled = True
                
                if not block_df.empty:
                    ax.scatter(
                        block_df['throughput'], block_df['accuracy'],
                        s=block_df['plot_size'], c=block_df['epsilon_ratio'], cmap='viridis',
                        marker=marker, label=metric if not has_labeled else None, alpha=0.8,
                        edgecolors='black', linewidth=1.0, linestyle='dashed'
                    )

    # --- Legends and Colorbar ---
    # Colorbar for Epsilon
    cbar_mappable = plt.cm.ScalarMappable(cmap='viridis')
    cbar_mappable.set_array(df['epsilon_ratio'])
    cbar = fig.colorbar(cbar_mappable, ax=ax)
    cbar.set_label('Epsilon Ratio', fontsize=12)

    # Legend for Marker Shapes (Metrics)
    legend1 = ax.legend(title='Threshold Metric', loc='upper left', ncol=3, labelspacing=1.0)
    ax.add_artist(legend1)

    # Legend for Dynamic Mode (edge style)
    from matplotlib.lines import Line2D
    mode_legend_elements = [
        Line2D([], [], color='black', linestyle='solid', label='step_block'),
        Line2D([], [], color='black', linestyle='dashed', label='block')
    ]
    legend2 = ax.legend(handles=mode_legend_elements, title='Dynamic Mode', loc='upper right')
    ax.add_artist(legend2)

    # Legend for Marker Sizes (Caps)
    legend_elements = []
    unique_caps = sorted(df['threshold_cap'].unique()) if not df.empty else []
    for cap_val in unique_caps:
        if len(unique_caps) <= 1:
            size = min_size + size_range / 2
        else:
            size = min_size + size_range * (cap_val - min(unique_caps)) / (max(unique_caps) - min(unique_caps))
        legend_elements.append(plt.scatter([], [], s=size, c='gray', label=f'Cap = {cap_val}'))
    
    ax.legend(handles=legend_elements, title='Threshold Cap', loc='lower left', ncol=3, labelspacing=1.0)

    # --- Final Plot Configuration ---
    ax.set_xlabel('Throughput (Tokens/s)', fontsize=16, labelpad=15)
    ax.set_ylabel('Accuracy (%)', fontsize=16, labelpad=15)
    ax.grid(True, which='both', linestyle='--')
    
    plot_path = os.path.join(args.output_dir, f'metric_comparison_sweep_{args.benchmark}.png')
    plt.savefig(plot_path, bbox_inches='tight', dpi=200)
    plt.close(fig)
    print(f"Saved metric comparison plot: {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Run a sweep across different threshold metrics for OSDT.")
    
    # --- General Settings ---
    parser.add_argument("--benchmark", type=str, required=True, choices=['gsm8k', 'humaneval', 'gpqa'], help="The benchmark to run the sweep on.")
    base_dir = os.path.join(os.path.dirname(__file__), 'metric_comparisons')
    parser.add_argument("--log_dir", type=str, default=None, help="Directory to save evaluation log files. Defaults to 'metric_comparisons/{benchmark}_logs'.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save the output plots. Defaults to 'metric_comparisons/{benchmark}_plots'.")
    parser.add_argument("--limit", type=int, default=100, help="Number of problems to run on for each evaluation.")
    parser.add_argument("--skip_evals", action="store_true", help="Skip running evaluations and proceed to plotting.")
    parser.add_argument("--overwrite_logs", action="store_true", help="Overwrite existing log files.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for HumanEval evaluations.")
    parser.add_argument("--dynamic_mode", type=str, default='block', help="Dynamic mode for HumanEval evaluations.")
    
    # --- Sweep Settings ---
    parser.add_argument("--metrics_to_test", type=str, nargs='+', default=['average', 'q1', 'q2', 'q3', 'minimum_whiskers'], help="Which threshold metrics to run evaluations for.")
    parser.add_argument("--caps", type=float, nargs='+', default=[0.75, 0.8, 0.85, 0.9, 0.95], help="List of threshold_cap values to test.")
    parser.add_argument("--epsilons", type=float, nargs='+', default=[0.01, 0.05, 0.1, 0.15, 0.20], help="List of epsilon_ratio values to test.")
    
    args = parser.parse_args()

    # Set default log/output directories based on benchmark
    if args.log_dir is None:
        args.log_dir = os.path.join(base_dir, f"{args.benchmark}_logs")
    if args.output_dir is None:
        args.output_dir = os.path.join(base_dir, f"{args.benchmark}_plots")

    if not args.skip_evals:
        run_metric_evaluations(args)
    
    results_df = parse_metric_logs(args)
    
    if results_df.empty:
        print("\nParsing did not yield any results. Please check the log directory and file contents.")
        return
    
    print("\n--- Parsed Results ---")
    print(results_df.to_string())
    print("----------------------\n")
    
    plot_metric_results(results_df, args)

if __name__ == "__main__":
    main() 