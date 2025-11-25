import numpy as np
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

def create_blockwise_similarity_plot(df, benchmark_name, model_name, output_file):
    """
    Creates a 2D heatmap of average blockwise confidence similarity between all pairs of questions.
    """
    print("Generating blockwise similarity plot...")
    
    block_means = df.groupby(['problem', 'block'])['confidence'].mean()
    problem_block_matrix = block_means.unstack(level='block').fillna(0)
    similarity_matrix = cosine_similarity(problem_block_matrix)
    
    num_problems = len(similarity_matrix)
    tick_interval = max(1, num_problems // 20) # Show ~20 ticks

    # --- 2D Heatmap Visualization ---
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        similarity_matrix,
        ax=ax,
        cmap='viridis',
        square=True,
        xticklabels=tick_interval,
        yticklabels=tick_interval
    )
    
    # Add padding to colorbar label and invert y-axis
    ax.collections[0].colorbar.set_label('Cosine Similarity', fontsize=14, labelpad=15)
    ax.invert_yaxis()

    title_fontsize = 20
    label_fontsize = 14

    # ax.set_title(f"Average blockwise confidence similarity by question in {benchmark_name}", fontsize=title_fontsize, pad=20)
    ax.set_xlabel('Question Index (i)', fontsize=label_fontsize, labelpad=10)
    ax.set_ylabel('Question Index (j)', fontsize=label_fontsize, labelpad=10)
    
    plt.tight_layout()
    plt.savefig(output_file)
    print(f"Saved blockwise similarity plot to {output_file}")
    plt.close(fig)

def create_step_blockwise_similarity_plot(df, benchmark_name, model_name, output_file):
    """
    Creates a 2D heatmap of average step-blockwise confidence similarity between all pairs of questions.
    """
    print("Generating step-blockwise similarity plot...")

    step_block_means = df.groupby(['problem', 'block', 'step'])['confidence'].mean()
    problem_step_block_matrix = step_block_means.unstack(level=['block', 'step']).fillna(0)
    similarity_matrix = cosine_similarity(problem_step_block_matrix)

    num_problems = len(similarity_matrix)
    tick_interval = max(1, num_problems // 20)

    # --- 2D Heatmap Visualization ---
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        similarity_matrix,
        ax=ax,
        cmap='viridis',
        square=True,
        xticklabels=tick_interval,
        yticklabels=tick_interval
    )

    ax.collections[0].colorbar.set_label('Cosine Similarity', fontsize=14, labelpad=15)
    ax.invert_yaxis()

    title_fontsize = 20
    label_fontsize = 14

    # title_text = f"Average step-blockwise confidence similarity by question in {benchmark_name}"

    # ax.set_title(title_text, fontsize=title_fontsize, pad=20)
    ax.set_xlabel('Question Index (i)', fontsize=label_fontsize, labelpad=10)
    ax.set_ylabel('Question Index (j)', fontsize=label_fontsize, labelpad=10)

    plt.tight_layout()
    plt.savefig(output_file)
    print(f"Saved step-blockwise similarity plot to {output_file}")
    plt.close(fig)

def create_stepwise_similarity_plot(df, benchmark_name, model_name, output_file):
    """
    Creates a 2D heatmap of average stepwise confidence similarity between all pairs of questions.
    This is for models that have only a single block of generation.
    """
    print("Generating stepwise similarity plot...")

    # Group by problem and step only, as there's only one block
    step_means = df.groupby(['problem', 'step'])['confidence'].mean()
    problem_step_matrix = step_means.unstack(level='step').fillna(0)
    similarity_matrix = cosine_similarity(problem_step_matrix)

    num_problems = len(similarity_matrix)
    tick_interval = max(1, num_problems // 20)

    # --- 2D Heatmap Visualization ---
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        similarity_matrix,
        ax=ax,
        cmap='viridis',
        square=True,
        xticklabels=tick_interval,
        yticklabels=tick_interval
    )

    ax.collections[0].colorbar.set_label('Cosine Similarity', fontsize=14, labelpad=15)
    ax.invert_yaxis()

    title_fontsize = 20
    label_fontsize = 14

    # title_text = f"Average stepwise confidence similarity by question in {benchmark_name}"

    # ax.set_title(title_text, fontsize=title_fontsize, pad=20)
    ax.set_xlabel('Question Index (i)', fontsize=label_fontsize, labelpad=10)
    ax.set_ylabel('Question Index (j)', fontsize=label_fontsize, labelpad=10)

    plt.tight_layout()
    plt.savefig(output_file)
    print(f"Saved stepwise similarity plot to {output_file}")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Analyze and visualize the similarity of confidence scores across questions in a benchmark.")
    parser.add_argument("npz_file_path", type=str, help="Path to the .npz file containing confidence data.")
    parser.add_argument("--model_name", type=str, required=True, help="Name of the model being visualized (for plot titles).")
    parser.add_argument("--output_file_base", type=str, required=True, help="Base path to save the output plot image files (e.g., './similarity_plot'). Extensions will be added.")
    args = parser.parse_args()

    # Example usage (for LLaDA-8B-Instruct)
    # python visualize_confidence_similarity_across_questions.py ../Results/llada/results_baseline/confidence/GPQA_Main_confidence_analysis/GPQA-main_seed5_s128_g128_b64_LLaDA-8B-Instruct_confidences.npz --model_name LLaDA-8B-Instruct --output_file_base ./GPQA-main_s128_g128_b64_LLaDA-8B-Instruct_similarity_plot
    # python visualize_confidence_similarity_across_questions.py ../Results/llada/results_baseline/confidence/GSM8K_confidence_analysis/GSM8K_seed5_s256_g256_b8_LLaDA-8B-Instruct_confidences.npz --model_name LLaDA-8B-Instruct --output_file_base ./GSM8K_s256_g256_b8_LLaDA-8B-Instruct_similarity_plot
    # python visualize_confidence_similarity_across_questions.py ../Results/llada/results_baseline/confidence/HumanEval_confidence_analysis/HumanEval_seed5_s512_g512_b32_LLaDA-8B-Instruct_confidences.npz --model_name LLaDA-8B-Instruct --output_file_base ./HumanEval_s512_g512_b32_LLaDA-8B-Instruct_similarity_plot
    
    # --- Data Loading and Processing (Common for both plots) ---
    if not os.path.exists(args.npz_file_path):
        print(f"Error: File not found at {args.npz_file_path}")
        return

    try:
        data = np.load(args.npz_file_path, allow_pickle=True)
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

    base_filename = os.path.splitext(os.path.basename(args.npz_file_path))[0]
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
                        'step': step_idx
                    })
    
    if not processed_data:
        print("No confidence scores were recorded. Exiting.")
        return

    df = pd.DataFrame(processed_data)
    num_blocks = df['block'].nunique()
    
    # --- Generate Plots ---
    if num_blocks == 1:
        print("Single block detected. Generating stepwise similarity plot only.")
        output_stepwise_file = args.output_file_base + "_stepwise_similarity.png"
        create_stepwise_similarity_plot(df, benchmark_name, args.model_name, output_stepwise_file)
    else:
        print(f"{num_blocks} blocks detected. Generating blockwise and step-blockwise similarity plots.")
        output_blockwise_file = args.output_file_base + "_blockwise.png"
        output_step_blockwise_file = args.output_file_base + "_step_blockwise.png"
        
        create_blockwise_similarity_plot(df, benchmark_name, args.model_name, output_blockwise_file)
        create_step_blockwise_similarity_plot(df, benchmark_name, args.model_name, output_step_blockwise_file)


if __name__ == "__main__":
    main() 