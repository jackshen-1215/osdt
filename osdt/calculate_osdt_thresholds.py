import torch
import numpy as np
import argparse
import os
import random

from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset

# Import the necessary functions from the OSDT generation utility
from llada_generate_osdt import _generate_for_data_collection, _calculate_thresholds

def calculate_and_print_thresholds(args: argparse.Namespace):
    """
    Main function to run the data collection and threshold calculation.
    """
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    model_name = 'GSAI-ML/LLaDA-8B-Instruct'
    print(f"Loading model: {model_name}...")
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
    print("Model and tokenizer loaded.")

    # --- Dataset and Prompt Loading ---
    if args.benchmark_name == 'gpqa':
        if not args.dataset_path:
            raise ValueError("--dataset_path is required for the GPQA benchmark.")
        print(f"Loading GPQA Main dataset from: {args.dataset_path}...")
        dataset = load_dataset('csv', data_files=args.dataset_path)['train']
        first_problem_prompt = f"{dataset[0]['Question'].strip()}\n\nPlease provide the letter of the correct option."
    elif args.benchmark_name == 'gsm8k':
        print("Loading GSM8K dataset...")
        dataset = load_dataset("openai/gsm8k", "main")['test']
        question = dataset[0]['question']
        first_problem_prompt = tokenizer.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False)
    elif args.benchmark_name == 'humaneval':
        print("Loading HumanEval dataset...")
        dataset = load_dataset("openai/openai_humaneval", split="test")
        prompt_raw = dataset[0]['prompt']
        first_problem_prompt = tokenizer.apply_chat_template([{"role": "user", "content": f"Please complete the following Python code:\n```python\n{prompt_raw}```"}], add_generation_prompt=True, tokenize=False)
    else:
        raise ValueError(f"Unknown benchmark: {args.benchmark_name}")

    # --- Data Collection for Thresholds ---
    print("\nCollecting reference confidence data from the first problem...")
    input_ids = tokenizer(first_problem_prompt, return_tensors='pt').input_ids.to(device)
    
    with torch.no_grad():
        _, reference_confidence_data = _generate_for_data_collection(
            model, input_ids, 
            steps=args.steps, 
            gen_length=args.gen_length, 
            block_length=args.block_length
        )
    print("Reference data collected.")

    # --- Threshold Calculation ---
    print(f"Calculating thresholds with metric: '{args.threshold_metric}'...")
    thresholds = _calculate_thresholds(reference_confidence_data, args.dynamic_mode, metric=args.threshold_metric)

    # --- Print Results ---
    print("\n" + "="*50)
    print("Calculated Confidence Thresholds")
    print("="*50)
    print(f"Benchmark: {args.benchmark_name.upper()}")
    print(f"Generation Length: {args.gen_length}, Block Length: {args.block_length}, Steps: {args.steps}")
    print(f"Dynamic Mode: '{args.dynamic_mode}', Threshold Metric: '{args.threshold_metric}'")
    print(f"Threshold Cap: {args.threshold_cap}, Epsilon Ratio: {args.epsilon_ratio}")
    print("-"*50)

    if args.dynamic_mode == 'block':
        for i, thr in enumerate(thresholds):
            capped_thr = min(thr, args.threshold_cap)
            epsilon = capped_thr * args.epsilon_ratio
            effective_thr = capped_thr - epsilon
            print(f"  Block {i+1}: Original={thr:.6f}, Capped={capped_thr:.6f}, Epsilon={epsilon:.6f} -> Effective={effective_thr:.6f}")

    elif args.dynamic_mode == 'step_block':
        for i, block_thresholds in enumerate(thresholds):
            print(f"  Block {i+1}:")
            for j, step_thr in enumerate(block_thresholds):
                capped_thr = min(step_thr, args.threshold_cap)
                epsilon = capped_thr * args.epsilon_ratio
                effective_thr = capped_thr - epsilon
                print(f"    Step {j+1}: Original={step_thr:.6f}, Capped={capped_thr:.6f}, Epsilon={epsilon:.6f} -> Effective={effective_thr:.6f}")
    
    print("="*50 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate OSDT confidence thresholds for a given benchmark and hyperparameters.")
    
    # --- Primary Arguments ---
    parser.add_argument("--benchmark_name", type=str, required=True, choices=["gpqa", "gsm8k", "humaneval"], help="Name of the benchmark to test.")
    parser.add_argument("--dynamic_mode", type=str, default="block", choices=["block", "step_block"], help="OSDT dynamic mode.")
    parser.add_argument("--threshold_metric", type=str, default="minimum_whiskers", choices=["average", "median", "q1", "minimum_whiskers"], help="Metric to compute threshold from reference.")

    # --- Generation Shape Arguments ---
    parser.add_argument("--gen_length", type=int, default=128, help="Max new tokens to generate for the reference run.")
    parser.add_argument("--block_length", type=int, default=64, help="Block length for the reference run.")
    parser.add_argument("--steps", type=int, default=128, help="Number of generation steps for the reference run.")
    
    # --- Other Arguments ---
    parser.add_argument("--seed", type=int, default=5, help="Random seed for reproducibility.")
    parser.add_argument("--dataset_path", type=str, default="../../../gpqa_dataset/gpqa_main.csv", help="Path to the dataset CSV file (only required for GPQA).")
    parser.add_argument("--threshold_cap", type=float, default=0.9, help="Maximum value for the confidence threshold.")
    parser.add_argument("--epsilon_ratio", type=float, default=0.05, help="Ratio of the threshold to use as an epsilon tolerance.")

    args = parser.parse_args()
    
    if args.benchmark_name == 'gpqa' and not os.path.exists(args.dataset_path):
        parser.error(f"--dataset_path '{args.dataset_path}' not found, but is required for the GPQA benchmark.")

    calculate_and_print_thresholds(args) 