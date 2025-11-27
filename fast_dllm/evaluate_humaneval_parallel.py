import torch
import re
from transformers import AutoTokenizer
from datasets import load_dataset
import argparse
import time
import os
import numpy as np
import random
import sys
import traceback
import multiprocessing

from sanitize import sanitize
from generate import generate
from model.modeling_llada import LLaDAModelLM as AutoModel

def _execution_worker(full_candidate_code: str, test_script: str, entry_point: str, result_queue: multiprocessing.Queue):
    import traceback 
    exec_namespace = {}
    try:
        exec(full_candidate_code, exec_namespace)
        exec(test_script, exec_namespace)
        candidate_func = exec_namespace.get(entry_point)
        check_func = exec_namespace.get('check')
        if candidate_func is None:
            result_queue.put((False, f"SyntaxError: Did not define entry_point '{entry_point}'."))
            return
        if not callable(check_func):
            result_queue.put((False, "EvaluationError: 'check' function not found."))
            return
        check_func(candidate_func)
        result_queue.put((True, "Passed"))
    except Exception as e:
        tb_str = traceback.format_exc()
        result_queue.put((False, f"{type(e).__name__}: {e}\nTraceback:\n{tb_str}"))

def check_correctness_humaneval(full_candidate_code: str, test_script: str, entry_point: str, timeout_seconds: int = 10) -> tuple[bool, str]:
    ctx = multiprocessing.get_context('spawn')
    result_queue = ctx.Queue()
    process = ctx.Process(target=_execution_worker, args=(full_candidate_code, test_script, entry_point, result_queue))
    process.start()
    process.join(timeout=timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join()
        return False, f"Execution timed out after {timeout_seconds} seconds."
    if result_queue.empty():
        return False, f"Execution failed: Process crashed with exit code {process.exitcode}."
    else:
        return result_queue.get()

def evaluate_humaneval(seed_num: int, log_dir: str, threshold: float):
    """Evaluates LLaDA on HumanEval using standard Parallel method."""
    torch.manual_seed(seed_num)
    random.seed(seed_num)
    np.random.seed(seed_num)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' else "N/A"
    print(f"Using device: {device}")
    print("Loading model: GSAI-ML/LLaDA-8B-Instruct...")
    model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)
    print("Model and tokenizer loaded.")
    print("Loading OpenAI HumanEval dataset (test split)...")
    dataset = load_dataset("openai/openai_humaneval", split="test")
    print(f"HumanEval dataset loaded. Number of problems: {len(dataset)}")

    passed_count = 0
    total_questions = 0
    total_generation_time = 0.0
    total_generated_tokens = 0
    total_nfe = 0

    gen_params = {
        'steps': 512,
        'gen_length': 512,
        'block_length': 32,
        'temperature': 1.0,
        'remasking': 'low_confidence',
        'mask_id': tokenizer.mask_token_id or 126336,
        'threshold': threshold
    }

    os.makedirs(log_dir, exist_ok=True)
    log_file_name = os.path.join(log_dir, f"HumanEval_Parallel_seed{seed_num}_t{threshold}.log")
    
    print(f"Starting evaluation on {len(dataset)} problems (Parallel method)...")
    
    with open(log_file_name, 'w', encoding='utf-8') as log_f:
        log_f.write(f"Log for HumanEval Evaluation (Parallel Method)\n")
        log_f.write(f"GPU: {gpu_name}\n")
        log_f.write(f"Seed: {seed_num}\nParams: {gen_params}\n\n")

        for i, item in enumerate(dataset):
            total_questions += 1
            task_id = item['task_id']
            prompt_text = item['prompt']
            
            log_f.write(f"--- Processing problem {i+1}/{len(dataset)} (Task ID: {task_id}) ---\n")
            print(f"\n--- Processing problem {i+1}/{len(dataset)} (Task ID: {task_id}) ---")
            
            chat_prompt = [{"role": "user", "content": f"Please complete the following Python code:\n```python\n{prompt_text}```"}]
            formatted_prompt = tokenizer.apply_chat_template(chat_prompt, add_generation_prompt=True, tokenize=False)
            input_ids = tokenizer(formatted_prompt, return_tensors='pt')['input_ids'].to(device)

            generation_start_time = time.time()
            with torch.no_grad():
                generated_output_ids, nfe = generate(model, input_ids, **gen_params)
            
            if torch.cuda.is_available(): torch.cuda.synchronize()
            generation_end_time = time.time()
            
            time_taken = generation_end_time - generation_start_time
            total_generation_time += time_taken
            total_nfe += nfe
            
            num_generated_tokens = len(generated_output_ids[0, input_ids.shape[1]:])
            total_generated_tokens += num_generated_tokens
            tokens_per_second = num_generated_tokens / time_taken if time_taken > 0 else 0
            
            model_output_text = tokenizer.decode(generated_output_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
            full_candidate_code = sanitize(model_output_text, entrypoint=item['entry_point'])

            is_correct, result_msg = check_correctness_humaneval(full_candidate_code, item['test'], item['entry_point'])
            if is_correct:
                passed_count += 1
            
            log_f.write(f"Result: {'PASSED' if is_correct else 'FAILED'}\nTime: {time_taken:.2f}s, Tokens/s: {tokens_per_second:.2f}, NFE: {nfe}\n\n")
            print(f"Result: {'PASSED' if is_correct else 'FAILED'}")
            print(f"Time: {time_taken:.2f}s, Tokens/s: {tokens_per_second:.2f}, NFE: {nfe}")
            log_f.flush()

        summary_header = "\n--- Evaluation Complete ---"
        accuracy = (passed_count / total_questions) * 100 if total_questions > 0 else 0
        avg_nfe = total_nfe / total_questions if total_questions > 0 else 0
        avg_tokens_per_second = total_generated_tokens / total_generation_time if total_generation_time > 0 else 0

        print(summary_header)
        print(f"Total Questions: {total_questions}")
        print(f"Correct Answers: {passed_count}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Total Generation Time: {total_generation_time:.2f}s")
        print(f"Average NFE: {avg_nfe:.2f}")
        print(f"Average Tokens/s: {avg_tokens_per_second:.2f}")

        log_f.write(f"{summary_header}\n")
        log_f.write(f"Total Questions: {total_questions}\n")
        log_f.write(f"Correct Answers: {passed_count}\n")
        log_f.write(f"Accuracy: {accuracy:.2f}%\n")
        log_f.write(f"Total Generation Time: {total_generation_time:.2f}s\n")
        log_f.write(f"Average NFE: {avg_nfe:.2f}\n")
        log_f.write(f"Average Tokens/s: {avg_tokens_per_second:.2f}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate on HumanEval with standard Parallel method.")
    parser.add_argument("--start_seed", type=int, default=0)
    parser.add_argument("--num_runs", type=int, default=1)
    parser.add_argument("--log_dir", type=str, default="../Results/results_fast_dllm/HumanEval/HumanEval_Parallel")
    parser.add_argument("--threshold", type=float, default=0.9, help="Confidence threshold.")
    args = parser.parse_args()
    for i in range(args.num_runs):
        evaluate_humaneval(args.start_seed + i, args.log_dir, args.threshold)