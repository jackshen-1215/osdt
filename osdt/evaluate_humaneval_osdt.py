import torch
import re
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset, Dataset
import argparse
import time
import os
import numpy as np
import random
import traceback
import multiprocessing

from sanitize import sanitize
from llada_generate_osdt import generate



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
        
def evaluate_humaneval(current_seed: int, args: argparse.Namespace):
    """
    Evaluates the LLaDA Instruct model with OSDT on the OpenAI HumanEval dataset.
    """
    torch.manual_seed(current_seed)
    random.seed(current_seed)
    np.random.seed(current_seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' else "N/A"
    print(f"Using device: {device}")

    model_name = 'GSAI-ML/LLaDA-8B-Instruct'
    print(f"Loading model: {model_name}...")
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval() # dKV
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
    print("Model and tokenizer loaded.")

    print("Loading OpenAI HumanEval dataset...")
    try:
        dataset = load_dataset("openai/openai_humaneval", split="test")
    except Exception as e:
        print(f"Failed to load HumanEval dataset: {e}")
        print("Please ensure you have internet connectivity and the `datasets` library is correctly installed.")
        print("You might need to log in to Hugging Face CLI: `huggingface-cli login`.")
        return
    
    print(f"HumanEval dataset loaded. Number of problems: {len(dataset)}")

    passed_count = 0
    total_questions = 0
    total_generation_time = 0.0
    total_generated_tokens = 0
    reference_confidence_data = None
    
    os.makedirs(args.log_dir, exist_ok=True)
    
    if args.decoding_strategy == 'threshold':
        log_file_base = f"HumanEval_osdt_bs{args.batch_size}_{args.dynamic_mode}_{args.decoding_strategy}_{args.threshold_metric}_cap{args.threshold_cap}_eps{args.epsilon_ratio}_seed{current_seed}.log"
    else: # factor
        log_file_base = f"HumanEval_osdt_factor_f{args.decoding_factor}_seed{current_seed}.log"

    log_file_name = os.path.join(args.log_dir, log_file_base)

    print(f"Starting evaluation on {len(dataset)} problems...")

    with open(log_file_name, 'w', encoding='utf-8') as log_f:
        log_f.write(f"Log for HumanEval Evaluation with {model_name} (OSDT)\n")
        log_f.write(f"GPU: {gpu_name}\n")
        log_f.write(f"Seed: {current_seed}\n")
        log_f.write(f"Generation parameters: {vars(args)}\n\n")
        log_f.flush()

        for i in range(0, len(dataset), args.batch_size):
            batch_start_index = i
            batch_end_index = min(i + args.batch_size, len(dataset))
            current_batch_size = batch_end_index - batch_start_index

            batch_items = dataset[batch_start_index:batch_end_index]

            batch_prompts = []
            batch_task_ids = batch_items['task_id']
            batch_prompt_texts = batch_items['prompt']
            batch_test_scripts = batch_items['test']
            batch_entry_points = batch_items['entry_point']

            for j in range(current_batch_size):
                prompt_text = batch_prompt_texts[j]
                chat_prompt = [{"role": "user", "content": f"Please complete the following Python code:\n```python\n{prompt_text}```"}]
                formatted_prompt = tokenizer.apply_chat_template(chat_prompt, add_generation_prompt=True, tokenize=False)
                batch_prompts.append(formatted_prompt)

            total_questions += current_batch_size

            current_problem_header = f"--- Processing problems {i+1}-{batch_end_index}/{len(dataset)} (batch size: {current_batch_size}) ---"
            print(f"\n{current_problem_header}")

            inputs = tokenizer(batch_prompts, return_tensors='pt', padding=True, padding_side='left')
            input_ids = inputs.input_ids.to(device)
            attention_mask = inputs.attention_mask.to(device)

            generation_start_time = time.time()
            
            try:
                with torch.no_grad():
                    if reference_confidence_data is None:
                        print("Collecting reference confidence data from the first problem...")
                        _, reference_confidence_data = generate(
                            model,
                            tokenizer,
                            prompt=input_ids[0].unsqueeze(0),
                            gen_length=args.gen_length,
                            block_length=args.block_length,
                            steps=args.steps,
                            temperature=args.temperature,
                            cfg_scale=args.cfg_scale,
                            remasking=args.remasking
                        )
                        print("Reference data collected. Proceeding with dynamic generation for the full batch.")

                    generated_output, _ = generate(
                        model,
                        tokenizer,
                        prompt=input_ids,
                        gen_length=args.gen_length,
                        block_length=args.block_length,
                        dynamic_mode=args.dynamic_mode,
                        threshold_metric=args.threshold_metric,
                        decoding_strategy=args.decoding_strategy,
                        decoding_factor=args.decoding_factor,
                        reference_confidence_data=reference_confidence_data,
                        temperature=args.temperature,
                        remasking=args.remasking,
                        attention_mask=attention_mask,
                        threshold_cap=args.threshold_cap,
                        epsilon_ratio=args.epsilon_ratio
                    )
                    generated_output_ids = generated_output

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                generation_end_time = time.time()
                generation_time_taken = generation_end_time - generation_start_time
                total_generation_time += generation_time_taken

                output_only_ids = generated_output_ids[:, input_ids.shape[1]:]
                num_generated_tokens = (output_only_ids != tokenizer.pad_token_id).sum().item()
                total_generated_tokens += num_generated_tokens
                tokens_per_second = num_generated_tokens / generation_time_taken if generation_time_taken > 0 else 0

                model_output_texts = tokenizer.batch_decode(output_only_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                
                log_f.write(f"{current_problem_header}\n")
                log_f.write(f"Batch Time Taken: {generation_time_taken:.2f}s, Tokens/s: {tokens_per_second:.2f}\n")

                for j in range(current_batch_size):
                    model_generated_completion_raw = model_output_texts[j]
                    prompt_text = batch_prompt_texts[j]
                    test_script_text = batch_test_scripts[j]
                    entry_point_name = batch_entry_points[j]
                    task_id = batch_task_ids[j]
                    
                    full_text = prompt_text + model_generated_completion_raw
                    full_candidate_code = sanitize(full_text, entrypoint=entry_point_name)

                    is_correct, execution_result_message = check_correctness_humaneval(
                        full_candidate_code, test_script_text, entry_point_name
                    )
                    
                    result_status = "PASSED" if is_correct else "FAILED"
                    if is_correct:
                        passed_count += 1
                    
                    problem_num = i + j + 1
                    print(f"  Problem {problem_num} (Task ID: {task_id}): Result: {result_status}")
                    
                    log_f.write(f"  Problem {problem_num} (Task ID: {task_id}): Result: {result_status}\n")
                    if not is_correct:
                        log_f.write(f"    Failure Reason: {execution_result_message.replace(chr(10), ' ')}\n")
                    log_f.write(f"    Raw Output: {model_generated_completion_raw.replace(chr(10), ' ')}\n")
                
                log_f.write("\n")

            except Exception as e:
                error_message = f"Error during generation or processing for batch starting at problem {i+1}: {e}"
                print(error_message)
                log_f.write(f"{current_problem_header}\n")
                log_f.write(f"ERROR: {error_message}\n")
                tb_str = traceback.format_exc()
                log_f.write(f"Traceback:\n{tb_str}\n\n")

            log_f.flush()

        if total_questions > 0:
            pass_rate = (passed_count / total_questions) * 100
            avg_tokens_per_second = total_generated_tokens / total_generation_time if total_generation_time > 0 else 0

            summary_header = f"\n--- Evaluation Complete ---"
            summary_total = f"Total Problems: {total_questions}"
            summary_passed = f"Problems Passed: {passed_count}"
            summary_pass_rate = f"Pass Rate (pass@1): {pass_rate:.2f}%"
            summary_time = f"Total Generation Time: {total_generation_time:.2f}s"
            summary_tokens_s = f"Average Tokens/s: {avg_tokens_per_second:.2f}"
            
            print(summary_header)
            print(summary_total)
            print(summary_passed)
            print(summary_pass_rate)
            print(summary_time)
            print(summary_tokens_s)

            log_f.write(f"{summary_header}\n")
            log_f.write(f"{summary_total}\n")
            log_f.write(f"{summary_passed}\n")
            log_f.write(f"{summary_pass_rate}\n")
            log_f.write(f"{summary_time}\n")
            log_f.write(f"{summary_tokens_s}\n")
        else:
            no_processed_msg = "No problems were processed."
            print(no_processed_msg)
            log_f.write(f"\n{no_processed_msg}\n")

        log_f.flush()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LLaDA model with OSDT on OpenAI HumanEval dataset.")
    parser.add_argument("--start_seed", type=int, default=5, help="The starting seed number for evaluation runs.")
    parser.add_argument("--num_runs", type=int, default=1, help="The number of consecutive seeds to evaluate.")
    parser.add_argument("--batch_size", type=int, default=25, help="Number of problems to process in a single batch.")
    parser.add_argument("--log_dir", type=str, default="../../../Results/llada/results_osdt/HumanEval", help="Directory to save log files.")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of problems to evaluate for faster testing.")
    
    # OSDT parameters
    parser.add_argument("--dynamic_mode", type=str, default="block", choices=['block', 'step_block'], help="Strategy for dynamic thresholds.")
    parser.add_argument("--decoding_strategy", type=str, default="threshold", choices=['threshold', 'factor'], help="Decoding strategy to use.")
    parser.add_argument("--threshold_metric", type=str, default="minimum_whiskers", choices=['average', 'q1', 'q2', 'q3', 'minimum_whiskers'], help="Metric to compute threshold from reference.")
    parser.add_argument("--decoding_factor", type=float, default=1.0, help="Fixed factor value for the 'factor' decoding strategy.")
    parser.add_argument("--threshold_cap", type=float, default=0.9, help="Maximum value for the confidence threshold.")
    parser.add_argument("--epsilon_ratio", type=float, default=0.05, help="Ratio of the threshold to use as an epsilon tolerance.")

    # Generation parameters
    parser.add_argument("--steps", type=int, default=512, help="Number of generation steps for data collection.")
    parser.add_argument("--gen_length", type=int, default=512, help="Max new tokens to generate.")
    parser.add_argument("--block_length", type=int, default=32, help="Block length for generation.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--cfg_scale", type=float, default=0.0, help="CFG scale.")
    parser.add_argument("--remasking", type=str, default="low_confidence", choices=['none', 'zeros', 'low_confidence'], help="Remasking strategy.")

    args = parser.parse_args()

    if args.num_runs <= 0:
        print("Error: --num_runs must be a positive integer.")
    else:
        for i in range(args.num_runs):
            current_seed = args.start_seed + i
            print(f"\n===== Starting HumanEval Evaluation Run {i+1}/{args.num_runs} (Seed: {current_seed}) =====\n")
            evaluate_humaneval(current_seed, args)
            print(f"\n===== Completed HumanEval Evaluation Run {i+1}/{args.num_runs} (Seed: {current_seed}) =====\n") 