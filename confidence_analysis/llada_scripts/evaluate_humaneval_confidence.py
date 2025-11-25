import torch
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from generate_confidence import generate
import argparse
import time
import os
import numpy as np
import random
import traceback
from sanitize import sanitize
import signal

class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Timed out!")

def check_correctness_humaneval(full_candidate_code: str, test_script: str, entry_point: str) -> tuple[bool, str]:
    """
    Checks the correctness of a generated code completion for HumanEval.

    Args:
        full_candidate_code: The complete Python code containing the prompt and completion.
        test_script: The test cases for the function.
        entry_point: The name of the function to be tested.

    Returns:
        A tuple (is_correct: bool, error_message: str).
        is_correct is True if all tests pass, False otherwise.
        error_message contains details if an error occurred during execution.
    """
    exec_namespace = {}

    try:
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(30)  # 30 seconds
        # 1. Execute the full candidate code. This defines any helper functions
        # from the prompt and the completed function.
        exec(full_candidate_code, exec_namespace)
        
        # 2. Execute the test script to define the 'check' function.
        exec(test_script, exec_namespace)

        # Get the candidate function and the check function from the namespace.
        candidate_func = exec_namespace.get(entry_point)
        check_func = exec_namespace.get('check')

        if candidate_func is None:
            return False, f"SyntaxError or NameError: Generated code did not define entry_point '{entry_point}'."
        
        if not callable(check_func):
            return False, "EvaluationError: 'check' function not found or not callable in the test script."

        check_func(candidate_func)
        
        signal.alarm(0)
        return True, "Passed"
    
    except TimeoutException:
        return False, "Execution timed out after 30 seconds."
    except AssertionError as e:
        # Test assertion failed
        tb_str = traceback.format_exc()
        return False, f"AssertionError: {e}\nTraceback:\n{tb_str}"
    except SyntaxError as e:
        # Syntax error in the generated code or test script (less likely for test script)
        tb_str = traceback.format_exc()
        return False, f"SyntaxError: {e}\nFull candidate code (if error in generation):\n{full_candidate_code}\nTraceback:\n{tb_str}"
    except Exception as e:
        # Any other runtime error from the generated code or test execution
        tb_str = traceback.format_exc()
        return False, f"Runtime Exception: {e}\nFull candidate code:\n{full_candidate_code}\nTraceback:\n{tb_str}"
    finally:
        signal.alarm(0)

def evaluate_humaneval(seed_num: int, log_dir: str):
    """
    Evaluates the LLaDA Instruct model on the OpenAI HumanEval dataset.
    """
    torch.manual_seed(seed_num)
    random.seed(seed_num)
    np.random.seed(seed_num)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' else "N/A"
    print(f"Using device: {device}")

    model_name = 'GSAI-ML/LLaDA-8B-Instruct' # Using the same model for consistency
    print(f"Loading model: {model_name}...")
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    print("Model and tokenizer loaded.")

    print("Loading OpenAI HumanEval dataset...")
    try:
        # HumanEval only has a 'test' split
        dataset = load_dataset("openai/openai_humaneval", split="test")
    except Exception as e:
        print(f"Failed to load HumanEval dataset: {e}")
        print("Please ensure you have internet connectivity and the `datasets` library is correctly installed.")
        print("You might need to log in to Hugging Face CLI: `huggingface-cli login`.")
        return
    
    print(f"HumanEval dataset loaded. Number of problems: {len(dataset)}")
    # print("Available fields:", dataset.column_names) 
    # Expected: ['task_id', 'prompt', 'canonical_solution', 'test', 'entry_point']

    passed_count = 0
    total_questions = 0
    total_generation_time = 0.0
    total_generated_tokens = 0

    # This will store the block-level confidence data for all problems
    all_problems_block_confidences = []

    gen_params = {
        'steps': 512,
        'gen_length': 512, 
        'block_length': 32,
        'temperature': 0.0,
        'cfg_scale': 0.0,
        'remasking': 'low_confidence',
        'mask_id': tokenizer.mask_token_id if hasattr(tokenizer, 'mask_token_id') and tokenizer.mask_token_id is not None else 126336
    }

    os.makedirs(log_dir, exist_ok=True)
    log_file_name = os.path.join(log_dir, f"HumanEval_seed{seed_num}_s{gen_params['steps']}_g{gen_params['gen_length']}_b{gen_params['block_length']}_LLaDA-8B-Instruct.log")
    confidence_data_file_name = os.path.join(log_dir, f"HumanEval_seed{seed_num}_s{gen_params['steps']}_g{gen_params['gen_length']}_b{gen_params['block_length']}_LLaDA-8B-Instruct_confidences.npz")

    print(f"Starting evaluation on {len(dataset)} problems...")

    with open(log_file_name, 'w', encoding='utf-8') as log_f:
        log_f.write(f"Log for HumanEval Evaluation with {model_name} (Confidence Analysis)\n")
        log_f.write(f"GPU: {gpu_name}\n")
        log_f.write(f"Seed: {seed_num}\n")
        log_f.write(f"Generation parameters: {gen_params}\n\n")
        log_f.flush()

        for i, item in enumerate(dataset):
            total_questions += 1
            task_id = item['task_id']
            prompt_text = item['prompt']
            canonical_solution_text = item['canonical_solution']
            test_script_text = item['test']
            entry_point_name = item['entry_point']

            current_problem_header = f"--- Processing problem {i+1}/{len(dataset)} (Task ID: {task_id}) ---"
            print(f"\n{current_problem_header}")

            # For instruct models, the prompt itself is the input for completion.
            # The LLaDA chat template should handle formatting this correctly.
            chat_prompt = [{"role": "user", "content": f"Please complete the following Python code:\n```python\n{prompt_text}```"}]
            formatted_prompt_for_model = tokenizer.apply_chat_template(chat_prompt, add_generation_prompt=True, tokenize=False)
            
            input_ids = tokenizer(formatted_prompt_for_model, return_tensors='pt')['input_ids'].to(device)

            generation_start_time = time.time()
            model_generated_completion_raw = "" # Renamed to avoid confusion
            error_during_generation = None

            try:
                with torch.no_grad():
                    generated_output_ids, block_step_confidences = generate(model, input_ids, **gen_params)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                generation_end_time = time.time()
                generation_time_taken = generation_end_time - generation_start_time
                total_generation_time += generation_time_taken

                num_generated_tokens = generated_output_ids.shape[1] - input_ids.shape[1]
                total_generated_tokens += num_generated_tokens
                tokens_per_second = num_generated_tokens / generation_time_taken if generation_time_taken > 0 else 0

                model_generated_completion_raw = tokenizer.decode(generated_output_ids[0, input_ids.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                
                full_text = prompt_text + model_generated_completion_raw
                sanitized_code = sanitize(full_text, entrypoint=entry_point_name)

                is_correct, execution_result_message = check_correctness_humaneval(
                    sanitized_code, test_script_text, entry_point_name
                )
                
                result_status = "PASSED" if is_correct else "FAILED"
                if is_correct:
                    passed_count += 1
                
                print(f"Result: {result_status}")

                log_f.write(f"{current_problem_header}\n")
                log_f.write(f"Result: {result_status}\n")
                log_f.write(f"Time Taken: {generation_time_taken:.2f}s, Tokens/s: {tokens_per_second:.2f}\n")
                if not is_correct:
                    log_f.write(f"Failure Reason:\n{execution_result_message}\n")
                
                log_f.write("Block-level Confidence Averages:\n")
                for block_idx, block_data in enumerate(block_step_confidences):
                    all_block_confs = [conf for step_confs in block_data for conf in step_confs]
                    if all_block_confs:
                        avg_conf = np.mean(all_block_confs)
                        log_f.write(f"  - Block {block_idx}: {avg_conf:.4f}\n")
                
                log_f.write(f"--- Raw Model Output ---\n{model_generated_completion_raw}\n\n")
                
                # Log and store confidence scores for this problem
                all_problems_block_confidences.append(block_step_confidences)

            except Exception as e:
                generation_end_time = time.time()
                generation_time_taken = generation_end_time - generation_start_time # Might be from before error
                total_generation_time += generation_time_taken
                
                error_message = f"Error during generation or processing for problem {task_id}: {e}"
                print(error_message)
                log_f.write(f"{current_problem_header}\n")
                log_f.write(f"ERROR: {error_message}\n")
                tb_str = traceback.format_exc()
                log_f.write(f"Traceback:\n{tb_str}\n\n")

            log_f.flush()
            # if torch.cuda.is_available():
            #     torch.cuda.empty_cache()

        # Save all collected confidence scores
        print(f"Saving confidence score data to {confidence_data_file_name}...")
        try:
            np.savez_compressed(
                confidence_data_file_name,
                all_problems_block_confidences=np.array(all_problems_block_confidences, dtype=object)
            )
            print(f"Confidence score data saved successfully.")
            log_f.write(f"\nConfidence score data saved to {confidence_data_file_name}\n")
        except Exception as e:
            error_msg = f"Failed to save confidence data: {e}"
            print(error_msg)
            log_f.write(f"\n{error_msg}\n")

        if total_questions > 0:
            pass_rate = (passed_count / total_questions) * 100
            avg_tokens_per_second = total_generated_tokens / total_generation_time if total_generation_time > 0 else 0

            summary_header = f"\n--- Evaluation Complete ---"
            summary_total = f"Total Problems: {total_questions}"
            summary_passed = f"Problems Passed: {passed_count}"
            summary_pass_rate = f"Pass Rate (pass@1): {pass_rate:.2f}%"
            summary_time = f"Total Generation Time: {total_generation_time:.2f}s"
            summary_tokens_s = f"Average Tokens/s: {avg_tokens_per_second:.2f}"
            
            print(f"\n{summary_header.strip()}")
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

        time_summary = f"Total generation time: {total_generation_time:.2f} seconds"
        print(time_summary)
        log_f.write(f"\n{time_summary}\n")
        log_f.flush()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LLaDA model on OpenAI HumanEval dataset.")
    parser.add_argument("--start_seed", type=int, default=5, help="The starting seed number for evaluation runs.")
    parser.add_argument("--num_runs", type=int, default=1, help="The number of consecutive seeds to evaluate (HumanEval is deterministic, so typically 1 run is sufficient unless exploring model stochasticity with temp > 0).")
    parser.add_argument("--log_dir", type=str, default="../../Results/llada/results_baseline/confidence_analysis/HumanEval_confidence_analysis", help="Directory to save log files.")
    args = parser.parse_args()

    if args.num_runs <= 0:
        print("Error: --num_runs must be a positive integer.")
    else:
        # For HumanEval, typically only one run is needed as the dataset and prompts are fixed.
        # Multiple runs are only useful if the model or generation process has stochasticity (e.g. temp > 0)
        # Note: A check for temperature > 0 exists below, but we've hardcoded it in the function.
        # This warning may still appear if using default settings without code modification.
        if args.num_runs > 1:
            print("Warning: Multiple runs requested. Ensure temperature > 0 for stochastic results.")

        for i in range(args.num_runs):
            current_seed = args.start_seed + i # Seed still useful for torch, numpy, random if model init has randomness
            print(f"\n===== Starting HumanEval Evaluation Run {i+1}/{args.num_runs} (Seed: {current_seed}) =====\n")
            evaluate_humaneval(current_seed, args.log_dir)
            print(f"\n===== Completed HumanEval Evaluation Run {i+1}/{args.num_runs} (Seed: {current_seed}) =====\n") 