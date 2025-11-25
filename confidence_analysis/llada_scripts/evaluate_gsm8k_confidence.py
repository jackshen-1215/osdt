import torch
import re
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from generate_confidence import generate  # Assuming generate.py is in the same directory
import argparse
import time
import os
import numpy as np
import random

def extract_gsm8k_answer(text: str) -> str:
    """
    Extracts the final answer from GSM8K model output.
    The answer is expected after '####'.
    Example: "The final answer is \n#### 1234"
    """
    match = re.search(r"####\s*([0-9,.]+)", text)
    if match:
        answer = match.group(1).replace(",", "").strip()
        # Ensure it's a valid number, can be int or float for GSM8K
        try:
            # Attempt to convert to float first to handle decimals, then to int if it's a whole number
            float_val = float(answer)
            if float_val.is_integer():
                return str(int(float_val))
            return str(float_val) # Keep as float if it has decimal places
        except ValueError:
            # If conversion fails, it might not be a simple number.
            # Fallback to finding the last number in the string if #### extraction fails or is not numeric.
            pass # Let the fallback below handle it.
    
    # Fallback: find the last number in the string (integer or decimal)
    # This regex finds sequences of digits, possibly with a leading negative sign and a decimal point.
    num_pattern = r"(-?\d+\.?\d*|-?\.\d+)"
    num_matches = re.findall(num_pattern, text)
    if num_matches:
        # Try to return the last valid number
        for num_str in reversed(num_matches):
            try:
                # Validate if it's a number and normalize (e.g. remove trailing '.')
                if num_str.endswith('.'):
                    num_str = num_str[:-1]
                float_val = float(num_str)
                if float_val.is_integer():
                    return str(int(float_val))
                return str(float_val)
            except ValueError:
                continue
    return "" # Return empty string if no answer is found


def evaluate_gsm8k(seed_num: int, log_dir: str):
    """
    Evaluates the LLaDA Instruct model on the GSM8K dataset.
    """
    torch.manual_seed(seed_num)
    random.seed(seed_num)
    np.random.seed(seed_num)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' else "N/A"
    print(f"Using device: {device}")

    model_name = 'GSAI-ML/LLaDA-8B-Instruct' # Using the same model as AIME for now
    print(f"Loading model: {model_name}...")
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    print("Model and tokenizer loaded.")

    print("Loading GSM8K dataset (main config, test split)...")
    try:
        # Load the 'main' configuration, then select the 'test' split
        dataset_full = load_dataset("openai/gsm8k", "main")
        dataset = dataset_full['test'] 
    except Exception as e:
        print(f"Failed to load GSM8K dataset: {e}")
        print("Please ensure you have internet connectivity and the `datasets` library is correctly installed.")
        print("You might need to log in to Hugging Face CLI: `huggingface-cli login`")
        return
    
    print(f"GSM8K dataset loaded. Number of problems in test split: {len(dataset)}")
    # print("Available fields:", dataset[0].keys()) # Should be 'question', 'answer'

    correct_answers = 0
    total_questions = 0
    total_generation_time = 0.0
    total_generated_tokens = 0

    # This will store the block-level confidence data for all problems
    # It will be a list of the 'block_step_confidences' structures from generate()
    all_problems_block_confidences = []

    # Generation parameters (can be tuned, copied from AIME script for now)
    gen_params = {
        'steps': 256,
        'gen_length': 256,
        'block_length': 8,
        'temperature': 0.0,
        'cfg_scale': 0.0,
        'remasking': 'low_confidence',
        'mask_id': tokenizer.mask_token_id if hasattr(tokenizer, 'mask_token_id') and tokenizer.mask_token_id is not None else 126336
    }

    os.makedirs(log_dir, exist_ok=True)
    log_file_name = os.path.join(log_dir, f"GSM8K_seed{seed_num}_s{gen_params['steps']}_g{gen_params['gen_length']}_b{gen_params['block_length']}_LLaDA-8B-Instruct.log")
    confidence_data_file_name = os.path.join(log_dir, f"GSM8K_seed{seed_num}_s{gen_params['steps']}_g{gen_params['gen_length']}_b{gen_params['block_length']}_LLaDA-8B-Instruct_confidences.npz")

    print(f"Starting evaluation on {len(dataset)} problems...")

    with open(log_file_name, 'w', encoding='utf-8') as log_f:
        log_f.write(f"Log for GSM8K Evaluation with {model_name} (Confidence Analysis)\n")
        log_f.write(f"GPU: {gpu_name}\n")
        log_f.write(f"Seed: {seed_num}\n")
        log_f.write(f"Generation parameters: {gen_params}\n\n")
        log_f.flush()

        for i, item in enumerate(dataset):
            total_questions += 1
            problem_text = item['question']
            reference_full_solution = item['answer'] # This contains the full solution steps and #### answer

            current_problem_header = f"--- Processing problem {i+1}/{len(dataset)} ---"
            print(f"\n{current_problem_header}")

            chat_prompt = [{"role": "user", "content": problem_text}]
            formatted_prompt = tokenizer.apply_chat_template(chat_prompt, add_generation_prompt=True, tokenize=False)
            
            input_ids = tokenizer(formatted_prompt, return_tensors='pt')['input_ids'].to(device)

            generation_start_time = time.time()
            model_output_text = ""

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

                model_output_text = tokenizer.decode(generated_output_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
                
                model_answer = extract_gsm8k_answer(model_output_text)
                reference_answer = extract_gsm8k_answer(reference_full_solution) # Extract from the #### part
                
                print(f"Extracted Model Answer: '{model_answer}'")
                print(f"Extracted Reference Answer: '{reference_answer}'")

                if model_answer and reference_answer and model_answer == reference_answer:
                    correct_answers += 1
                    result_status = "CORRECT"
                else:
                    result_status = "INCORRECT"
                
                print(f"Result: {result_status}")
                
                log_f.write(f"{current_problem_header}\n")
                log_f.write(f"Problem Text:\n{problem_text}\n\n")
                log_f.write(f"Model Raw Output:\n{model_output_text}\n\n")

                # Log and store confidence scores for this problem
                all_problems_block_confidences.append(block_step_confidences)
                log_f.write("Block-level Confidence Averages:\n")
                for block_idx, block_data in enumerate(block_step_confidences):
                    all_block_confs = [conf for step_confs in block_data for conf in step_confs]
                    if all_block_confs:
                        avg_conf = np.mean(all_block_confs)
                        log_f.write(f"  - Block {block_idx}: {avg_conf:.4f}\n")
                log_f.write("\n")

                log_f.write(f"Extracted Model Answer: '{model_answer}'\n")
                log_f.write(f"Extracted Reference Answer: '{reference_answer}'\n")
                log_f.write(f"Result: {result_status}\n")
                log_f.write(f"Time Taken: {generation_time_taken:.2f}s, Tokens/s: {tokens_per_second:.2f}\n\n")

                if result_status == "INCORRECT":
                    if not model_answer:
                        reason = "Reason: Model answer extraction failed."
                        print(reason)
                        log_f.write(f"{reason}\n")
                    if not reference_answer and reference_full_solution:
                        reason = "Reason: Reference answer extraction failed (check dataset or extraction logic for reference)."
                        print(reason)
                        log_f.write(f"{reason}\n")
                    elif not reference_full_solution: # Should not happen for GSM8K 'answer' field
                        reason = "Reason: Reference solution text is empty in the dataset."
                        print(reason)
                        log_f.write(f"{reason}\n")

            except Exception as e:
                generation_end_time = time.time()
                generation_time_taken = generation_end_time - generation_start_time # Might be from before error
                total_generation_time += generation_time_taken
                
                error_message = f"Error during generation or processing for problem {i+1}: {e}"
                print(error_message)
                log_f.write(f"{current_problem_header}\n")
                log_f.write(f"ERROR: {error_message}\n")
                import traceback
                log_f.write(f"Traceback:\n{traceback.format_exc()}\n\n")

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
            accuracy = (correct_answers / total_questions) * 100
            avg_tokens_per_second = total_generated_tokens / total_generation_time if total_generation_time > 0 else 0
            
            summary_header = f"\n--- Evaluation Complete ---"
            summary_total = f"Total Questions: {total_questions}"
            summary_correct = f"Correct Answers: {correct_answers}"
            summary_accuracy = f"Accuracy: {accuracy:.2f}%"
            summary_time = f"Total Generation Time: {total_generation_time:.2f}s"
            summary_tokens_s = f"Average Tokens/s: {avg_tokens_per_second:.2f}"
            
            print(f"\n{summary_header.strip()}")
            print(summary_total)
            print(summary_correct)
            print(summary_accuracy)
            print(summary_time)
            print(summary_tokens_s)

            log_f.write(f"{summary_header}\n")
            log_f.write(f"{summary_total}\n")
            log_f.write(f"{summary_correct}\n")
            log_f.write(f"{summary_accuracy}\n")
            log_f.write(f"{summary_time}\n")
            log_f.write(f"{summary_tokens_s}\n")
        else:
            no_processed_msg = "No questions were processed."
            print(no_processed_msg)
            log_f.write(f"\n{no_processed_msg}\n")
        log_f.flush()
        
        time_summary = f"Total generation time: {total_generation_time:.2f} seconds"
        print(time_summary)
        log_f.write(f"\n{time_summary}\n")
        log_f.flush()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LLaDA model on GSM8K dataset.")
    parser.add_argument("--start_seed", type=int, default=5, help="The starting seed number for evaluation runs.")
    parser.add_argument("--num_runs", type=int, default=1, help="The number of consecutive seeds to evaluate.")
    parser.add_argument("--log_dir", type=str, default="../../Results/llada/results_baseline/confidence_analysis/GSM8K_confidence_analysis", help="Directory to save log files.")
    args = parser.parse_args()

    if args.num_runs <= 0:
        print("Error: --num_runs must be a positive integer.")
    else:
        for i in range(args.num_runs):
            current_seed = args.start_seed + i
            print(f"\n===== Starting Evaluation for Seed: {current_seed} ({i+1}/{args.num_runs}) =====\n")
            evaluate_gsm8k(current_seed, args.log_dir)
            print(f"\n===== Completed Evaluation for Seed: {current_seed} ({i+1}/{args.num_runs}) =====\n") 