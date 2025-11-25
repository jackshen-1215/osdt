import torch
import re
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset, DatasetDict, Dataset
import argparse
import time
import os
import numpy as np
import random
from llada_generate_osdt import generate



def create_mcq_prompt_and_answer(question: str, correct_answer_text: str, incorrect_answer_texts: list[str]):
    options = [correct_answer_text] + [ans for ans in incorrect_answer_texts if ans]
    random.shuffle(options)
    option_letters = [chr(ord('A') + i) for i in range(len(options))]
    correct_option_letter = ""
    prompt_options_text = "\nOptions:\n"
    for i, option_text in enumerate(options):
        letter = option_letters[i]
        prompt_options_text += f"{letter}) {option_text}\n"
        if option_text == correct_answer_text:
            correct_option_letter = letter
    formatted_prompt = f"{question.strip()}\n{prompt_options_text.strip()}\n\nPlease provide the letter of the correct option."
    return formatted_prompt, correct_option_letter, option_letters

def extract_model_answer_gpqa(text: str, valid_letters: list[str]) -> str:
    if not text or not valid_letters: return ""
    text = text.strip()
    letter_pattern_group = f"([{valid_letters[0]}-{valid_letters[-1]}])"
    explicit_patterns = [
        r"(?:the\s+answer\s+is|the\s+correct\s+option\s+is)\s*:?\s*" + letter_pattern_group,
        r"\b(?:answer|option)\s+is\s+" + letter_pattern_group
    ]
    for pat_str in explicit_patterns:
        match = re.search(pat_str, text, re.IGNORECASE)
        if match:
            extracted = match.group(1).upper()
            if extracted in valid_letters: return extracted
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        last_line = lines[-1]
        m = re.fullmatch(r"\(?" + letter_pattern_group + r"\)?\.?,?", last_line, re.IGNORECASE)
        if m:
            extracted = m.group(1).upper()
            if extracted in valid_letters: return extracted
    found_letters = re.findall(r"\b(" + letter_pattern_group[1:-1] + r")\b", text, re.IGNORECASE)
    if found_letters:
        last_letter = found_letters[-1].upper()
        if last_letter in valid_letters: return last_letter
    return ""

def evaluate_gpqa_main(current_seed: int, args: argparse.Namespace):
    """
    Evaluates the LLaDA Instruct model with OSDT on the GPQA Main dataset using an MCQ format.
    """
    torch.manual_seed(current_seed)
    random.seed(current_seed)
    np.random.seed(current_seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' else "N/A"
    print(f"Using device: {device}")

    model_name = 'GSAI-ML/LLaDA-8B-Instruct'
    print(f"Loading model: {model_name}...")
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
    print("Model and tokenizer loaded.")

    print(f"Loading GPQA Main dataset from local CSV file: {args.dataset_path}...")
    try:
        dataset_obj = load_dataset('csv', data_files=args.dataset_path)
        if isinstance(dataset_obj, DatasetDict):
            if 'train' in dataset_obj:
                dataset = dataset_obj['train']
            else:
                available_splits = list(dataset_obj.keys())
                if not available_splits:
                    print("Error: Dataset loaded from CSV as DatasetDict, but it's empty.")
                    return
                print(f"Warning: 'train' split not found in CSV load. Using first available split: {available_splits[0]}")
                dataset = dataset_obj[available_splits[0]]
        elif isinstance(dataset_obj, Dataset):
            dataset = dataset_obj
        else:
            print(f"Error: Loaded dataset from CSV is of unexpected type: {type(dataset_obj)}")
            return
    except Exception as e:
        print(f"Failed to load GPQA Main dataset from {args.dataset_path}: {e}")
        print(f"Please ensure the file '{args.dataset_path}' exists and is a valid CSV file.")
        return
    
    print(f"GPQA Main dataset loaded. Number of problems: {len(dataset)}")

    correct_answers = 0
    total_questions = 0
    total_generation_time = 0.0
    total_generated_tokens = 0
    reference_confidence_data = None
    
    os.makedirs(args.log_dir, exist_ok=True)
    
    if args.decoding_strategy == 'threshold':
        log_file_base = f"GPQA_osdt_bs{args.batch_size}_{args.dynamic_mode}_{args.decoding_strategy}_{args.threshold_metric}_cap{args.threshold_cap}_eps{args.epsilon_ratio}_seed{current_seed}.log"
    else: # factor
        log_file_base = f"GPQA_osdt_factor_f{args.decoding_factor}_seed{current_seed}.log"

    log_file_name = os.path.join(args.log_dir, log_file_base)

    print(f"Starting evaluation on {len(dataset)} problems...")

    with open(log_file_name, 'w', encoding='utf-8') as log_f:
        log_f.write(f"Log for GPQA Main Evaluation with {model_name} (OSDT)\n")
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
            batch_correct_letters = []
            batch_option_letters = []

            for j in range(current_batch_size):
                problem_text = batch_items['Question'][j]
                reference_answer_raw = batch_items['Correct Answer'][j]
                incorrect_answers_list = []
                if 'Incorrect Answer 1' in batch_items and batch_items['Incorrect Answer 1'][j]:
                    incorrect_answers_list.append(batch_items['Incorrect Answer 1'][j])
                if 'Incorrect Answer 2' in batch_items and batch_items['Incorrect Answer 2'][j]:
                    incorrect_answers_list.append(batch_items['Incorrect Answer 2'][j])
                if 'Incorrect Answer 3' in batch_items and batch_items['Incorrect Answer 3'][j]:
                    incorrect_answers_list.append(batch_items['Incorrect Answer 3'][j])

                formatted_prompt, correct_option_letter, option_letters = create_mcq_prompt_and_answer(
                    problem_text, 
                    reference_answer_raw, 
                    incorrect_answers_list
                )
                batch_prompts.append(formatted_prompt)
                batch_correct_letters.append(correct_option_letter)
                batch_option_letters.append(option_letters)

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

                    # Generate for the whole batch using dynamic thresholds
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
                        # Kwargs for dynamic generation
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
                
                model_output_texts = tokenizer.batch_decode(output_only_ids, skip_special_tokens=True)

                log_f.write(f"{current_problem_header}\n")
                log_f.write(f"Batch Time Taken: {generation_time_taken:.2f}s, Tokens/s: {tokens_per_second:.2f}\n")

                for j in range(current_batch_size):
                    model_output_text = model_output_texts[j]
                    correct_option_letter = batch_correct_letters[j]
                    option_letters = batch_option_letters[j]

                    extracted_model_answer = extract_model_answer_gpqa(model_output_text, option_letters)
                    is_correct = (extracted_model_answer == correct_option_letter)
                    result_status = "CORRECT" if is_correct else "INCORRECT"
                    if is_correct:
                        correct_answers += 1
                    
                    problem_num = i + j + 1
                    print(f"  Problem {problem_num}: Extracted '{extracted_model_answer}', Correct '{correct_option_letter}' -> {result_status}")

                    log_f.write(f"  Problem {problem_num}: Result: {result_status}, Extracted: '{extracted_model_answer}', Correct: '{correct_option_letter}'\n")
                    log_f.write(f"    Raw Output: {model_output_text.replace(chr(10), ' ')}\n") # Replace newline for cleaner log
                
                log_f.write("\n")

            except Exception as e:
                error_message = f"Error during generation or processing for batch starting at problem {i+1}: {e}"
                print(error_message)
                log_f.write(f"{current_problem_header}\n")
                log_f.write(f"ERROR: {error_message}\n")
                import traceback
                log_f.write(f"Traceback:\n{traceback.format_exc()}\n\n")

            log_f.flush()

        if total_questions > 0:
            accuracy = (correct_answers / total_questions) * 100
            avg_tokens_per_second = total_generated_tokens / total_generation_time if total_generation_time > 0 else 0
            
            summary_header = "\n--- Evaluation Complete ---"
            summary_total = f"Total Questions: {total_questions}"
            summary_correct = f"Correct Answers: {correct_answers}"
            summary_accuracy = f"Accuracy: {accuracy:.2f}%"
            summary_time = f"Total Generation Time: {total_generation_time:.2f}s"
            summary_tokens_s = f"Average Tokens/s: {avg_tokens_per_second:.2f}"
            
            print(summary_header)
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LLaDA model with OSDT on GPQA Main dataset.")
    parser.add_argument("--start_seed", type=int, default=5, help="The starting seed number for evaluation runs.")
    parser.add_argument("--num_runs", type=int, default=1, help="The number of consecutive seeds to evaluate.")
    parser.add_argument("--batch_size", type=int, default=25, help="Number of problems to process in a single batch.")
    parser.add_argument("--log_dir", type=str, default="../../../Results/llada/results_osdt/GPQA", help="Directory to save log files.")
    parser.add_argument("--dataset_path", type=str, default="../../../gpqa_dataset/gpqa_main.csv", help="Path to the GPQA Main CSV file.")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of problems to evaluate for faster testing.")
    
    # OSDT parameters
    parser.add_argument("--dynamic_mode", type=str, default="block", choices=['block', 'step_block'], help="Strategy for dynamic thresholds.")
    parser.add_argument("--decoding_strategy", type=str, default="threshold", choices=['threshold', 'factor'], help="Decoding strategy to use.")
    parser.add_argument("--threshold_metric", type=str, default="minimum_whiskers", choices=['average', 'q1', 'q2', 'q3', 'minimum_whiskers'], help="Metric to compute threshold from reference.")
    parser.add_argument("--decoding_factor", type=float, default=1.0, help="Fixed factor value for the 'factor' decoding strategy.")
    parser.add_argument("--threshold_cap", type=float, default=0.9, help="Maximum value for the confidence threshold.")
    parser.add_argument("--epsilon_ratio", type=float, default=0.05, help="Ratio of the threshold to use as an epsilon tolerance.")

    # Generation parameters
    parser.add_argument("--steps", type=int, default=128, help="Number of generation steps for data collection.")
    parser.add_argument("--gen_length", type=int, default=128, help="Max new tokens to generate.")
    parser.add_argument("--block_length", type=int, default=64, help="Block length for generation.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--cfg_scale", type=float, default=0.0, help="CFG scale.")
    parser.add_argument("--remasking", type=str, default="low_confidence", choices=['none', 'zeros', 'low_confidence'], help="Remasking strategy.")

    args = parser.parse_args()

    if args.num_runs <= 0:
        print("Error: --num_runs must be a positive integer.")
    else:
        for i in range(args.num_runs):
            current_seed = args.start_seed + i
            print(f"\n===== Starting Evaluation for Seed: {current_seed} ({i+1}/{args.num_runs}) =====\n")
            evaluate_gpqa_main(current_seed, args)
            print(f"\n===== Completed Evaluation for Seed: {current_seed} ({i+1}/{args.num_runs}) =====\n") 