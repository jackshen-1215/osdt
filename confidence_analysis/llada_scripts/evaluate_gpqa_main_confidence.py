import torch
import re
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset, DatasetDict, Dataset
from generate_confidence import generate
import argparse
import time
import os
import numpy as np
import random

# New MCQ Helper Function
def create_mcq_prompt_and_answer(question: str, correct_answer_text: str, incorrect_answer_texts: list[str]):
    """
    Creates a multiple-choice question prompt and identifies the correct option letter.
    Options are shuffled. Handles variable number of incorrect answers.
    Returns: (formatted_prompt, correct_option_letter, list_of_all_option_letters)
    """
    options = [correct_answer_text] + [ans for ans in incorrect_answer_texts if ans] # Filter out empty incorrect answers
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
    """
    Extracts a potential answer letter (A, B, C, D, etc.) from the model's free-form text output.
    valid_letters: list of uppercase letters representing valid options for the current question (e.g., ['A', 'B', 'C']).
    """
    if not text:
        return ""
    text = text.strip()
    
    # Dynamically create regex pattern for valid letters
    # e.g., if valid_letters is ['A', 'B', 'C'], pattern part is "([A-C])"
    if not valid_letters: # Should not happen if called correctly
        return ""
    letter_pattern_group = f"([{valid_letters[0]}-{valid_letters[-1]}])" # Assumes contiguous letters like A,B,C

    # 1. Look for explicit statements like "The correct option is A" or "The answer is B."
    explicit_patterns = [
        r"(?:the\s+(?:final\s+)?answer\s+is|the\s+correct\s+option\s+is|the\s+choice\s+is)\s*:?\s*" + letter_pattern_group + r"(?:\b|[.])",
        r"\b(?:(?:answer|option|letter)\s+)?is\s+" + letter_pattern_group + r"\b" # "is A", "answer is A"
    ]
    for pat_str in explicit_patterns:
        match = re.search(pat_str, text, re.IGNORECASE)
        if match:
            extracted = match.group(1).upper()
            if extracted in valid_letters: return extracted

    # 2. Look for a single letter (from valid_letters) that might be presented as a list item or a concluding statement.
    #    Examples: "A.", "A)", "A ", "A\n" or just "A" at the very end.
    #    Prefer letters at the end of the string or lines.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        last_line = lines[-1]
        # Try to match "A", "A.", "A)", "(A)" etc. as the entire last line.
        # Regex: optional '(', then a valid letter, then optional ')', '.', ','
        m = re.fullmatch(r"\(?" + letter_pattern_group + r"\)?\.?,?", last_line, re.IGNORECASE)
        if m:
            extracted = m.group(1).upper()
            if extracted in valid_letters: return extracted
        
        # If last line is "Option A" or "Choice A"
        m = re.fullmatch(r"(?:option|choice|answer|letter)\s+" + letter_pattern_group, last_line, re.IGNORECASE)
        if m:
            extracted = m.group(1).upper()
            if extracted in valid_letters: return extracted

    # 3. A single valid letter at the very end of the text.
    m = re.search(r"\b" + letter_pattern_group + r"\.?$", text.strip(), re.IGNORECASE)
    if m:
        extracted = m.group(1).upper()
        if extracted in valid_letters: return extracted

    # 4. Fallback: Search for the last occurrence of a standalone valid letter in the output.
    # This is less reliable as it might pick up letters from within the explanation.
    # Only consider matches that are standalone letters.
    found_letters = re.findall(r"\b(" + letter_pattern_group[1:-1] + r")\b", text, re.IGNORECASE) # Use [A-C] not ([A-C])
    if found_letters:
        last_letter = found_letters[-1].upper()
        if last_letter in valid_letters:
            return last_letter
            
    return "" # Return empty string if no clear valid letter is identified


def parse_gpqa_value(s: str, valid_option_letters: list[str]) -> str:
    """
    Parses an extracted string to a normalized option letter (A, B, C, D, etc.).
    Returns the uppercase valid option letter if found, otherwise an empty string.
    """
    s_clean = s.strip().upper()
    if s_clean in valid_option_letters:
        return s_clean
    return ""

def are_answers_equal_gpqa(model_answer_str: str, reference_option_letter: str, valid_option_letters: list[str]) -> bool:
    """
    Compares the model's extracted answer letter with the reference answer letter for GPQA MCQ.
    reference_option_letter is the known correct letter (e.g., "A").
    valid_option_letters is the list of possible option letters for the question (e.g., ["A", "B", "C"]).
    """
    # model_answer_str is the raw extracted string from extract_model_answer_gpqa
    # It needs to be parsed/validated against valid_option_letters
    
    # The extract_model_answer_gpqa should ideally return only valid letters or empty.
    # So, model_answer_str here should be an uppercase valid letter or empty.
    parsed_model_answer = model_answer_str # Assuming extract_model_answer_gpqa now returns pre-validated letter or ""

    # Ensure reference is a single uppercase letter and is valid for this question.
    # This should be guaranteed by how reference_option_letter is generated.
    normalized_ref = reference_option_letter.strip().upper()
    if normalized_ref not in valid_option_letters:
        print(f"Warning: Internal error - Reference option letter '{normalized_ref}' is not in valid options {valid_option_letters}")
        return False # Should not happen if reference is correctly set up

    return parsed_model_answer == normalized_ref


def evaluate_gpqa_main(seed_num: int, log_dir: str):
    """
    Evaluates the LLaDA Instruct model on the GPQA Main dataset using an MCQ format.
    """
    overall_start_time = time.time() # Add overall timer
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

    print("Loading GPQA Main dataset from local CSV file...")
    try:
        # Load dataset from local CSV
        dataset_obj = load_dataset('csv', data_files='../../gpqa_dataset/gpqa_main.csv')
        
        # When loading from CSV, it typically creates a 'train' split.
        if isinstance(dataset_obj, DatasetDict):
            if 'train' in dataset_obj:
                dataset = dataset_obj['train']
            else:
                # Try to get the first available split if 'train' is not present (unlikely for CSV)
                available_splits = list(dataset_obj.keys())
                if not available_splits:
                    print("Error: Dataset loaded from CSV as DatasetDict, but it's empty.")
                    return
                print(f"Warning: 'train' split not found in CSV load. Using first available split: {available_splits[0]}")
                dataset = dataset_obj[available_splits[0]]
        elif isinstance(dataset_obj, Dataset):
            dataset = dataset_obj # Loaded directly as a Dataset object (less common for load_dataset with csv file path)
        else:
            print(f"Error: Loaded dataset from CSV is of unexpected type: {type(dataset_obj)}")
            return

    except Exception as e:
        print(f"Failed to load GPQA Main dataset from ./gpqa_dataset/gpqa_main.csv: {e}")
        print("Please ensure the file './gpqa_dataset/gpqa_main.csv' exists in the correct location and is a valid CSV file.")
        return
    
    print(f"GPQA Main dataset loaded. Number of problems: {len(dataset)}")
    # print("Available fields:", dataset.column_names) # e.g. ['Question', 'Correct Answer', ...]

    correct_answers = 0
    total_questions = 0
    total_generation_time = 0.0
    total_generated_tokens = 0

    # This will store the block-level confidence data for all problems
    all_problems_block_confidences = []

    # Generation parameters (can be tuned, copied from other scripts for consistency)
    gen_params = {
        'steps': 128,
        'gen_length': 128,
        'block_length': 64,
        'temperature': 0.0, # Use non-zero temperature for stochasticity
        'cfg_scale': 0.0,
        'remasking': 'low_confidence',
        'mask_id': tokenizer.mask_token_id if hasattr(tokenizer, 'mask_token_id') and tokenizer.mask_token_id is not None else 126336
    }

    os.makedirs(log_dir, exist_ok=True)
    log_file_name = os.path.join(log_dir, f"GPQA-main_seed{seed_num}_s{gen_params['steps']}_g{gen_params['gen_length']}_b{gen_params['block_length']}_LLaDA-8B-Instruct.log")
    confidence_data_file_name = os.path.join(log_dir, f"GPQA-main_seed{seed_num}_s{gen_params['steps']}_g{gen_params['gen_length']}_b{gen_params['block_length']}_LLaDA-8B-Instruct_confidences.npz")

    print(f"Starting evaluation on {len(dataset)} problems...")

    with open(log_file_name, 'w', encoding='utf-8') as log_f:
        log_f.write(f"Log for GPQA Main Evaluation with {model_name} (Confidence Analysis)\n")
        log_f.write(f"GPU: {gpu_name}\n")
        log_f.write(f"Seed: {seed_num}\n")
        log_f.write(f"Generation parameters: {gen_params}\n\n")
        log_f.flush()

        for i, item in enumerate(dataset):
            total_questions += 1
            problem_text = item['Question']
            reference_answer_raw = item['Correct Answer']
            
            # Gather all incorrect answers from the item
            incorrect_answers_list = []
            if 'Incorrect Answer 1' in item and item['Incorrect Answer 1']:
                incorrect_answers_list.append(item['Incorrect Answer 1'])
            if 'Incorrect Answer 2' in item and item['Incorrect Answer 2']:
                incorrect_answers_list.append(item['Incorrect Answer 2'])
            if 'Incorrect Answer 3' in item and item['Incorrect Answer 3']:
                incorrect_answers_list.append(item['Incorrect Answer 3'])

            current_problem_header = f"--- Processing problem {i+1}/{len(dataset)} ---"
            print(f"\n{current_problem_header}")

            # Create the full MCQ prompt
            formatted_prompt, correct_option_letter, option_letters = create_mcq_prompt_and_answer(
                problem_text, 
                reference_answer_raw, 
                incorrect_answers_list
            )
            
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
                
                extracted_model_answer = extract_model_answer_gpqa(model_output_text, option_letters)
                is_correct = are_answers_equal_gpqa(extracted_model_answer, correct_option_letter, option_letters)
                
                result_status = "CORRECT" if is_correct else "INCORRECT"
                if is_correct:
                    correct_answers += 1
                
                print(f"Extracted Model Answer: '{extracted_model_answer}'")
                print(f"Reference Answer: '{correct_option_letter}'")
                print(f"Result: {result_status}")

                log_f.write(f"{current_problem_header}\n")
                log_f.write(f"Result: {result_status}\n")
                log_f.write(f"Extracted: '{extracted_model_answer}', Correct: '{correct_option_letter}'\n")
                log_f.write(f"Time Taken: {generation_time_taken:.2f}s, Tokens/s: {tokens_per_second:.2f}\n")

                # Log and store confidence scores for this problem
                all_problems_block_confidences.append(block_step_confidences)
                log_f.write("Block-level Confidence Averages:\n")
                for block_idx, block_data in enumerate(block_step_confidences):
                    all_block_confs = [conf for step_confs in block_data for conf in step_confs]
                    if all_block_confs:
                        avg_conf = np.mean(all_block_confs)
                        log_f.write(f"  - Block {block_idx}: {avg_conf:.4f}\n")

                log_f.write(f"--- Formatted MCQ Prompt ---\n{formatted_prompt}\n")
                log_f.write(f"--- Raw Model Output ---\n{model_output_text}\n\n")

                if result_status == "INCORRECT":
                    if not extracted_model_answer:
                        reason = "Reason: Model answer extraction failed (empty)."
                        print(reason)
                        log_f.write(f"{reason}\n")

            except Exception as e:
                generation_end_time = time.time() # Ensure time is captured if error happens mid-way
                generation_time_taken = generation_end_time - generation_start_time
                
                error_message = f"Error during generation or processing for problem {i+1}: {e}"
                print(error_message)
                log_f.write(f"{current_problem_header}\n")
                log_f.write(f"ERROR: {error_message}\n")
                # Log traceback for debugging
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
    parser = argparse.ArgumentParser(description="Evaluate LLaDA model on GPQA Main dataset.")
    parser.add_argument("--start_seed", type=int, default=5, help="The starting seed number for evaluation runs.")
    parser.add_argument("--num_runs", type=int, default=1, help="The number of consecutive seeds to evaluate.")
    parser.add_argument("--log_dir", type=str, default="../../Results/llada/results_baseline/confidence_analysis/GPQA_Main_confidence_analysis", help="Directory to save log files.")
    args = parser.parse_args()

    if args.num_runs <= 0:
        print("Error: --num_runs must be a positive integer.")
    else:
        for i in range(args.num_runs):
            current_seed = args.start_seed + i
            print(f"\n===== Starting Evaluation for Seed: {current_seed} ({i+1}/{args.num_runs}) =====\n")
            evaluate_gpqa_main(current_seed, args.log_dir)
            print(f"\n===== Completed Evaluation for Seed: {current_seed} ({i+1}/{args.num_runs}) =====\n") 