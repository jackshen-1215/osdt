import torch
import re
from transformers import AutoTokenizer
from datasets import load_dataset, DatasetDict, Dataset
import argparse
import time
import os
import numpy as np
import random
import sys

from generate import generate
from model.modeling_llada import LLaDAModelLM as AutoModel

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

def evaluate_gpqa_main(seed_num: int, log_dir: str, threshold: float):
    """Evaluates LLaDA on GPQA using standard Parallel method."""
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
    print("Loading GPQA Main dataset from '../gpqa_dataset/gpqa_main.csv'...")
    dataset = load_dataset('csv', data_files='../gpqa_dataset/gpqa_main.csv')['train']
    print(f"GPQA Main dataset loaded. Number of problems: {len(dataset)}")
    
    correct_answers = 0
    total_questions = 0
    total_generation_time = 0.0
    total_generated_tokens = 0
    total_nfe = 0

    gen_params = {
        'steps': 128,
        'gen_length': 128,
        'block_length': 64,
        'temperature': 1.0,
        'remasking': 'low_confidence',
        'mask_id': tokenizer.mask_token_id or 126336,
        'threshold': threshold
    }

    os.makedirs(log_dir, exist_ok=True)
    log_file_name = os.path.join(log_dir, f"GPQA-main_Parallel_seed{seed_num}_t{threshold}.log")
    print(f"Starting evaluation on {len(dataset)} problems (Parallel method)...")

    with open(log_file_name, 'w', encoding='utf-8') as log_f:
        log_f.write(f"Log for GPQA Main Evaluation (Parallel Method)\n")
        log_f.write(f"GPU: {gpu_name}\n")
        log_f.write(f"Seed: {seed_num}\nParams: {gen_params}\n\n")

        for i, item in enumerate(dataset):
            total_questions += 1
            incorrect_answers = [item.get(f'Incorrect Answer {j}') for j in range(1, 4)]
            formatted_prompt, correct_letter, option_letters = create_mcq_prompt_and_answer(item['Question'], item['Correct Answer'], incorrect_answers)
            
            log_f.write(f"--- Processing problem {i+1}/{len(dataset)} ---\n")
            print(f"\n--- Processing problem {i+1}/{len(dataset)} ---")
            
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
            extracted_answer = extract_model_answer_gpqa(model_output_text, option_letters)

            is_correct = (extracted_answer == correct_letter)
            if is_correct:
                correct_answers += 1
            
            log_f.write(f"Result: {'CORRECT' if is_correct else 'INCORRECT'}\n")
            log_f.write(f"Extracted: '{extracted_answer}', Correct: '{correct_letter}'\n")
            log_f.write(f"Time Taken: {time_taken:.2f}s, Tokens/s: {tokens_per_second:.2f}, NFE: {nfe}\n\n")
            print(f"Result: {'CORRECT' if is_correct else 'INCORRECT'}")
            print(f"Extracted: '{extracted_answer}', Correct: '{correct_letter}'")
            print(f"Time Taken: {time_taken:.2f}s, Tokens/s: {tokens_per_second:.2f}, NFE: {nfe}")
            log_f.flush()

        summary_header = "\n--- Evaluation Complete ---"
        accuracy = (correct_answers / total_questions) * 100 if total_questions > 0 else 0
        avg_nfe = total_nfe / total_questions if total_questions > 0 else 0
        avg_tokens_per_second = total_generated_tokens / total_generation_time if total_generation_time > 0 else 0

        print(summary_header)
        print(f"Total Questions: {total_questions}")
        print(f"Correct Answers: {correct_answers}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Total Generation Time: {total_generation_time:.2f}s")
        print(f"Average NFE: {avg_nfe:.2f}")
        print(f"Average Tokens/s: {avg_tokens_per_second:.2f}")

        log_f.write(f"{summary_header}\n")
        log_f.write(f"Total Questions: {total_questions}\n")
        log_f.write(f"Correct Answers: {correct_answers}\n")
        log_f.write(f"Accuracy: {accuracy:.2f}%\n")
        log_f.write(f"Total Generation Time: {total_generation_time:.2f}s\n")
        log_f.write(f"Average NFE: {avg_nfe:.2f}\n")
        log_f.write(f"Average Tokens/s: {avg_tokens_per_second:.2f}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate on GPQA with standard Parallel method.")
    parser.add_argument("--start_seed", type=int, default=0)
    parser.add_argument("--num_runs", type=int, default=1)
    parser.add_argument("--log_dir", type=str, default="../Results/results_fast_dllm/GPQA_Main/GPQA_Parallel")
    parser.add_argument("--threshold", type=float, default=0.9, help="Confidence threshold.")
    args = parser.parse_args()
    for i in range(args.num_runs):
        evaluate_gpqa_main(args.start_seed + i, args.log_dir, args.threshold)