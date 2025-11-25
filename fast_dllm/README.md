# Fast-dLLM Baselines (parallel decoding only, no cache)

Minimal scripts to reproduce Fast-dLLM fixed-threshold baselines on LLaDA-8B-Instruct for GPQA, GSM8K, and HumanEval.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
huggingface-cli login  # if needed for models/datasets
```

Notes:
- Uses model `GSAI-ML/LLaDA-8B-Instruct` (trust_remote_code, bfloat16).
- Default confidence threshold is `0.9` (change via `--threshold`).
- Logs are saved to `--log_dir`.

---

## Run evaluations

Each script supports:
- `--start_seed` (default 0), `--num_runs` (default 1)
- `--log_dir` to choose output directory
- `--threshold` to set the fixed global cutoff

### GPQA (Main)
Requires the CSV dataset at `../../gpqa_dataset/gpqa_main.csv` (default path used by the script).

```bash
cd fast_dllm
python evaluate_gpqa_main_parallel.py \
  --threshold 0.9 \
  --log_dir ../Results/results_fast_dllm/GPQA_Main/GPQA_Parallel
```

### GSM8K

```bash
cd fast_dllm
python evaluate_gsm8k_parallel.py \
  --threshold 0.9 \
  --log_dir ../Results/results_fast_dllm/GSM8K/GSM8K_Parallel
```

### HumanEval

```bash
cd fast_dllm
python evaluate_humaneval_parallel.py \
  --threshold 0.9 \
  --log_dir ../Results/results_fast_dllm/HumanEval/HumanEval_Parallel
```

---

## Fast-dLLM hyperparameters used in our paper's eval
- GPQA: steps=128, gen_length=128, block_length=64
- GSM8K: steps=256, gen_length=256, block_length=8
- HumanEval: steps=512, gen_length=512, block_length=32

You can modify these directly in the scripts if needed.


