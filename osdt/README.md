# OSDT Core: One-Shot Dynamic Thresholding for Diffusion Language Models

This directory contains the primary source code for OSDT, the One-Shot Dynamic Thresholding method.

OSDT calibrates per-block or per-step-block confidence thresholds on a single sequence and reuses them across a dataset, improving the accuracy–throughput trade-off for masked diffusion LMs (e.g., LLaDA-8B).

---

## Contents

- `llada_generate_osdt.py`: Core generation utilities implementing OSDT
  - Modes: `block` or `step_block`
  - Threshold metrics: `average`, `q1`, `q2` (median), `q3`, `minimum_whiskers`
  - Controls: `threshold_cap` (κ), `epsilon_ratio` (ε), `decoding_strategy` = `threshold` or `factor`
- `evaluate_gsm8k_osdt.py`: OSDT evaluation on GSM8K
- `evaluate_gpqa_main_osdt.py`: OSDT evaluation on GPQA Main
- `evaluate_humaneval_osdt.py`: OSDT evaluation on HumanEval
- `run_all_evals.sh`: Convenience script to launch all three benchmarks
- `run_hyperparameter_sweep.py`: Grid search over OSDT hyperparameters
- `calculate_osdt_thresholds.py`: One-shot threshold calculator
- `sanitize.py`: Utility for safe code execution on HumanEval

---

## Installation

Use the repository-level environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
```

Log in to Hugging Face if needed for datasets/models:

```bash
huggingface-cli login
```

---

## Recommended settings

- GPQA: `dynamic_mode=step_block`, `threshold_metric=q2`, `threshold_cap=0.75`, `epsilon_ratio=0.20`
- GSM8K: `dynamic_mode=block`, `threshold_metric=q1`, `threshold_cap=0.75`, `epsilon_ratio=0.20`
- HumanEval: `dynamic_mode=block`, `threshold_metric=q1`, `threshold_cap=0.80`, `epsilon_ratio=0.10`

---

## Quick start

- Easiest (runs all three benchmarks with recommended settings; requires ≥3 GPUs):

```bash
bash run_all_evals.sh
```

- To run a single benchmark instead, use one of the commands below. Each script performs one-shot calibration on the first problem, then applies dynamic thresholds to subsequent inputs.

- GPQA Main:

```bash
python evaluate_gpqa_main_osdt.py \
  --batch_size 1 \
  --dynamic_mode step_block \
  --threshold_metric q2 \
  --threshold_cap 0.75 \
  --epsilon_ratio 0.20 \
  --gen_length 128 \
  --block_length 64 \
  --steps 128 \
  --dataset_path ../gpqa_dataset/gpqa_main.csv
```

- GSM8K:

```bash
python evaluate_gsm8k_osdt.py \
  --batch_size 1 \
  --dynamic_mode block \
  --threshold_metric q1 \
  --threshold_cap 0.75 \
  --epsilon_ratio 0.20 \
  --gen_length 256 \
  --block_length 8 \
  --steps 256
```

- HumanEval:

```bash
python evaluate_humaneval_osdt.py \
  --batch_size 1 \
  --dynamic_mode block \
  --threshold_metric q1 \
  --threshold_cap 0.80 \
  --epsilon_ratio 0.10 \
  --gen_length 512 \
  --block_length 32 \
  --steps 512
```

---

## Utility: One-shot threshold calculator

Compute and print thresholds for a given benchmark and metric. This is purely for any reader's convenience to quickly test and see a specific threshold for themselves:

```bash
python calculate_osdt_thresholds.py \
  --benchmark_name gsm8k \
  --dynamic_mode block \
  --threshold_metric q1 \
  --threshold_cap 0.75 \
  --epsilon_ratio 0.20 \
  --gen_length 256 --block_length 8 --steps 256
```
