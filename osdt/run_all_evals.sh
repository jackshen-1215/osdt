#!/bin/bash
#
# This script runs the OSDT evaluation for GPQA, GSM8K, and HumanEval simultaneously.
#
# IMPORTANT: This script is designed for a machine with at least 3 GPUs.
# It assigns each evaluation to a different GPU to prevent out-of-memory errors.
# - GPQA -> GPU 0
# - GSM8K -> GPU 1
# - HumanEval -> GPU 2
#
# The output of each script is redirected to a separate log file in this directory.

# --- OSDT Configuration ---
# Batch size shared across benchmarks (can change if desired)
export BATCH_SIZE=1

# Recommended settings derived from previous hyperparameter sweeps, please refer to fig.3-5 in our paper for more details:
# - GPQA: dynamic_mode=step_block, threshold_metric=q2, threshold_cap=0.75, epsilon_ratio=0.20
# - GSM8K: dynamic_mode=block,      threshold_metric=q1, threshold_cap=0.75, epsilon_ratio=0.20
# - HumanEval: dynamic_mode=block,  threshold_metric=q1, threshold_cap=0.80, epsilon_ratio=0.10
export GPQA_DYNAMIC_MODE="step_block"
export GPQA_THRESHOLD_METRIC="q2"
export GPQA_THRESHOLD_CAP=0.75
export GPQA_EPSILON_RATIO=0.20

export GSM8K_DYNAMIC_MODE="block"
export GSM8K_THRESHOLD_METRIC="q1"
export GSM8K_THRESHOLD_CAP=0.75
export GSM8K_EPSILON_RATIO=0.20

export HUMANEVAL_DYNAMIC_MODE="block"
export HUMANEVAL_THRESHOLD_METRIC="q1"
export HUMANEVAL_THRESHOLD_CAP=0.80
export HUMANEVAL_EPSILON_RATIO=0.10

# --- Log File Configuration ---
# Construct descriptive log file names per benchmark
export GPQA_LOG="gpqa_osdt_${GPQA_DYNAMIC_MODE}_${GPQA_THRESHOLD_METRIC}_cap${GPQA_THRESHOLD_CAP}_eps${GPQA_EPSILON_RATIO}_bs${BATCH_SIZE}.log"
export GSM8K_LOG="gsm8k_osdt_${GSM8K_DYNAMIC_MODE}_${GSM8K_THRESHOLD_METRIC}_cap${GSM8K_THRESHOLD_CAP}_eps${GSM8K_EPSILON_RATIO}_bs${BATCH_SIZE}.log"
export HUMANEVAL_LOG="humaneval_osdt_${HUMANEVAL_DYNAMIC_MODE}_${HUMANEVAL_THRESHOLD_METRIC}_cap${HUMANEVAL_THRESHOLD_CAP}_eps${HUMANEVAL_EPSILON_RATIO}_bs${BATCH_SIZE}.log"

# Clear previous logs if they exist
> "$GPQA_LOG"
> "$GSM8K_LOG"
> "$HUMANEVAL_LOG"

echo "Starting OSDT evaluations..."
echo "Batch Size: $BATCH_SIZE"
echo "GPQA params:       mode=$GPQA_DYNAMIC_MODE, metric=$GPQA_THRESHOLD_METRIC, cap=$GPQA_THRESHOLD_CAP, eps=$GPQA_EPSILON_RATIO"
echo "GSM8K params:      mode=$GSM8K_DYNAMIC_MODE, metric=$GSM8K_THRESHOLD_METRIC, cap=$GSM8K_THRESHOLD_CAP, eps=$GSM8K_EPSILON_RATIO"
echo "HumanEval params:  mode=$HUMANEVAL_DYNAMIC_MODE, metric=$HUMANEVAL_THRESHOLD_METRIC, cap=$HUMANEVAL_THRESHOLD_CAP, eps=$HUMANEVAL_EPSILON_RATIO"
echo "----------------------------------------------------"
echo "GPQA evaluation logs will be in: $GPQA_LOG"
echo "GSM8K evaluation logs will be in: $GSM8K_LOG"
echo "HumanEval evaluation logs will be in: $HUMANEVAL_LOG"
echo "----------------------------------------------------"


# --- Launch GPQA Evaluation on GPU 0 ---
CUDA_VISIBLE_DEVICES=0 python evaluate_gpqa_main_osdt.py \
    --batch_size "$BATCH_SIZE" \
    --dynamic_mode "$GPQA_DYNAMIC_MODE" \
    --threshold_metric "$GPQA_THRESHOLD_METRIC" \
    --threshold_cap "$GPQA_THRESHOLD_CAP" \
    --epsilon_ratio "$GPQA_EPSILON_RATIO" \
    --gen_length 128 \
    --block_length 64 \
    --steps 128 \
    > "$GPQA_LOG" 2>&1 &

# --- Launch GSM8K Evaluation on GPU 1 ---
CUDA_VISIBLE_DEVICES=1 python evaluate_gsm8k_osdt.py \
    --batch_size "$BATCH_SIZE" \
    --dynamic_mode "$GSM8K_DYNAMIC_MODE" \
    --threshold_metric "$GSM8K_THRESHOLD_METRIC" \
    --threshold_cap "$GSM8K_THRESHOLD_CAP" \
    --epsilon_ratio "$GSM8K_EPSILON_RATIO" \
    --gen_length 256 \
    --block_length 8 \
    --steps 256 \
    > "$GSM8K_LOG" 2>&1 &

# --- Launch HumanEval Evaluation on GPU 2 ---
CUDA_VISIBLE_DEVICES=2 python evaluate_humaneval_osdt.py \
    --batch_size "$BATCH_SIZE" \
    --dynamic_mode "$HUMANEVAL_DYNAMIC_MODE" \
    --threshold_metric "$HUMANEVAL_THRESHOLD_METRIC" \
    --threshold_cap "$HUMANEVAL_THRESHOLD_CAP" \
    --epsilon_ratio "$HUMANEVAL_EPSILON_RATIO" \
    --gen_length 512 \
    --block_length 32 \
    --steps 512 \
    > "$HUMANEVAL_LOG" 2>&1 &


# Wait for all background jobs to finish
echo "All evaluations launched. Waiting for completion..."
wait

echo "----------------------------------------------------"
echo "All evaluations have completed."
echo "Check the log files for results."
echo "  - GPQA: $GPQA_LOG"
echo "  - GSM8K: $GSM8K_LOG"
echo "  - HumanEval: $HUMANEVAL_LOG"
echo "----------------------------------------------------" 