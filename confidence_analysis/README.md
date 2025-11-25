# Confidence Analysis for Diffusion Language Models (LLaDA)

This directory provides scripts to compute and visualize confidence patterns that motivate One-Shot Dynamic Thresholding (OSDT). The visualizations reproduce the paper’s core observations: structured inverted U-shaped confidence over blocks/steps and near-identical confidence trajectories across inputs indicated by high cosine similarity.

---

## What’s here

- `llada_scripts/`
  - `evaluate_gsm8k_confidence.py`
  - `evaluate_gpqa_main_confidence.py`
  - `evaluate_humaneval_confidence.py`
  - `generate_confidence.py`
  - `sanitize.py`
  
  These evaluation scripts run the model and export confidence logs as `.npz` files. The expected key in the saved file is `all_problems_block_confidences`, structured as a nested list per problem → block → step → confidence values.

- Visualization
  - `visualize_block_confidence.py`: Per-block confidence curve with a piecewise cubic fit (note: this is not used in paper for conciseness as it overlaps with step_block's observations but comes with lower granularity).
  - `visualize_step_confidence.py`: Step–block heatmap as fig.1 in the paper.
  - `visualize_confidence_similarity_across_questions.py`: Cosine similarity heatmaps across questions, at block and step–block granularity as fig.2 in the paper.

---

## Expected NPZ format

- Input files to the visualization scripts should contain:
  - `all_problems_block_confidences`: list-like structure where
    - `all_problems_block_confidences[p][b][s]` is a list of confidence scores for problem `p`, block `b`, step `s`.

These are produced by the scripts in `llada_scripts/`.

---

## Generate confidence NPZs

Run the evaluation scripts under `llada_scripts/` to produce `.npz` logs. Each script has `--help` for details.

Examples:

```bash
# GPQA (CSV path required by the evaluator)
python llada_scripts/evaluate_gpqa_main_confidence.py --help

# GSM8K
python llada_scripts/evaluate_gsm8k_confidence.py --help

# HumanEval
python llada_scripts/evaluate_humaneval_confidence.py --help
```

Typical outputs are named like:
```
<BENCHMARK>_seed<SEED>_s<steps>_g<gen_length>_b<block_length>_<MODEL>_confidences.npz
```

---

## Visualizations

All plots accept the NPZ path and a model name string for labeling.

1) Blockwise confidence curve (not used in the paper)

```bash
python visualize_block_confidence.py \
  /path/to/<BENCHMARK>_..._confidences.npz \
  --model_name LLaDA-8B-Instruct \
  --metric minimum_whiskers \
  --output_file ./block_confidence.png
```

Metrics: `average`, `q1`, `q2` (median), `q3`, `minimum_whiskers`.

2) Step–block heatmap (fig.1 in the paper)

```bash
python visualize_step_confidence.py \
  /path/to/<BENCHMARK>_..._confidences.npz \
  --model_name LLaDA-8B-Instruct \
  --metric minimum_whiskers \
  --output_file ./step_block_heatmap.png \
  --normalize   # optional: normalize per block for better contrast
```

3) Confidence cosine similarity across questions (fig.2 in the paper)

```bash
python visualize_confidence_similarity_across_questions.py \
  /path/to/<BENCHMARK>_..._confidences.npz \
  --model_name LLaDA-8B-Instruct \
  --output_file_base ./similarity_plot
```

---

## Notes and tips

- The “minimum_whiskers” metric (Q1 − 1.5 × IQR) is often useful for robust low-confidence characterization. In the paper, we used q1 and q2 as they produced the best accuracy-speed tradeoff indicated by the results of the hyperparameter sweep.
- Use `--normalize` in step–block heatmaps to emphasize intra-block trends when absolute confidence magnitudes vary across blocks.
- Ensure that your NPZ is generated with the expected key `all_problems_block_confidences`; otherwise the visualization scripts will exit with a helpful error.