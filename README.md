# OSDT: One-Shot Dynamic Thresholding for Diffusion Language Models

This repository provides the open-source code accompanying the NeurIPS 2025 Workshop paper:

- Beyond Static Cutoffs: One-Shot Dynamic Thresholding for Diffusion Language Models (OSDT) — Jucheng Shen, Yeonju Ro  
  Paper: https://arxiv.org/pdf/2511.02077

OSDT is a training-free, dataset-aware decoding scheme for masked diffusion language models (e.g., LLaDA-8B). It calibrates confidence thresholds on a single sequence and reuses them across the dataset, improving the accuracy–throughput trade-off on GPQA, GSM8K, and HumanEval by dynamically adapting thresholds at block or step-block granularity.

---

## Comparative results

![Comparative results (Table 1)](./assets/eval.png)

---

For usage details, see `osdt/README.md` (core OSDT), `confidence_analysis/README.md` (confidence tools), and `fast_dllm/README.md` (baselines).

---

## Confidence patterns

![Step–block confidence (Fig. 1)](./assets/conf.png)

![Cosine similarity across questions (Fig. 2)](./assets/cos_sim_step_block.png)

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

---

## Where is the main implementation?

The primary OSDT source lives in `osdt/`. See `osdt/README.md` for:
- Detailed usage for GPQA, GSM8K, HumanEval
- Recommended defaults from the paper (dynamic mode, metric, cap κ, slack ε)
- Utility scripts (hyperparameter sweep, one-shot threshold calculator)

---

## Citation

If you find this repository useful, please consider citing:

```bibtex
@misc{shen2025staticcutoffsoneshotdynamic,
      title={Beyond Static Cutoffs: One-Shot Dynamic Thresholding for Diffusion Language Models}, 
      author={Jucheng Shen and Yeonju Ro},
      year={2025},
      eprint={2511.02077},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2511.02077}, 
}
```
