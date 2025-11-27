# OSDT: One-Shot Dynamic Thresholding for Diffusion Language Models

⭐ OSDT teaches masked diffusion LMs to decode adaptively with one-shot, data-aware calibration — improving the accuracy–throughput trade-off on GPQA, GSM8K, HumanEval, and potentially many more.

[![arXiv](https://img.shields.io/badge/arXiv-2511.02077-b31b1b.svg)](https://arxiv.org/abs/2511.02077)

[**Jucheng (Jack) Shen**](https://jackshen-1215.github.io/)<sup>1</sup>, [**Yeonju Ro**](https://sites.google.com/view/hey-yeonju)<sup>2</sup>

<sup>1</sup> Rice University  
<sup>2</sup> The University of Texas at Austin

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

Recommended: Python 3.10 or 3.11 (PyTorch/flash-attn support is best on these).

```bash
python3.11 -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install --upgrade pip

# 1) Install PyTorch matching your CUDA from `nvidia-smi`
#    Pick ONE of the following (or the CPU-only wheel):
# CUDA 12.6:
# pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126
# CUDA 12.4:
# pip install torch==2.7.1+cu124 --index-url https://download.pytorch.org/whl/cu124
# CUDA 12.1:
# pip install torch==2.7.1+cu121 --index-url https://download.pytorch.org/whl/cu121
# CPU only (no NVIDIA GPU):
# pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu

# 2) Install flash-attn (prebuilt for Torch 2.7.* / CUDA 12.*)
pip install --no-build-isolation "flash-attn==2.8.1"

# 3) Install remaining dependencies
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
