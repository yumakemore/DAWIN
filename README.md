# Damped Atomic Wave Integration Neurons (DAWIN)

[![PyPI version](https://img.shields.io/pypi/v/dawin.svg)](https://pypi.org/project/dawin/)
[![Quickstart in Colab](https://img.shields.io/badge/Colab-Quickstart_%2830s%29-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/yumakemore/DAWIN/blob/main/DAWIN_Quickstart.ipynb)
[![11-Task Benchmarks in Colab](https://img.shields.io/badge/Colab-11--Task_Benchmarks-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/yumakemore/DAWIN/blob/main/DAWIN_10seed.ipynb)
[![Real Data Benchmarks in Colab](https://img.shields.io/badge/Colab-Real_Data_%28A100%29-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/yumakemore/DAWIN/blob/main/DAWIN_RealData_A100.ipynb)
[![Hugging Face Demo Space](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Spaces-blue)](https://huggingface.co/spaces/yumakemore/DAWIN-demo)
[![Hugging Face Model Card](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/yumakemore/DAWIN)
[![arXiv](https://img.shields.io/badge/arXiv-2611.30025-b31b1b.svg)](https://arxiv.org/abs/2611.30025)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24485896.svg)](https://doi.org/10.5281/zenodo.24485896)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![Triton 3.0+](https://img.shields.io/badge/Triton-3.0%2B-76B900.svg)](https://triton-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Try DAWIN in 30 Seconds (Zero Setup):** Run [`DAWIN_Quickstart.ipynb`](https://colab.research.google.com/github/yumakemore/DAWIN/blob/main/DAWIN_Quickstart.ipynb) directly in Google Colab to install `dawin`, train a continuous-time `DAWINMLP`, verify Δt-shuffling causality, and plot out-of-range horizon extrapolation—or install locally via `pip install dawin`.

Official PyTorch and Triton reference implementation for **["Damped Atomic Wave Integration Neurons (DAWIN): A Universal Primitive for Continuous-Time Spatiotemporal Learning"](https://arxiv.org/abs/2611.30025)** ([PDF](https://arxiv.org/pdf/2611.30025)) by Byunggu Yu and Justin Kim (University of the District of Columbia).

DAWIN serves as a drop-in, architecture-agnostic replacement for the conventional perceptron <code>y = σ(wᵀx + b)</code>. For each unit <i>m</i>, DAWIN combines spatial wave phase and continuous-time Zero-Order Hold (ZOH) interval scaling into an indivisible (*atomic*) complex wave packet <code>u<sub>i,m</sub></code> and integrates it into a neuron-local state <code>ψ<sub>i,m</sub> ∈ ℂ</code> via:

**u<sub>i,m</sub> = A<sub>m</sub> α<sub>m</sub>(Δt<sub>i</sub>) exp(i(k<sub>m</sub><sup>⊤</sup> x<sub>i</sub> − θ<sub>m</sub>)), &emsp; ψ<sub>i,m</sub> = exp(−(γ<sub>m</sub> + iω<sub>m</sub>)Δt<sub>i</sub>) ψ<sub>i−1,m</sub> + u<sub>i,m</sub>**

where **α<sub>m</sub>(Δt<sub>i</sub>) = 1 − e<sup>−γ<sub>m</sub>Δt<sub>i</sub></sup>** for **Δt<sub>i</sub> > 0** and **α<sub>m</sub>(0) = 1**.

---

## Drop-In Usage Example

`DAWINLinear` (and its fused CUDA kernel `TritonDAWINLinear`) replaces `nn.Linear + Activation` anywhere in a model while propagating continuous-time complex quadrature states across irregular intervals Δt<sub>i</sub>:

```python
import torch
import torch.nn as nn
from dawin import DAWINLinear

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(8, 128, 16, device=device)      # [B, L, d_in]
dt = torch.rand(8, 128, device=device) * 0.5    # irregular elapsed intervals

# --- Standard Discrete Block (ignores irregular dt) ---
# block = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 4)).to(device)
# y = block(x)

# --- Drop-In Continuous-Time Replacement (with DAWINLinear) ---
# On CUDA, DAWINLinear dispatches automatically to TritonDAWINLinear (use_triton=True by default; falls back to PyTorch on CPU)
# mode="quad" emits paired real/imaginary quadratures [B, L, 2*M] (use mode="real" for exact [B, L, M] parity)
hidden_layer = DAWINLinear(in_features=16, out_features=64, mode="quad").to(device)
out_layer = DAWINLinear(in_features=128, out_features=4, mode="real").to(device)

h = hidden_layer(x, dt)                         # [8, 128, 128]
y = out_layer(h, dt)                            # [8, 128, 4]
reg_loss = hidden_layer.laplacian_penalty()     # closed-form spatiotemporal curvature penalty

print(f"Device: {device}")
print(f"Hidden quadrature shape: {tuple(h.shape)}, Output shape: {tuple(y.shape)}")
print(f"Laplacian curvature penalty: {reg_loss.item():.6f}")
```

---

## Repository Structure

### Core Model, Kernel & Dataset Modules
* `dawin_core.py`: Drop-in `DAWINLinear` primitive with paired-real quadrature propagation, parallel associative prefix scan (`torch._higher_order_ops.associative_scan`), exact serial fallback, component ablation toggles (`none`, `undamped`, `memoryless`, `cosine_only`, `decoupled`), and closed-form spatiotemporal Laplacian curvature regularization (`laplacian_penalty()`, `compute_dawin_laplacian_loss()`).
* `dawin_triton.py`: Multi-block chunked Triton parallel associative scan kernel and custom autograd bridge supporting arbitrarily long sequences (L > 4096) in O(log L) parallel depth without materializing intermediate complex [B, L, M] tensors in HBM.
* `dawin_models.py`: Drop-in continuous-time backbones (`DAWINMLP`, `DAWINTransformer`, `DAWINGNN`) with automatic CUDA Triton dispatch (`use_triton=True`), alongside parameter-matched comparators (`MatchedReLUMLP`, `MatchedTimeTransformer`, `MatchedNeuralCDE`, `MatchedS5`, `MatchedMamba`, `MatchedGRUGNN`) and `find_matched_width` (≤ 2% parameter parity).
* `dawin_datasets.py`: Standardized data loaders, training-only normalization pipelines, and task metrics for MuJoCo irregular dynamics (`HalfCheetah-v5`, `Hopper-v5`, `Reacher-v5`, `Walker2d-v5`), PhysioNet Challenge 2012 (mask-aware mortality, mask-aware imputation, and dense WSP displacement), and ETH/UCY + JAAD trajectories.
* `dawin_diagnostics.py`: RQ3 Δt-intervention diagnostics (true, batch-shuffled Δt<sub>perm</sub>, and constant-mean Δt<sub>const</sub>), RQ4 GPU throughput/memory profiling, and 20,000-resample paired bootstrap / Holm-Bonferroni significance tests.

### Experiment Runners, Exporters & Plotting Scripts
* `run_dawin_experiments.py`: Executes 10-seed (`101`–`110`) parameter-matched sweeps for a single task with configurable `--precision` (`fp32`, `bf16`, `fp16`) and writes `.json`, `.csv`, and `.md` summaries.
* `run_all_dawin_benchmarks.py`: Orchestrates sequential 10-seed sweeps across all 11 benchmark tasks, runs the `--profile-b200` RQ4 GPU scaling suite, and automatically compiles LaTeX tables and publication figures.
* `export_dawin_latex_tables.py`: Compiles `master_benchmark_summary_<precision>.json` and `rq4_b200_scaling_<precision>.json` into venue-agnostic (`generic`, outputting `dawin_tables_<precision>.tex`) or venue-specific (`neurips`, `iclr`, `icml`) LaTeX `booktabs` tables.
* `plot_dawin_figures.py`: Renders publication-ready vector (`.pdf`) and raster (`.png`) figures for RQ1/RQ2 accuracy comparisons, RQ3 causal timing interventions, and RQ4 NVIDIA B200 GPU scaling curves.

### Verification Suites & Interactive Notebook
* `verify_dawin_harness.py`: Validates serial-vs-scan equivalence, BIBO stability under spatial outliers (‖x‖ ~ 10⁶), parameter parity, Triton-vs-PyTorch backbone gradient parity, and the end-to-end synthetic-to-LaTeX-and-figures pipeline.
* `verify_extended_comparators.py`: Validates forward shapes, parameter parity (≤ 2%), and gradient flow across all parameter-matched comparators.
* `verify_dawin_datasets.py`: Validates tensor shapes, non-negative Δt invariants, and evaluation metrics across all 11 benchmark configurations.
* `verify_triton_dawin.py`: Verifies numerical parity of the multi-block Triton kernel under `FP32`, `BF16`, and `FP16` autocast and benchmarks GPU latency.
* [`DAWIN_Quickstart.ipynb`](DAWIN_Quickstart.ipynb): Lightweight 30-second PyPI quickstart demo (`pip install dawin`) requiring no repository cloning.
* [`DAWIN_10seed.ipynb`](DAWIN_10seed.ipynb): Self-contained Jupyter/Colab notebook for interactive GPU execution and result inspection.
* [`DAWIN_RealData_A100.ipynb`](DAWIN_RealData_A100.ipynb): Google Colab A100 notebook with automatic Google Drive checkpointing for reproducing the 6 real-data 10-seed benchmarks (`Walker2d-v5`, `PhysioNet2012-*`, and `ETH_UCY_JAAD-*`).


---

## Installation & Runtime Policy

Install the core PyTorch & Triton primitive directly from PyPI:

```bash
pip install dawin
```

To reproduce the full 11-task benchmark suite, LaTeX tables, and figures from source:

```bash
git clone https://github.com/yumakemore/DAWIN.git
cd DAWIN
pip install -r requirements.txt
tar -xzf data/dawin_external_data.tar.gz
```

Following our NVIDIA B200 experimental protocol, mixed-precision runs default to `--precision bf16` with matrix-multiplication TF32 disabled (`torch.backends.cuda.matmul.allow_tf32 = False`), cuDNN TF32 enabled (`torch.backends.cudnn.allow_tf32 = True`), and FP32 accumulation retained inside the associative scan recurrence.

---

## Quickstart & Verification

Run all four verification suites prior to launching cluster experiments:

```bash
python verify_dawin_harness.py
python verify_extended_comparators.py
python verify_dawin_datasets.py
python verify_triton_dawin.py
```

---

## Interactive Execution (Google Colab)

For interactive, cell-by-cell execution on cloud GPUs (`B200`, `B100`, `G4`, `A100`, `L4`, or `T4`), open [`DAWIN_10seed.ipynb`](DAWIN_10seed.ipynb) directly in Google Colab via the badge at the top of this page.

---

## Reproducing Benchmarks, Tables & Figures

All benchmark, profiling, and export commands save outputs to `./results_dawin` by default (override with `--results-dir <PATH>`).

### 1. Full 11-Task 10-Seed Benchmark Sweep
```bash
python run_all_dawin_benchmarks.py --tasks damped_oscillator dt_irrelevant HalfCheetah-v5 Hopper-v5 Reacher-v5 Walker2d-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0
python run_all_dawin_benchmarks.py --tasks PhysioNet2012-mortality PhysioNet2012-imputation PhysioNet2012-dense --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0
python run_all_dawin_benchmarks.py --tasks ETH_UCY_JAAD-position ETH_UCY_JAAD-motion --data-root data/eth_ucy_jaad.npz --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0
```

### 2. Standalone RQ4 GPU Throughput & Memory Profiling (BF16)
```bash
python run_all_dawin_benchmarks.py --profile-only --precision bf16 --device cuda:0
```

### 3. Single-Task 10-Seed Sweep & Manual Table/Figure Export
```bash
python run_all_dawin_benchmarks.py --tasks HalfCheetah-v5 --precision bf16 --laplacian-weight 1e-4 --force
python export_dawin_latex_tables.py --results-dir results_dawin --precision bf16 --venue generic
python plot_dawin_figures.py --results-dir results_dawin --precision bf16 --formats pdf png
```

### Generated Output Artifacts
Running the benchmark and export scripts populates `./results_dawin` with:
* `master_benchmark_summary_<precision>.{json,csv,md}`: Aggregated 10-seed Mean ± SD, paired differences, 95% bootstrap CIs, Holm-Bonferroni p-values, and RQ3 Δt-intervention results.
* `rq4_b200_scaling_<precision>.{json,csv,md}`: GPU latency (`ms`), transition throughput (`transitions/s`), and peak VRAM (`MiB`) across batch sizes `1, 16, 256, 4096`.
* `dawin_tables_<precision>.tex`: Ready-to-include LaTeX `booktabs` tables (`\begin{table*}`).
* `figures/fig_rq*.{pdf,png}`: Publication-ready accuracy comparison, timing-intervention, and scaling figures.

---

## Citation

If you find DAWIN useful in your research, please cite both the paper and the software archive:

```bibtex
@article{yu2026dawin,
  title         = {Damped Atomic Wave Integration Neurons (DAWIN): A Universal Primitive for Continuous-Time Spatiotemporal Learning},
  author        = {Yu, Byunggu and Kim, Justin},
  year          = {2026},
  eprint        = {2611.30025},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2611.30025},
  url           = {https://arxiv.org/abs/2611.30025}
}

@software{yu2026dawin_code,
  author    = {Yu, Byunggu and Kim, Justin},
  title     = {DAWIN: Damped Atomic Wave Integration Neurons (PyTorch and Triton Reference Implementation)},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24485896},
  url       = {https://doi.org/10.5281/zenodo.24485896}
}

@software{yu2026dawin_pypi,
  author    = {Yu, Byunggu and Kim, Justin},
  title     = {dawin: PyPI Distribution of Damped Atomic Wave Integration Neurons},
  year      = {2026},
  publisher = {Python Package Index (PyPI)},
  version   = {1.0.8},
  url       = {https://pypi.org/project/dawin/}
}
```

## License

This project is released under the [MIT License](LICENSE).
