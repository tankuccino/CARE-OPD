<div align="center">

# CARE-OPD

**Calibrated Reward Extrapolation for Multi-Teacher On-Policy Distillation of Flow-Matching Models**

Tiankuo Hou · Zhong Fan · Ronghui Mu · Xiaoyang Wang<br>
University of Exeter · **AAAI 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2612.16783-b31b1b.svg)](https://arxiv.org/abs/2612.16783) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/tankucc1no/CARE-OPD-Dense-SD3.5-Medium)

[Main Results](#main-results) · [Installation](#installation) · [Training](#training) · [Evaluation](#evaluation) · [Reproduction](#reproducing-the-paper) · [Citation](#citation)

</div>

## Overview

CARE-OPD distills three reward-aligned teachers into one SD3.5-Medium student. Each teacher has its own budget for extrapolating beyond its prediction along the direction from the frozen reference to the teacher.

![CARE-OPD training with teacher-specific extrapolation and a sampled query step](assets/method.png)

## Main Results

<p align="center">
  <img src="assets/radar.png" width="570" alt="Dense CARE-OPD and baselines on seven metrics">
</p>

The radar chart uses a [rescaled axis for each metric](plots/README.md) to make small differences between models easier to see. The table below gives the original values from Table 2.

| Model | PickScore ↑ | ClipScore ↑ | HPSv2.1 ↑ | Aesthetic ↑ | ImageReward ↑ | OCR (%) ↑ | GenEval (%) ↑ | Time (h) ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| SD3.5-Medium | 21.79 | 28.82 | 29.65 | 5.97 | 1.05 | 55.48 | 64.27 | — |
| Teachers (own task) | 23.70 | 30.64 | 36.97 | 6.67 | 1.61 | 93.77 | 95.08 | — |
| DiffusionOPD | **23.69** | **30.55** | 36.83 | 6.66 | **1.60** | 93.29 | 95.32 | 3.9 |
| DanceOPD | **23.68** | **30.52** | 36.68 | 6.65 | 1.59 | 93.54 | 93.23 | 2.0 |
| Flow-OPD | 23.44 | 30.17 | 35.46 | 6.58 | 1.54 | 90.30 | 94.68 | 23.1 |
| **CARE-OPD · dense** | **23.70** | **30.50** | **37.16** | **6.72** | **1.61** | **95.09** | **97.00** | 4.1 |
| **CARE-OPD · single-point** | **23.68** | **30.51** | 37.07 | **6.71** | **1.60** | **95.01** | **97.19** | 1.3 |

We evaluated each student at its converged checkpoint on the full test sets. Time is the wall-clock training time to reach that checkpoint on four GH200 GPUs. For each metric, **bold** marks the best student score and any student scores within $2\sigma_{\mathrm{eval}}$ of it, where $\sigma_{\mathrm{eval}}$ is the standard deviation across repeated evaluations. [View scores as CSV](plots/scores.csv).

In the single-point setting, stopping the rollout at the sampled query step increased update throughput by **1.45×** relative to completing the rollout.

## Installation

The paper uses one Linux node with four GPUs. The following example targets Python 3.10 and CUDA 12.6. Use the PyTorch build appropriate for your system.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python scripts/check.py
```

`scripts/check.py` validates the training configurations and prompt splits on CPU. It only requires `ml-collections` and `absl-py`.

## Model Preparation

Get access to [SD3.5-Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) first. The download helper also fetches the [DiffusionOPD teachers](https://huggingface.co/quanhaol/DiffusionOPD) and the PickScore training monitor. Use an existing `HF_TOKEN` or sign in interactively in the same cache.

```bash
export HF_HOME="$PWD/.cache/hf"
hf auth login
bash scripts/download_weights.sh train
```

If you already have the weights, see the [directory layout](docs/experiments.md#local-weights) and run `bash scripts/download_weights.sh link`.

For the full evaluation suite, prepare the [scoring environment](docs/experiments.md#scoring-environment) and run `bash scripts/download_weights.sh eval`. This also downloads the reward model weights.

## Training

Run one of the following commands from the repository root.

```bash
# Dense supervision on all nine eligible steps
python care.py train dense

# Single-point supervision with a full rollout
python care.py train single

# Single-point supervision with early stopping at the sampled step
python care.py train prefix
```

Defaults are 751 optimizer updates, four GPUs and seed 42. See [checkpoint selection](docs/experiments.md#matching-the-main-table) for the runs reported at convergence. Each run writes adapters under `runs/<recipe>/checkpoints/checkpoint-<step>/lora/`. The launcher rejects nonempty output directories. Use `--output` to keep repeats separate. For a short GPU smoke test, run `python care.py train prefix --steps 1 --gpus 1 --output runs/smoke`. Changing the GPU count changes the effective batch size.

Append `--dry-run` to preview a training or evaluation command with Python 3.10+ alone. For example, `python care.py train prefix --dry-run` prints the Accelerate command without downloading weights or starting a job. W&B logging is disabled by default.

See the [training protocol](docs/experiments.md#reproducing-the-training-protocol) for the dense query optimization, query sampling and task-specific guidance.

## Evaluation

Use the [scoring environment](docs/experiments.md#scoring-environment) for full metrics. Run the following from the repository root, passing the directory **containing** `lora/`.

```bash
# Download the dense student from Hugging Face
ckpt=runs/hf-dense
hf download tankucc1no/CARE-OPD-Dense-SD3.5-Medium \
  adapter_config.json adapter_model.safetensors --local-dir "$ckpt/lora"

# Or skip the download and use your own checkpoint
# ckpt=runs/dense/checkpoints/checkpoint-751

python care.py eval "$ckpt" --dataset pickscore
python care.py eval "$ckpt" --dataset ocr
python care.py eval "$ckpt" --dataset geneval
```

Each run writes `evaluation_results.jsonl` and `average_scores.json` under `<checkpoint>/eval/<dataset>/`. By default each prompt is evaluated once. For comparisons with the earlier distributed evaluator, pass `--legacy-padding`. On four GPUs that sampler repeats two OCR prompts to produce 1,020 rows for 1,018 prompts. The reported scores above have not been recomputed.

**GenEval evaluation.** We follow the reward implementation of [DiffusionOPD](https://github.com/ali-vilab/DiffusionOPD/blob/main/flow_grpo/gen_eval.py#L209-L272) and [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT/blob/main/flow_grpo/gen_eval.py#L209-L272) and report the continuous GenEval reward scaled by 100. This metric assigns partial credit for satisfied compositional constraints and differs from the [original binary GenEval accuracy](https://github.com/djghosh13/geneval/blob/main/evaluation/summary_scores.py#L34-L43).

For a generation-only check in the training environment, use `python care.py eval base --dataset drawbench --gpus 1 --max-samples 4 --fixed-seed-base 42 --defer-scoring`.

## Reproducing the Paper

### Baselines and ablations

```bash
python care.py train diffusionopd
python care.py train danceopd --steps 1201
python care.py train single --config mopd_single_online_pt2_vklw
python care.py train single --config mopd_qpos_low
```

The [experiment guide](docs/experiments.md) covers checkpoint selection, budget sweeps, loss functions and query positions. The [additional experiments](experiments/ablations/README.md) compare extrapolation with loss scaling and task weighting. [Flow-OPD and DiffusionNFT](experiments/baselines/) use separate upstream checkouts.

### Figures

To regenerate the two camera-ready figures, install Ghostscript (`gs`) and use a separate plotting environment.

```bash
python3.10 -m venv .venv-plots
source .venv-plots/bin/activate
python -m pip install -r plots/requirements.txt
python plots/draw.py
deactivate
```

The PDF and PNG files appear in `plots/output/`. The [figure guide](plots/README.md) explains the radar scale and how to regenerate each figure separately.

### Repository layout

| Directory | Contents |
|:--|:--|
| [care_opd](care_opd/) | [Training loops](care_opd/trainers/), [sampling pipelines](care_opd/pipelines/), [reward models](care_opd/rewards/) and [evaluation](care_opd/evaluation.py) |
| [configs](configs/) | Training recipes, matched controls and Accelerate configurations |
| [datasets](datasets/) | Prompt splits for PickScore, OCR, GenEval and DrawBench |
| [scripts](scripts/) | Launchers, weight preparation, CPU checks and cluster templates |
| [experiments](experiments/) | External baselines, additional experiments and analysis scripts |
| [plots](plots/) | Camera-ready figures and reported scores |
| [docs](docs/) | Reproduction details and implementation notes |
| [assets](assets/) | Figure previews and bundled PaddleOCR models |

## Citation

```bibtex
@inproceedings{hou2027careopd,
  title = {{CARE-OPD}: Calibrated Reward Extrapolation for Multi-Teacher On-Policy Distillation of Flow-Matching Models},
  author = {Hou, Tiankuo and Fan, Zhong and Mu, Ronghui and Wang, Xiaoyang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

## Acknowledgments

This project builds on [DiffusionOPD](https://github.com/ali-vilab/DiffusionOPD), [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT) and [Flow-GRPO](https://github.com/yifan123/flow_grpo).

## License

See the [Apache 2.0 license](LICENSE) and [upstream license](care_opd/LICENSE). Third-party checkpoints and datasets retain their respective terms.
