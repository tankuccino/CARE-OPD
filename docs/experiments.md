# Running CARE-OPD experiments

Use the [root setup](../README.md#installation) and launch from the repository root. `python care.py train <recipe> --dry-run` prints the low-level command and working directory.

## Training recipes

| Recipe | Source | Configuration function | Supervision |
|:--|:--|:--|:--|
| `dense` | [dense](../configs/dense.py) | `mopd_carex_pt2` | All nine eligible steps |
| `single` | [single_point](../configs/single_point.py) | `mopd_single_online_pt2` | One uniform query, full rollout |
| `prefix` | [single_point](../configs/single_point.py) | `mopd_single_online_pt2_prefix` | Same query, stop after its transition |
| `diffusionopd` | [dense](../configs/dense.py) | `mopd_pickproxy` | Dense matching, all budgets equal to one |
| `danceopd` | [single_point](../configs/single_point.py) | `mopd_danceopd_baseline` | Velocity MSE, low-noise-biased query |

The three CARE-OPD recipes use budgets of 1.25 for preference and 2 each for OCR and GenEval. At each selected step, the target is the reference prediction plus the teacher-specific budget times the teacher–reference difference. Training uses deterministic Euler rollouts. The main loss is squared error on the transition mean. The single-point recipe draws one index per sampling batch. Prefix training skips the decoded-image monitor because the rollout ends early.

At four GPUs, the main recipes use three prompts per device and three sampling batches per update, for 36 rollouts. They sample 10 steps and use the first nine for supervision. The default checkpoint cadence gives steps 31, 61, …, 331, …, 691, 721 and 751. Bounded runs also save on exit. The underlying trainers check `max_steps` at epoch boundaries. The recipes above perform one optimizer update per epoch.

### Reproducing the training protocol

The [dense trainer](../care_opd/trainers/dense.py) computes frozen targets only for the first `int(num_steps * timestep_fraction)` transitions. With the paper settings this saves the last teacher query and, when enabled, the last reference query. The student still completes all 10 steps to generate images for training-time monitoring. The paper reports times measured before this optimization, when the frozen models were queried at all 10 steps and only the first nine contributed to the loss.

In Algorithm 1, the shared query index applies to a local sampling batch. Each GPU samples a fresh index from 0 through 8 for each of its three teacher batches before the optimizer update. Both `single` and `prefix` use this rule. The query-position ablations use per-sample indices.

The student uses CFG 4.5. The teacher and reference follow [DiffusionOPD's task-specific settings](https://github.com/ali-vilab/DiffusionOPD/blob/main/config/opd.py#L69-L99). The [GenEval teacher trained with DiffusionNFT](https://arxiv.org/html/2605.15055v1#S4.SS1) uses 1.0, so both frozen predictions for that task use only the conditional branch. Preference and OCR use 4.5. The historical [gradient-correlation probe](../experiments/analysis/grad_corr_probe.py) uses 4.5 for all models, including the GenEval teacher and reference.

### Matching the main table

The main table reports each model near convergence. A fixed 751-step run is useful for controls. For the table, the archived dense CARE-OPD and DiffusionOPD runs use step 751, DanceOPD uses 1,201 (`python care.py train danceopd --steps 1201`), and the external Flow-OPD run uses 1,440. Single-point CARE-OPD uses step 751. The published scores in the CSV are transcribed from the paper.

## Ablations and external baselines

`--config` selects a function in the recipe’s configuration file. For the dense recipe, names beginning with `control_` select [matched controls](../configs/ablations.py). Keep each grid point in a separate output directory.

```bash
CAREX_AES=1.25 CAREX_OCR=2 CAREX_GEN=2 python care.py train dense \
  --config mopd_carex_grid --output runs/grid/a125-o2-g2
python care.py train single --config mopd_single_online_pt2_vklw
python care.py train single --config mopd_qpos_low
python care.py train diffusionopd
python care.py train danceopd
```

- `mopd_single_online_pt2_{mumse,vmse,muklw,vklw}` selects mean or velocity residuals, with plain MSE or the schedule-derived KL weight. The KL-weighted variants keep the deterministic rollout.
- `mopd_qpos_{uniform,low,mid,high}` draws positions per sample. This uniform control differs from the shared draw in `single`.
- [Additional controls](../experiments/ablations/README.md) isolate teacher budgets, loss scaling and task weighting.
- [Flow-OPD](../experiments/baselines/flow-opd/) and [DiffusionNFT](../experiments/baselines/diffusion-nft/) require their own upstream code. Copy the corresponding configuration files into a separate checkout and set `CARE_ROOT` to this repository's absolute path. The entry points are `mix_opd_4gpu_ours` / `mix_opd_4gpu_ours_long` and `sd3_ours_multitask_4gpu`. Review the site paths in their Slurm templates before use.

## Local weights

`bash scripts/download_weights.sh link` prepares the shared model directories and copies the included PaddleOCR assets if absent. It works offline. `train` adds model downloads and `eval` also fetches metric weights.

```text
pretrained/
  stable-diffusion-3.5-medium/model_index.json  # complete Diffusers snapshot
  DiffusionOPD-weights/
    AesTeacher/lora/
    OCRTeacher/lora/
    GenEvalTeacher/lora/
reward_ckpts/
  paddleocr/{cls,det,rec}/
  ...                                         # local scoring weights
.cache/hf/                                    # default Hugging Face cache
```

Keep `HF_HOME` consistent between downloads and runs. The base model, teacher adapters, trained students and raw run outputs are excluded from Git. The [shared dataset](../datasets/) contains the full test splits. Directories ending in `_run` keep the training split and use 16 test examples for monitoring. Use the full splits for reported scores.

## Scoring environment

Keep scoring separate from the NumPy 2 training environment. The archived Linux aarch64 environment uses NumPy 1.26.4, PaddlePaddle 3.0.0 and PaddleOCR 2.9.1. The following mirrors the pinned package installation in [the cluster runner](../experiments/ablations/run_isambard.sh). It requires Git, a compatible CUDA toolchain and wheels for the target platform. On other systems, adjust platform-specific pins as needed.

```bash
python3.10 -m venv .venv-reward
source .venv-reward/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-deps -r experiments/ablations/requirements.lock -r experiments/ablations/requirements-eval.lock
sp=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
cp "$sp/open_clip/bpe_simple_vocab_16e6.txt.gz" "$sp/hpsv2/src/open_clip/"
bash scripts/download_weights.sh eval
```

GenEval additionally requires MMCV 2.1.0 with CUDA operators. On a GPU node with matching `nvcc` and PyTorch, run `MMCV_WITH_OPS=1 FORCE_CUDA=1 python -m pip install --no-build-isolation --no-deps mmcv==2.1.0`. See the [Hopper build and detector check](../experiments/ablations/job_build_geneval.sbatch) for the original cluster configuration.

## Evaluation protocol

The [shared evaluator](../care_opd/evaluation.py) uses 40 inference steps, CFG 4.5, fp16 and 512 × 512 images when launched through `care.py`. For low-level flags, see `python -m care_opd.evaluation --help` in the scoring environment. Direct calls use underscore flags, for example `--legacy_padding`.

| Dataset | Rows | Scorers |
|:--|--:|:--|
| `pickscore` | 2,048 | PickScore, CLIPScore, HPSv2.1, Aesthetic, ImageReward |
| `ocr` | 1,018 | OCR |
| `geneval` | 2,212 | GenEval |
| `drawbench` | 1,000 | Same scorer suite as `pickscore` |

Use `base` for the frozen reference or pass a teacher directory such as `pretrained/DiffusionOPD-weights/OCRTeacher`. Select `--output runs/teacher-ocr` for a separate results folder. To compare images across models, pass the same `--fixed-seed-base` and `--save-images`. Each seed equals the base plus the sample index. `--defer-scoring` saves JPEGs and per-prompt metadata, leaving the score summary empty. It does not run a subsequent scoring job.

The raw scores use the evaluator’s internal units. To recover the reporting scale, multiply PickScore by 26 and CLIPScore, HPSv2.1, OCR and GenEval by 100. Aesthetic and ImageReward are unchanged. The [aggregation script](../experiments/ablations/summarize.py) applies these factors and keeps the first row per sample ID for the registered comparisons.

The default sampler assigns disjoint indices to ranks and checks coverage before writing results. `--legacy-padding` restores the original PyTorch sampler. Use the same sampling mode for all models in a comparison. Historical OCR rows can contain repeated IDs. Check for these before pairing by prompt.

## Platform notes

- `scripts/run_spark.sh` is a one-GPU wrapper for an existing local environment. Use `VENV=.venv` for training or its default `.venv-reward` for evaluation.
- The two `train_carex_1node.sbatch` files call the calibrated launcher from the repository root. The older Slurm and setup scripts are site-specific templates. Legacy `eval*.sbatch` jobs retain padded sampling. Replace `/path/to/...`, account names, environment paths and resource requests for your cluster. The [Isambard batch runner](../experiments/ablations/) has separate setup and submission commands.

## Code layout

The two [trainers](../care_opd/trainers/) and their [SD3 pipelines](../care_opd/pipelines/) remain separate. Each trainer computes its loss in the optimization loop. They share the same reward models, evaluator, prompt splits, base configuration and solver utilities.

`python scripts/train.py dense` and `python scripts/evaluate.py base --dataset ocr` are alternative entry points for `python care.py train dense` and `python care.py eval base --dataset ocr`. These entry points set the working directory to the repository root. Explicit checkpoint and output paths are resolved relative to the caller.

The [analysis scripts](../experiments/analysis/) run as modules from the repository root. For example, `python -m experiments.analysis.grad_corr_probe <path-to-lora> <tag> 24` measures gradient correlations for an existing adapter.
