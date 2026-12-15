# Additional Experiments

[Run registry](registry.py) · [Result aggregation](summarize.py)

These experiments compare extrapolation with loss scaling, task weighting and single-teacher controls. Use the [root launcher](../../README.md) for individual jobs. From the repository root, inspect the registry without submitting anything.

```bash
python experiments/ablations/registry.py train
python experiments/ablations/registry.py units
python experiments/ablations/registry.py evals exp2_w_pt2
```

The historical batch runner assumes that the two initial OCR controls already exist. On a new checkout, train these first if you want all comparisons.

```bash
python care.py train dense --config control_sopd_ocr_l1_4gpu --output experiments/ablations/out/train/lam1
python care.py train dense --config control_sopd_ocr_l2_4gpu --output experiments/ablations/out/train/lam2
```

For example, the weighted control can be run independently with `python care.py train dense --config control_mopd_w_pt2_4gpu --output experiments/ablations/out/train/exp2_w_pt2`. The registry specifies the expected output names. Its checkpoint comparisons use steps 331 and 751 or 691 and 751.

## Original Slurm workflow

The runner targets Linux aarch64, GH200 GPUs and Slurm. Review `env.sh`, the job scripts, the account and partition before use. It creates a separate `.venv-isambard` and needs access to the gated base model. The setup downloads packages and weights. No jobs are submitted by setup alone.

| Command | Action |
|:--|:--|
| `bash experiments/ablations/run_isambard.sh setup` | Prepare the environment, download weights and run preflight checks |
| `bash experiments/ablations/run_isambard.sh submit` | Submit a build job, five training jobs and eight evaluation jobs |
| `bash experiments/ablations/run_isambard.sh status` | Inspect the submitted jobs |
| `python experiments/ablations/summarize.py experiments/ablations/out` | Rebuild the comparison tables from local evaluation results |
| `bash experiments/ablations/run_isambard.sh pack` | Bundle summaries, logs and scores locally, excluding images and checkpoints |

`all` combines setup and submission. The historical evaluator uses legacy padding. If the GenEval build fails, the evaluation jobs save images under `geneval_unscored` for later processing. W&B is disabled by default. Explicitly selecting `WANDB_MODE=online` in this workflow also enables artifact uploads, including student checkpoints and evaluation outputs.
