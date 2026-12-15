# External baselines

The built-in DiffusionOPD and DanceOPD recipes run through [the CARE-OPD launcher](../../README.md#baselines-and-ablations). This directory contains configuration files and Slurm templates for two additional upstream projects.

| Project | Configuration file | Recipe | Upstream training script |
|:--|:--|:--|:--|
| Flow-OPD | [grpo.py](flow-opd/config/grpo.py) | `mix_opd_4gpu_ours` or `mix_opd_4gpu_ours_long` | `scripts/train_sd3_opd_mix.py` |
| DiffusionNFT | [nft.py](diffusion-nft/config/nft.py) | `sd3_ours_multitask_4gpu` | `scripts/train_nft_sd3.py` |

From the CARE-OPD root, set `export CARE_ROOT="$PWD"` after [preparing the weights](../../README.md#model-preparation). The configurations look for model weights under `$CARE_ROOT/pretrained/`.

Use a separate checkout and environment for each upstream project. Copy the matching `config/` files into that checkout and launch from its root. The upstream trainers expect a singular `dataset/` directory. Make the [CARE-OPD prompt splits](../../datasets/) available there and check the split names before launching.

The Slurm files show the training commands and resource requests used on the original cluster. Adjust the checkout paths, environment, account and partition for your site. The Flow-OPD run in the main table uses the long recipe. See [checkpoint selection](../../docs/experiments.md#matching-the-main-table) for the evaluation steps.
