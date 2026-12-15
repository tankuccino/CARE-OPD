#!/bin/bash
# Run sbatch from the repository root in the training environment.
# Override the account, partition and resources for your site.
#SBATCH --job-name=carex-1node
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${CARE_ROOT:-$SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=8
python care.py train single --config "${1:-mopd_single_online_pt2}" --steps "${MAX_STEPS:-751}" \
  --output "${CARE_OUTPUT:-runs/slurm-$SLURM_JOB_ID}"
