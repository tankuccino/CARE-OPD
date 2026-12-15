#!/bin/bash
# Field-extrapolation arm at pt2 budgets on the FULL test suites, no training:
# sample with v_ref + sum_m lam_m (v_m - v_ref), lam=(1.25,2,2), no routing.
# 4 shards (one per GPU) per dataset, then merge per-prompt scores.
#SBATCH --job-name=blend-pt2-full
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=05:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out
set -uo pipefail
cd /path/to/code
mkdir -p logs/slurm probe_out/blend_full eval_out/blend-pt2/{pickscore,ocr,geneval}
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate opd_reward
export HF_HOME=/path/to/.cache/huggingface
export PYTHONPATH="/path/to/code:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 TMPDIR=/tmp

declare -A NTOT=( [pickscore]=2048 [ocr]=1018 [geneval]=2212 )
declare -A RWD=( [pickscore]=pickscore [ocr]=ocr [geneval]=geneval )
for DS in pickscore ocr geneval; do
  N=${NTOT[$DS]}; PER=$(( (N + 3) / 4 ))
  echo "########## BLEND pt2 full | $DS | N=$N shard=$PER ##########"
  PIDS=()
  for G in 0 1 2 3; do
    START=$((G * PER))
    CUDA_VISIBLE_DEVICES=$G python -m experiments.analysis.extrap_blend_probe \
      --lams 1.25,2,2 --dataset $DS --rewards ${RWD[$DS]} \
      --n $PER --start $START --bs 8 \
      --out probe_out/blend_full/${DS}_shard${G}.json \
      > logs/slurm/blend-${DS}-shard${G}.log 2>&1 &
    PIDS+=($!)
  done
  FAIL=0; for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
  [ $FAIL -eq 1 ] && echo "[SHARD FAILURE: $DS]" && tail -5 logs/slurm/blend-${DS}-shard*.log
done

python - <<'PYEOF'
import json, numpy as np, os
for ds, key in [("pickscore","pickscore"),("ocr","ocr"),("geneval","geneval")]:
    vals = []
    for g in range(4):
        p = f"probe_out/blend_full/{ds}_shard{g}.json"
        if not os.path.exists(p): print(ds, "missing shard", g); break
        d = json.load(open(p))
        vals.extend([x for x in d["results"]["per_prompt"][key] if x != -10.0])
    else:
        out = {key: float(np.mean(vals)), "n": len(vals)}
        json.dump(out, open(f"eval_out/blend-pt2/{ds}/average_scores.json","w"))
        print(ds, out)
PYEOF
echo "===== DONE $(date) ====="
