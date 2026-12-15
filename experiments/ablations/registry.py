"""Registry of the additional experiments: what to train, what to evaluate, what to compare.

Shell side (run_isambard.sh / job_*.sbatch) reads it through the CLI:
    python registry.py train                 -> "<run> <config>" per training run of batch 1
    python registry.py units                 -> "<unit> <runs it waits for, comma-separated or ->" per eval job
    python registry.py evals <unit>          -> "<label> <checkpoint dir> <datasets, comma-separated>"
summarize.py imports it for the comparisons and the paper reference rows.
All paths are relative to experiments/ablations/out (checkpoints) or the repo root (teachers).
"""
import sys

ALL = ("pickscore", "ocr", "geneval")

# Batch 1 training runs: name -> config in configs/ablations.py (4 GPUs, 751 steps, seed 42).
TRAIN = {
    "exp2_w_pt2": "control_mopd_w_pt2_4gpu",      # lambda-weighted DiffusionOPD, w=(1.25,2,2)
    "exp2_w_pt3": "control_mopd_w_pt3_4gpu",      # lambda-weighted DiffusionOPD, w=(1.25,3,3)
    "exp3_gen_l1": "control_sopd_gen_l1_4gpu",    # single-teacher GenEval, lambda=1
    "exp3_gen_l2": "control_sopd_gen_l2_4gpu",    # single-teacher GenEval, lambda=2
    "exp4_ocr_l1x2": "control_sopd_ocr_l1x2_4gpu",  # single-teacher OCR, lambda=1, loss x2
}

TEACHER_DIR = "pretrained/DiffusionOPD-weights"


def _run(run, steps, datasets):
    return [(f"{run}_step{s}", f"out/train/{run}/checkpoints/checkpoint-{s}", datasets) for s in steps]


# Eval units = one Slurm job each: unit -> (training runs it waits for, [(label, ckpt, datasets)]).
# Exp 2 is read at 691/751 to match the paper's lambda tables; the
# single-teacher runs at 331/751 to match Exp 1.
UNITS = {
    "teachers": ((), [
        ("teacher_aes", f"{TEACHER_DIR}/AesTeacher", ("pickscore",)),
        ("teacher_gen", f"{TEACHER_DIR}/GenEvalTeacher", ("geneval",)),
        ("teacher_ocr", f"{TEACHER_DIR}/OCRTeacher", ("ocr", "pickscore", "geneval")),
    ]),
    # Exp 5: Exp 1 checkpoints (already trained, OCR already evaluated) on the other suites.
    "exp1_lam1": ((), [(f"lam1_step{s}", f"out/train/lam1/checkpoints/checkpoint-{s}", ALL) for s in (331, 751)]),
    "exp1_lam2": ((), [(f"lam2_step{s}", f"out/train/lam2/checkpoints/checkpoint-{s}", ALL) for s in (331, 751)]),
    "exp2_w_pt2": (("exp2_w_pt2",), _run("exp2_w_pt2", (691, 751), ALL)),
    "exp2_w_pt3": (("exp2_w_pt3",), _run("exp2_w_pt3", (691, 751), ALL)),
    "exp3_gen_l1": (("exp3_gen_l1",), _run("exp3_gen_l1", (331, 751), ("geneval",))),
    "exp3_gen_l2": (("exp3_gen_l2",), _run("exp3_gen_l2", (331, 751), ("geneval",))),
    "exp4_ocr_l1x2": (("exp4_ocr_l1x2",), _run("exp4_ocr_l1x2", (331, 751), ("ocr",))),
}

# Paired per-sample comparisons (b - a) written to the summary, per experiment section.
COMPARE = {
    "Exp 1+5: single-teacher OCR, lambda=1 vs 2 (all suites)": [
        (a, b) for s in (331, 751) for a, b in (
            (f"lam1_step{s}", f"lam2_step{s}"),
            ("teacher_ocr", f"lam1_step{s}"),
            ("teacher_ocr", f"lam2_step{s}"),
        )
    ],
    "Exp 3: single-teacher GenEval, lambda=1 vs 2": [
        (a, b) for s in (331, 751) for a, b in (
            (f"exp3_gen_l1_step{s}", f"exp3_gen_l2_step{s}"),
            ("teacher_gen", f"exp3_gen_l1_step{s}"),
            ("teacher_gen", f"exp3_gen_l2_step{s}"),
        )
    ],
    "Exp 4: single-teacher OCR, lambda=1 with loss x2": [
        (a, b) for s in (331, 751) for a, b in (
            (f"lam1_step{s}", f"exp4_ocr_l1x2_step{s}"),
            (f"exp4_ocr_l1x2_step{s}", f"lam2_step{s}"),
            ("teacher_ocr", f"exp4_ocr_l1x2_step{s}"),
        )
    ],
    "Exp 2: lambda-weighted DiffusionOPD (three teachers)": [
        (f"exp2_w_pt2_step{s}", f"exp2_w_pt3_step{s}") for s in (691, 751)
    ],
}

# Paper numbers (appendix lambda tables; teachers from main Table 2),
# for Exp 2. Order: Pick, Clip, HPS, Aes, ImgRwd, OCR, GenEval.
PAPER = {
    "teachers (own task)": (23.70, 30.64, 36.97, 6.67, 1.61, 93.77, 95.08),
    "DiffusionOPD (1,1,1) @691": (23.69, 30.68, 36.82, 6.65, 1.61, 92.9, 95.7),
    "DiffusionOPD (1,1,1) @751": (23.69, 30.55, 36.83, 6.66, 1.60, 93.3, 95.3),
    "CARE-OPD pt2 (1.25,2,2) @691": (23.69, 30.54, 37.14, 6.70, 1.61, 95.3, 96.8),
    "CARE-OPD pt2 (1.25,2,2) @751": (23.70, 30.50, 37.16, 6.72, 1.61, 95.1, 97.0),
    "CARE-OPD pt3 (1.25,3,3) @691": (23.68, 30.47, 37.08, 6.71, 1.61, 95.5, 97.4),
    "CARE-OPD pt3 (1.25,3,3) @751": (23.66, 30.45, 37.06, 6.70, 1.60, 95.5, 97.6),
}
# Paper's evaluation noise (main Setup, "Noise floor"); differences below 2 sigma are ties.
SIGMA_EVAL = (0.01, 0.04, 0.03, 0.006, 0.004, 0.19, 0.25)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "train":
        for run, cfg in TRAIN.items():
            print(run, cfg)
    elif cmd == "units":
        for unit, (deps, _) in UNITS.items():
            print(unit, ",".join(deps) or "-")
    elif cmd == "evals":
        for label, ckpt, datasets in UNITS[argv[2]][1]:
            print(label, ckpt, ",".join(datasets))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
