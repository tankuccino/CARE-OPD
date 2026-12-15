"""Upload control evaluation results, checkpoints and summaries to wandb, so the data is
reachable without logging in to the cluster. Uses WANDB_API_KEY / WANDB_PROJECT from the job
environment; never raises (a failed upload must not fail the job).

    python wandb_log.py eval <unit> <label> <dataset> <eval dir> <checkpoint dir>
    python wandb_log.py ckpt <unit> <label> <checkpoint dir>
    python wandb_log.py summary <out dir>
Exits 1 on a failed upload (the caller then retries on its next run); never raises.
"""
import json
import os
import re
import sys
import traceback

# average_scores.json key -> (paper metric name, scale to the paper's reporting scale)
SCALE = {
    "pickscore": ("PickScore", 26.0), "clipscore": ("ClipScore", 100.0), "hpsv2": ("HPSv2.1", 100.0),
    "aesthetic": ("Aesthetic", 1.0), "imagereward": ("ImageReward", 1.0),
    "ocr": ("OCR", 100.0), "geneval": ("GenEval", 100.0),
}


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "-", name)


def _init(**kw):
    import wandb
    return wandb.init(project=os.environ.get("WANDB_PROJECT", "care-opd-controls"),
                      dir=os.environ.get("WANDB_DIR"), **kw)


def log_eval(unit, label, dataset, eval_dir, ckpt):
    import wandb
    avg_path = os.path.join(eval_dir, "average_scores.json")
    avg = json.load(open(avg_path)) if os.path.exists(avg_path) else {}
    run = _init(name=f"eval/{label}/{dataset}", group=unit, job_type="eval",
                config={"label": label, "dataset": dataset, "checkpoint": ckpt, "unit": unit})
    summary = {}
    for k, v in avg.items():
        if k in SCALE:
            name, s = SCALE[k]
            summary[name] = v * s
        summary[f"raw/{k}"] = v
    summary["scored"] = bool(avg)
    run.summary.update(summary)
    art = wandb.Artifact(_safe(f"eval-{label}-{dataset}"), type="eval-results",
                         metadata={"label": label, "dataset": dataset, "checkpoint": ckpt})
    for f in ("evaluation_results.jsonl", "average_scores.json"):
        p = os.path.join(eval_dir, f)
        if os.path.exists(p):
            art.add_file(p)
    if os.path.isdir(os.path.join(eval_dir, "images")):  # unscored fallback: images for offline scoring
        art.add_dir(os.path.join(eval_dir, "images"), name="images")
    run.log_artifact(art)
    run.finish()


def log_ckpt(unit, label, ckpt):
    import wandb
    lora = os.path.join(ckpt, "lora")
    run = _init(name=f"ckpt/{label}", group=unit, job_type="checkpoint", config={"checkpoint": ckpt})
    art = wandb.Artifact(_safe(f"ckpt-{label}"), type="model", metadata={"checkpoint": ckpt})
    for f in ("adapter_model.safetensors", "adapter_config.json"):  # student EMA LoRA only
        art.add_file(os.path.join(lora, f), name=f"lora/{f}")
    run.log_artifact(art)
    run.finish()


def log_summary(out):
    import wandb
    run = _init(name="summary", job_type="summary")
    art = wandb.Artifact("controls-summary", type="summary")
    for f in ("summary.md", "summary.json"):
        p = os.path.join(out, f)
        if os.path.exists(p):
            art.add_file(p)
    s = json.load(open(os.path.join(out, "summary.json")))
    rows = [[label, metric, v["mean"], v["n"]] for label, ms in s["runs"].items() for metric, v in ms.items()]
    run.log({"runs": wandb.Table(columns=["label", "metric", "mean", "n"], data=rows)})
    rows = [[sec, c["a"], c["b"], c["metric"], c["n"], c["diff"], c["se"], c["t"]]
            for sec, cs in s["paired"].items() for c in cs]
    run.log({"paired": wandb.Table(columns=["section", "a", "b", "metric", "n", "diff", "se", "t"], data=rows)})
    run.log_artifact(art)
    run.finish()


if __name__ == "__main__":
    try:
        {"eval": log_eval, "ckpt": log_ckpt, "summary": log_summary}[sys.argv[1]](*sys.argv[2:])
        print(f"[wandb] uploaded: {' '.join(sys.argv[1:3])}")
    except Exception:
        traceback.print_exc()
        print(f"[wandb] UPLOAD FAILED: {' '.join(sys.argv[1:])}")
        sys.exit(1)
