"""Summarize the control evaluations: mean of every metric per evaluated checkpoint (paper's
reporting scale), paired per-sample differences for the comparisons in registry.COMPARE,
and Exp 2 next to the paper's numbers.

Usage: python summarize.py <out_dir>   (reads <out_dir>/eval/<label>/<dataset>/, writes
<out_dir>/summary.md and <out_dir>/summary.json)
"""
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from registry import COMPARE, PAPER, SIGMA_EVAL  # noqa: E402
from wandb_log import SCALE  # noqa: E402

ORDER = ("pickscore", "clipscore", "hpsv2", "aesthetic", "imagereward", "ocr", "geneval")


def load(out):
    """label -> metric -> {sample_id: score at paper scale}. Padded duplicates from the
    distributed sampler share a sample_id; the first is kept. GenEval repeats each prompt
    four times, so samples are keyed by sample_id, not prompt."""
    runs = {}
    for p in sorted(glob.glob(os.path.join(out, "eval", "*", "*", "evaluation_results.jsonl"))):
        label = p.split(os.sep)[-3]
        for line in open(p):
            r = json.loads(line)
            for k, v in r.get("scores", {}).items():
                if k in SCALE and isinstance(v, (int, float)) and v != -10.0:
                    runs.setdefault(label, {}).setdefault(k, {}).setdefault(r["sample_id"], v * SCALE[k][1])
    return runs


def paired(a, b):
    keys = sorted(set(a) & set(b))
    d = [b[k] - a[k] for k in keys]
    n = len(d)
    if n < 2:
        return None
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    se = sd / math.sqrt(n)
    return {"n": n, "diff": mean, "se": se, "t": mean / se if se else float("nan")}


def fmt(v, metric):
    return f"{v:.3f}" if metric in ("aesthetic", "imagereward") else f"{v:.2f}"


def main(out):
    runs = load(out)
    if not runs:
        sys.exit(f"no evaluation_results.jsonl under {out}/eval")
    summary = {"runs": {}, "paired": {}}
    lines = ["# Additional evaluations", "",
             "Means on the paper's scale (PickScore x26, ClipScore/HPS/OCR/GenEval x100), full test sets, "
             "40 steps, CFG 4.5. n = unique samples.", "",
             "| checkpoint | " + " | ".join(SCALE[m][0] for m in ORDER) + " |",
             "|---|" + "---|" * len(ORDER)]
    for label in sorted(runs):
        summary["runs"][label] = {SCALE[m][0]: {"mean": sum(v.values()) / len(v), "n": len(v)}
                                  for m, v in runs[label].items()}
        cells = [fmt(summary["runs"][label][SCALE[m][0]]["mean"], m) if m in runs[label] else "" for m in ORDER]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    for section, pairs in COMPARE.items():
        rows = []
        for a, b in pairs:
            if a not in runs or b not in runs:
                continue
            for m in ORDER:
                if m in runs[a] and m in runs[b]:
                    r = paired(runs[a][m], runs[b][m])
                    if r:
                        summary["paired"].setdefault(section, []).append({"a": a, "b": b, "metric": SCALE[m][0], **r})
                        rows.append(f"| {b} - {a} | {SCALE[m][0]} | {r['n']} | {r['diff']:+.3f} | {r['se']:.3f} | {r['t']:+.2f} |")
        if rows:
            lines += ["", f"## {section}", "", "Paired per-sample difference (|t| >= 2 ~ p < 0.05):", "",
                      "| comparison | metric | n | diff | SE | t |", "|---|---|---|---|---|---|"] + rows

    exp2 = [lb for lb in sorted(runs) if lb.startswith("exp2_")]
    if exp2:
        names = [SCALE[m][0] for m in ORDER]
        lines += ["", "## Exp 2 next to the paper", "",
                  "2 sigma_eval (ties below): " + ", ".join(f"{n} {2 * s:g}" for n, s in zip(names, SIGMA_EVAL)), "",
                  "| system | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for name, vals in PAPER.items():
            lines.append(f"| paper: {name} | " + " | ".join(fmt(v, m) for v, m in zip(vals, ORDER)) + " |")
        for lb in exp2:
            r = summary["runs"][lb]
            lines.append(f"| **{lb}** | " + " | ".join(fmt(r[n]["mean"], m) if n in r else "" for n, m in zip(names, ORDER)) + " |")
        summary["paper"] = PAPER

    text = "\n".join(lines) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(text)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
