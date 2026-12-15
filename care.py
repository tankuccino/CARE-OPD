"""Launch CARE-OPD experiments on one CUDA node from any working directory."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
RECIPES = {
    "dense": ("dense", "mopd_carex_pt2"),
    "single": ("single_point", "mopd_single_online_pt2"),
    "prefix": ("single_point", "mopd_single_online_pt2_prefix"),
    "diffusionopd": ("dense", "mopd_pickproxy"),
    "danceopd": ("single_point", "mopd_danceopd_baseline"),
}


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="action")
    train = sub.add_parser("train", help="train a student LoRA")
    train.add_argument("recipe", choices=RECIPES)
    train.add_argument("--config", help="override the config function in the selected recipe")
    train.add_argument("--steps", type=positive, default=751)
    ev = sub.add_parser("eval", help="evaluate a student, a teacher or the base model")
    ev.add_argument("checkpoint", help="directory containing lora/, or 'base'")
    ev.add_argument("--dataset", required=True, choices=["pickscore", "ocr", "geneval", "drawbench"])
    ev.add_argument("--max-samples", type=positive)
    ev.add_argument("--fixed-seed-base", type=int)
    ev.add_argument("--legacy-padding", action="store_true")
    ev.add_argument("--save-images", action="store_true")
    ev.add_argument("--defer-scoring", action="store_true", help="save images without reward models")
    for cmd, port in [(train, 29513), (ev, 29505)]:
        cmd.add_argument("--gpus", type=positive, default=4)
        cmd.add_argument("--port", type=positive, default=port)
        cmd.add_argument("--output", type=Path, help="output path relative to the caller")
        cmd.add_argument("--dry-run", action="store_true", help="print command only")
    return p


def command(args):
    if args.action == "train":
        trainer, config = RECIPES[args.recipe]
        name = args.config or args.recipe
        config_name = args.config or config
        config_file = "ablations" if trainer == "dense" and config_name.startswith("control_") else trainer
        out = (args.output or ROOT / "runs" / name).resolve()
        cmd = ["accelerate", "launch"]
        if args.gpus > 1:
            cmd += ["--config_file", "configs/accelerate/multi_gpu.yaml"]
        else:
            cmd += ["--mixed_precision", "fp16", "--dynamo_backend", "no"]
        cmd += ["--num_machines", "1", "--num_processes", str(args.gpus),
                "--main_process_port", str(args.port), "-m", f"care_opd.trainers.{trainer}",
                "--config", f"configs/{config_file}.py:{config_name}",
                f"--config.max_steps={args.steps}", f"--config.run_name={name}",
                f"--config.save_dir={out}", f"--config.save_eval_dir={out / 'monitor'}"]
    else:
        checkpoint = None if args.checkpoint == "base" else Path(args.checkpoint).resolve()
        parent = checkpoint or ROOT / "runs" / "base"
        out = (args.output or parent / "eval" / args.dataset).resolve()
        cmd = ["torchrun", f"--nproc_per_node={args.gpus}", f"--master_port={args.port}",
               "--module", "care_opd.evaluation", "--model_type", "sd3", "--dataset", args.dataset,
               "--output_dir", str(out), "--num_inference_steps", "40",
               "--guidance_scale", "4.5", "--resolution", "512", "--mixed_precision", "fp16"]
        if checkpoint:
            cmd += ["--checkpoint_path", str(checkpoint)]
        for key in ("fixed_seed_base", "max_samples"):
            if getattr(args, key) is not None:
                cmd += ["--" + key, str(getattr(args, key))]
        for key in ("legacy_padding", "save_images", "defer_scoring"):
            if getattr(args, key):
                cmd.append("--" + key)
    return ROOT, cmd, out


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if getattr(args, "config", None) and not args.config.isidentifier():
        p.error("--config must name a function in the selected configuration file")
    cwd, cmd, out = command(args)
    print(f"Working directory: {cwd}\n{shlex.join(cmd)}", flush=True)
    if args.dry_run:
        return
    if not shutil.which(cmd[0]):
        p.error(f"{cmd[0]} not found. Activate the appropriate environment first.")
    if not (cwd / "pretrained/stable-diffusion-3.5-medium/model_index.json").is_file():
        p.error("Missing SD3.5-Medium. See bash scripts/download_weights.sh train in README.md.")
    if args.action == "eval" and args.checkpoint != "base":
        if not (Path(args.checkpoint) / "lora").is_dir():
            p.error("Pass the checkpoint directory containing lora/.")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error(f"{out} is not empty. Choose another --output to preserve prior results.")
    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("HF_HOME", str(ROOT / ".cache/hf"))
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(cwd), env.get("PYTHONPATH")]))
    subprocess.run(cmd, env=env, cwd=cwd, check=True)


if __name__ == "__main__":
    main()
