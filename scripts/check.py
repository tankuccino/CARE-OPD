"""Check training flags, prompt splits and evaluation commands without CUDA."""
import csv
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from absl import flags
from ml_collections import config_flags

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from care import ROOT, RECIPES, command, parser
from experiments.ablations.registry import TRAIN


def check_train(recipe, config=None):
    args = ["train", recipe]
    if config:
        args.extend(["--config", config])
    wd, cmd, out = command(parser().parse_args(args))
    argv = ["check", *cmd[cmd.index("--config"):]]
    previous = Path.cwd()
    try:
        os.chdir(wd)
        registry = flags.FlagValues()
        config_flags.DEFINE_config_file("config", "configs/base.py", "training",
                                        flag_values=registry, sys_argv=argv)
        registry(argv)
        c = registry.config
    finally:
        os.chdir(previous)
    assert c.max_steps == 751 and c.save_dir == str(out)
    assert (wd / "configs/accelerate/multi_gpu.yaml").is_file()
    trainer = cmd[cmd.index("-m") + 1]
    assert trainer == "care_opd.trainers." + RECIPES[recipe][0]
    assert (wd / (trainer.replace(".", "/") + ".py")).is_file()
    for teacher in c.train.teachers:
        split = Path(teacher["dataset"])
        assert split.is_dir() and split.parent == ROOT / "datasets", split
        assert Path(teacher["lora_path"]).is_relative_to(ROOT / "pretrained")
    assert Path(c.pretrained.model) == ROOT / "pretrained/stable-diffusion-3.5-medium"
    if config == "mopd_carex_grid":
        assert dict(c.train.reward_extrapolation_lambda_per_teacher) == {
            "pickscore": 1.25, "ocr": 3.0, "geneval": 5.0}
    if not config:
        assert int(c.sample.num_steps * c.train.timestep_fraction) == 9
        assert c.sample.noise_level == 0
        assert bool(c.train.get("single_point")) == (recipe in ("single", "prefix", "danceopd"))
        assert bool(c.train.get("single_point_prefix")) == (recipe == "prefix")
        if recipe in ("single", "prefix", "dense"):
            assert dict(c.train.reward_extrapolation_lambda_per_teacher) == {
                "pickscore": 1.25, "ocr": 2.0, "geneval": 2.0}
        if recipe == "prefix":
            assert all(not t["proxy_reward"] for t in c.train.teachers)
            assert not c.get("proxy_reward_fn")
    print("OK", config or recipe)


def check_eval():
    for ds, count in (("ocr", 1018), ("geneval", 2212), ("pickscore", 2048), ("drawbench", None)):
        wd, cmd, _ = command(parser().parse_args(
            ["eval", "base", "--dataset", ds, "--fixed-seed-base", "0", "--defer-scoring"]))
        assert "--checkpoint_path" not in cmd and "--fixed_seed_base" in cmd and "--defer_scoring" in cmd
        assert cmd[cmd.index("--module") + 1] == "care_opd.evaluation"
        assert (wd / "care_opd/evaluation.py").is_file()
        path = wd / "datasets" / ds
        ext = "_metadata.jsonl" if ds == "geneval" else ".txt"
        rows = (path / ("test" + ext)).read_text().splitlines()
        assert rows and (count is None or len(rows) == count), ds
        if ds == "geneval":
            assert all(json.loads(row)["prompt"] for row in rows)
        if count:
            run = path.with_name(ds + "_run")
            assert (run / ("train" + ext)).read_bytes() == (path / ("train" + ext)).read_bytes()
            assert len((run / ("test" + ext)).read_text().splitlines()) == 16
        print(f"OK {ds} ({len(rows)} prompts)")
    with (ROOT / "plots/scores.csv").open() as f:
        table = {row["Model"]: row for row in csv.DictReader(f)}
    assert table["CARE-OPD pt2"]["OCR_pct"] == "95.09"
    assert table["CARE-OPD single-point"]["GenEval_pct"] == "97.19"


if __name__ == "__main__":
    for name in RECIPES:
        check_train(name)
    with patch.dict(os.environ, CAREX_AES="1.25", CAREX_OCR="3", CAREX_GEN="5"):
        check_train("dense", "mopd_carex_grid")
    for name in [*TRAIN.values(), "control_sopd_ocr_l1_4gpu", "control_sopd_ocr_l2_4gpu"]:
        check_train("dense", name)
    for suffix in ("mumse", "vmse", "muklw", "vklw"):
        check_train("single", "mopd_single_online_pt2_" + suffix)
    for position in ("uniform", "low", "mid", "high"):
        check_train("single", "mopd_qpos_" + position)
    check_eval()
