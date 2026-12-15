import importlib.util
import os

import ml_collections

def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

base = load_source("base", os.path.join(os.path.dirname(__file__), "base.py"))

def compressibility():
    config = base.get_config()

    config.pretrained.model = os.path.join(os.getcwd(), "pretrained/stable-diffusion-3.5-medium")
    config.dataset = os.path.join(os.getcwd(), "datasets/pickscore")

    config.use_lora = True

    config.sample.batch_size = 8
    config.sample.num_batches_per_epoch = 4

    config.train.batch_size = 4
    config.train.gradient_accumulation_steps = 2

    config.prompt_fn = "general_ocr"

    config.reward_fn = {"jpeg_compressibility": 1}
    config.per_prompt_stat_tracking = True
    return config

def mopd():
    config = compressibility()
    config.dataset = os.path.join(os.getcwd(), "datasets/pickscore")

    config.pretrained.model = os.path.join(os.getcwd(), "pretrained/stable-diffusion-3.5-medium")
    config.sample.num_steps = 10
    config.sample.eval_num_steps = 40
    config.sample.guidance_scale = 4.5
    config.sample.teacher_guidance_scale = 4.5

    config.resolution = 512
    config.run_project = "flow_grpo"

    config.sample.train_batch_size = 3
    config.sample.num_image_per_prompt = 1
    config.sample.num_batches_per_epoch = 3
    assert config.sample.num_batches_per_epoch % 3 == 0, (
        "Please set config.sample.num_batches_per_epoch to a multiple of "
        "len(config.train.teachers) (=3 here)."
    )
    config.sample.test_batch_size = 16

    config.train.batch_size = config.sample.train_batch_size
    config.train.gradient_accumulation_steps = config.sample.num_batches_per_epoch
    config.train.num_inner_epochs = 1
    config.train.timestep_fraction = 0.99

    config.sample.global_std = False
    config.sample.same_latent = False
    config.train.ema = True
    config.mixed_precision = "fp16"

    config.sample.noise_level = 0.0

    config.save_freq = 30
    config.eval_freq = 30

    config.reward_fn = ml_collections.ConfigDict()
    config.proxy_reward_fn = {}
    config.prompt_fn = "general_ocr"

    pickscore_lora = os.path.join(os.getcwd(), "pretrained/DiffusionOPD-weights/AesTeacher/lora")
    pickscore_teacher_gs = 4.5
    ocr_lora = os.path.join(os.getcwd(), "pretrained/DiffusionOPD-weights/OCRTeacher/lora")
    ocr_teacher_gs = 4.5
    geneval_lora = os.path.join(os.getcwd(), "pretrained/DiffusionOPD-weights/GenEvalTeacher/lora")
    # Follow DiffusionOPD's per-teacher CFG settings. The DiffusionNFT-trained
    # GenEval teacher and its reference use conditional predictions only.
    geneval_teacher_gs = 1.0
    config.train.teachers = [
        {
            "name": "pickscore",
            "dataset": os.path.join(os.getcwd(), "datasets/pickscore"),
            "lora_path": pickscore_lora,
            "proxy_reward": {"pickscore": 1.0},
            "prompt_fn": "general_ocr",
            "guidance_scale": pickscore_teacher_gs,
        },
        {
            "name": "ocr",
            "dataset": os.path.join(os.getcwd(), "datasets/ocr"),
            "lora_path": ocr_lora,
            "proxy_reward": {"ocr": 1.0},
            "prompt_fn": "general_ocr",
            "guidance_scale": ocr_teacher_gs,
        },
        {
            "name": "geneval",
            "dataset": os.path.join(os.getcwd(), "datasets/geneval"),
            "lora_path": geneval_lora,
            "proxy_reward": {"geneval": 1.0},
            "prompt_fn": "geneval",
            "guidance_scale": geneval_teacher_gs,
        },
    ]
    config.train.beta = 0.0

    config.run_name = "[MOPD + SD3.5-M + PickScore+OCR+GenEval]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"

    return config


def sopd_base():
    """Shared single-teacher OPD defaults for SD3.5-M.

    Mirrors `mopd()` but without the multi-teacher-specific assertion;
    each `sopd_*` wrapper only needs to set the dataset, prompt_fn,
    a single `config.train.teachers` entry, and the run/save name.
    """
    config = compressibility()

    config.pretrained.model = os.path.join(os.getcwd(), "pretrained/stable-diffusion-3.5-medium")
    config.sample.num_steps = 10
    config.sample.eval_num_steps = 40
    config.sample.guidance_scale = 4.5
    config.sample.teacher_guidance_scale = 4.5

    config.resolution = 512
    config.run_project = "flow_grpo"

    config.sample.train_batch_size = 3
    config.sample.num_image_per_prompt = 1
    config.sample.num_batches_per_epoch = 3
    config.sample.test_batch_size = 16

    config.train.batch_size = config.sample.train_batch_size
    config.train.gradient_accumulation_steps = config.sample.num_batches_per_epoch
    config.train.num_inner_epochs = 1
    config.train.timestep_fraction = 0.99

    config.sample.global_std = False
    config.sample.same_latent = False
    config.train.ema = True
    config.mixed_precision = "fp16"

    config.sample.noise_level = 0.0

    config.save_freq = 30
    config.eval_freq = 30

    config.reward_fn = ml_collections.ConfigDict()
    config.proxy_reward_fn = {}
    config.train.beta = 0.0

    return config


def sopd_pickscore():
    config = sopd_base()

    pickscore_lora = os.path.join(os.getcwd(), "pretrained/DiffusionOPD-weights/AesTeacher/lora")
    pickscore_teacher_gs = 4.5

    config.dataset = os.path.join(os.getcwd(), "datasets/pickscore")
    config.prompt_fn = "general_ocr"
    config.train.teachers = [
        {
            "name": "pickscore",
            "dataset": os.path.join(os.getcwd(), "datasets/pickscore"),
            "lora_path": pickscore_lora,
            "proxy_reward": {"pickscore": 1.0},
            "prompt_fn": "general_ocr",
            "guidance_scale": pickscore_teacher_gs,
        },
    ]

    config.run_name = "[SOPD + SD3.5-M + PickScore]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"

    return config


def sopd_ocr():
    config = sopd_base()

    ocr_lora = os.path.join(os.getcwd(), "pretrained/DiffusionOPD-weights/OCRTeacher/lora")
    ocr_teacher_gs = 4.5

    config.dataset = os.path.join(os.getcwd(), "datasets/ocr")
    config.prompt_fn = "general_ocr"
    config.train.teachers = [
        {
            "name": "ocr",
            "dataset": os.path.join(os.getcwd(), "datasets/ocr"),
            "lora_path": ocr_lora,
            "proxy_reward": {"ocr": 1.0},
            "prompt_fn": "general_ocr",
            "guidance_scale": ocr_teacher_gs,
        },
    ]

    config.run_name = "[SOPD + SD3.5-M + OCR]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"

    return config


def sopd_geneval():
    config = sopd_base()

    geneval_lora = os.path.join(os.getcwd(), "pretrained/DiffusionOPD-weights/GenEvalTeacher/lora")
    # Match the GenEval guidance used in the multi-teacher recipe.
    geneval_teacher_gs = 1.0

    config.dataset = os.path.join(os.getcwd(), "datasets/geneval")
    config.prompt_fn = "geneval"
    config.train.teachers = [
        {
            "name": "geneval",
            "dataset": os.path.join(os.getcwd(), "datasets/geneval"),
            "lora_path": geneval_lora,
            "proxy_reward": {"geneval": 1.0},
            "prompt_fn": "geneval",
            "guidance_scale": geneval_teacher_gs,
        },
    ]

    config.run_name = "[SOPD + SD3.5-M + GenEval]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"

    return config


def sopd_pickscore_smoke():
    # Tiny single-teacher smoke test: pickscore reward only, tiny eval/train set,
    # 1 sampling batch, no checkpoint saving. Validates the full OPD loop fast.
    config = sopd_pickscore()
    smoke_ds = os.path.join(os.getcwd(), "datasets/pickscore_smoke")
    config.dataset = smoke_ds
    config.train.teachers[0]["dataset"] = smoke_ds
    config.sample.test_batch_size = 8
    config.sample.num_batches_per_epoch = 1
    config.train.gradient_accumulation_steps = 1
    config.eval_freq = 1
    config.save_freq = 100000
    config.run_name = "[SMOKE SOPD PickScore]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_smoke():
    # 2-node multi-teacher smoke: full 3-teacher (Aes/OCR/GenEval LoRAs) OPD
    # distillation on a tiny shared dataset. Uses pickscore as the proxy reward for
    # ALL teachers because the ocr/geneval reward backends don't build on aarch64
    # (paddle segfaults, mmcv build fails). Distillation is unaffected (beta=0);
    # this validates 3-teacher round-robin + multi-node NCCL.
    config = mopd()
    smoke_ds = os.path.join(os.getcwd(), "datasets/pickscore_smoke")
    for t in config.train.teachers:
        t["dataset"] = smoke_ds
        t["prompt_fn"] = "general_ocr"
        t["proxy_reward"] = {"pickscore": 1.0}
    config.dataset = smoke_ds
    config.prompt_fn = "general_ocr"
    config.sample.test_batch_size = 8
    config.sample.num_batches_per_epoch = 3   # = len(teachers); required by mopd assertion
    config.train.gradient_accumulation_steps = 3
    config.eval_freq = 1
    config.save_freq = 100000
    config.run_name = "[SMOKE MOPD 3teacher pickproxy]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_pickproxy():
    # Use full training splits and small PickScore monitoring sets.
    # With deterministic rollouts, the loss is squared error on the transition
    # mean. Proxy rewards are logged separately and do not enter the loss.
    config = mopd()
    runds = {
        "pickscore": os.path.join(os.getcwd(), "datasets/pickscore_run"),
        "ocr": os.path.join(os.getcwd(), "datasets/ocr_run"),
        "geneval": os.path.join(os.getcwd(), "datasets/geneval_run"),
    }
    for t in config.train.teachers:
        t["dataset"] = runds[t["name"]]
        t["proxy_reward"] = {"pickscore": 1.0}
    config.eval_freq = 1000          # tiny test sets; effectively epoch-0 only
    config.save_freq = 30            # checkpoint every 30 epochs
    config.run_name = "[MOPD SD3.5-M Aes+OCR+GenEval pickproxy]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_curve():
    # training-env baseline: DiffusionOPD's exact MOPD recipe, bounded + frequent checkpoints
    # so we can plot its TRAINING DYNAMICS (their released student gives only a static endpoint).
    config = mopd()
    config.num_epochs = 300          # bounded (their default = 100000 walltime-bound)
    config.save_freq = 20            # snapshot every 20 epochs -> ~15 trajectory points
    # Score saved checkpoints offline to avoid loading PaddleOCR and Mask2Former
    # in the training workers. The mean MSE objective requires no reward model.
    config.eval_freq = 100000        # effectively never eval in-training
    for t in config.train.teachers:
        t["proxy_reward"] = {}       # -> proxy_reward_fn = None, no scorer loaded/called
    config.per_prompt_stat_tracking = False
    config.run_name = "mopd_curve"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex():
    # CARE-OPD (our method): reward extrapolation. Per-step target becomes
    #   mu_ref + lambda*(mu_teacher - mu_ref),  lambda>1 -> student SURPASSES teachers.
    # Identical to mopd_pickproxy otherwise -> clean A/B vs the DiffusionOPD baseline
    # (checkpoint-751, which == lambda 1.0). Knob: config.train.reward_extrapolation_lambda.
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.5
    config.run_name = "[CAREX MOPD lambda1.5]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_smoke():
    # tiny smoke for the reward-extrapolation code path (ref-mean + extrapolated target).
    config = mopd_smoke()
    config.train.reward_extrapolation_lambda = 1.5
    config.run_name = "[SMOKE CAREX lambda1.5]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_l125():
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.25
    config.run_name = "[CAREX MOPD lambda1.25]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_l200():
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 2.0
    config.run_name = "[CAREX MOPD lambda2.0]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_perteacher():
    # CARE-OPD per-teacher lambda: the quality/aesthetics teacher (slot "pickscore")
    # has no headroom past its operating point (LoRA-scale probe: preference metrics
    # peak at alpha~1), so keep it at lambda=1.0; OCR/GenEval still gain under trained
    # extrapolation, so push them to lambda=1.5. Tests whether we get high PickScore
    # (from aes=1.0) AND high OCR/GenEval (from 1.5) in a single student.
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.0  # default for any unlisted teacher
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.0,   # aesthetics/quality teacher slot -> match (no extrapolation)
        "ocr": 1.5,
        "geneval": 1.5,
    }
    config.run_name = "[CAREX MOPD perteacher aes1.0 ocr1.5 gen1.5]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_pt2():
    # Per-teacher lambda round 2: aes=1.25 (LoRA-scale probe shows preference metrics
    # still on-plateau at alpha=1.25 -> try to recover some Aesthetic/HPSv2 gain at no
    # PickScore cost), ocr/geneval=2.0 (global lambda=2.0 run had the best OCR/GenEval).
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.25,
        "ocr": 2.0,
        "geneval": 2.0,
    }
    config.run_name = "[CAREX MOPD perteacher aes1.25 ocr2.0 gen2.0]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_pt2_cont6h():
    # Warm-start continuation of dense pt2 from checkpoint-901 (4.92h) toward ~6h.
    # The student LoRA inits from the 901 checkpoint (constant LR, fresh optimizer);
    # the trainer restarts global_step at 0, so continuation checkpoint-N maps to
    # true step 901+N (offset when plotting). Stops on the Slurm --time budget.
    config = mopd_carex_pt2()
    config.train.lora_path = os.path.join(
        os.getcwd(), "logs/"
        "[CAREX MOPD perteacher aes1.25 ocr2.0 gen2.0]/checkpoints/checkpoint-901/lora"
    )
    config.num_epochs = 100000  # walltime-bound; --time controls the stop
    config.run_name = "[CAREX pt2 CONT from901]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_pt3():
    # Is there any value past lambda=2 for the structured teachers?
    # Same aes as pt2 (1.25) so the ONLY change vs pt2 is ocr/gen 2.0 -> 3.0.
    # Naive probes put alpha=3 past the cliff for both (ocr 0.686, gen 0.233), but
    # trained extrapolation is far more forgiving (trained gen@l2 0.966 vs naive 0.795),
    # so this measures the trained-regime frontier directly.
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.25,
        "ocr": 3.0,
        "geneval": 3.0,
    }
    config.run_name = "[CAREX MOPD perteacher aes1.25 ocr3.0 gen3.0]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_pt4():
    # Trained-frontier saturation point: ocr/gen 3.0 -> 5.0 (aes fixed at 1.25, same as
    # pt2/pt3 so the lambda-frontier curve 1.5->2->3->5 is strictly comparable).
    # pt3 showed the naive cliff does NOT transfer to training (lambda acts as a loss
    # weight past realizability); pt4 asks where trained gains actually saturate and
    # whether the borderline preference bleed seen at 3.0 grows.
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.25,
        "ocr": 5.0,
        "geneval": 5.0,
    }
    config.run_name = "[CAREX MOPD perteacher aes1.25 ocr5.0 gen5.0]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_g15():
    # OFAT gen-axis LOW: ONLY change vs pt2 is gen 2.0 -> 1.5 (aes/ocr fixed).
    # Tests whether the naive-probe GenEval peak (~1.25) transfers to training,
    # and gives the gen axis a third point {1.5, 2, 3} at fixed ocr=2.
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.25,
        "ocr": 2.0,
        "geneval": 1.5,
    }
    config.run_name = "[CAREX MOPD perteacher aes1.25 ocr2.0 gen1.5]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_g30():
    # OFAT gen-axis HIGH: ONLY change vs pt2 is gen 2.0 -> 3.0. Together with
    # mopd_carex_o30 this completes the 2x2 factorial {ocr,gen} x {2,3} whose
    # (2,2)/(3,3) corners are pt2/pt3 -> decomposes pt3's +0.45 OCR / +0.56 Gen
    # gains into per-axis main effects and an interaction term.
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.25,
        "ocr": 2.0,
        "geneval": 3.0,
    }
    config.run_name = "[CAREX MOPD perteacher aes1.25 ocr2.0 gen3.0]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_o30():
    # OFAT ocr-axis HIGH: ONLY change vs pt2 is ocr 2.0 -> 3.0 (other half of the
    # 2x2 factorial with pt2/pt3). Also isolates the OCR->GenEval spillover:
    # pt3/pt4 sub-metrics hinted counting improves when the OCR teacher is pushed.
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.25,
        "ocr": 3.0,
        "geneval": 2.0,
    }
    config.run_name = "[CAREX MOPD perteacher aes1.25 ocr3.0 gen2.0]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_a15():
    # OFAT aes-axis HIGH: ONLY change vs pt2 is aes 1.25 -> 1.5. The 1.0-vs-1.25
    # pair (p4-pt1 vs p4-pt2, single-point) already showed 1.25 recovers Aes/HPS
    # at zero PickScore cost; the naive probe says preference drops by 1.5 -- does
    # the trained regime keep the plateau one more step, or does PickScore bleed?
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.5,
        "ocr": 2.0,
        "geneval": 2.0,
    }
    config.run_name = "[CAREX MOPD perteacher aes1.5 ocr2.0 gen2.0]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_fieldpt():
    # Use the per-teacher budgets selected by the weight-space probe.
    # The order is preference, OCR and GenEval.
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.0,
        "ocr": 2.0,
        "geneval": 1.25,
    }
    config.run_name = "[CAREX MOPD perteacher aes1.0 ocr2.0 gen1.25]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_grid():
    # 3D lambda-grid sweep (aes x ocr x gen response surface). One config serves all
    # cells: the triple comes from environment variables CAREX_AES / CAREX_OCR /
    # CAREX_GEN (e.g. 1.25 / 3 / 5), set via sbatch --export at submission.
    # Grid: aes {1, 1.25, 1.5} x ocr {1.5, 2, 3, 5} x gen {1.5, 2, 3, 5}, with the
    # (1,1,1) baseline as origin; existing pt1/pt2/pt3/pt4/g15/g30/o30/a15/global-1.5
    # cover 9 cells, the rest are launched from this config.
    import os
    a = float(os.environ["CAREX_AES"])
    o = float(os.environ["CAREX_OCR"])
    g = float(os.environ["CAREX_GEN"])
    config = mopd_pickproxy()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": a,
        "ocr": o,
        "geneval": g,
    }
    config.run_name = f"[CAREX GRID a{a:g} o{o:g} g{g:g}]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_perteacher_smoke():
    # tiny smoke to validate the per-teacher-lambda code path (per-sample lambda that
    # survives the cross-teacher concat+shuffle; mixed extrapolate/match in one minibatch).
    config = mopd_smoke()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.0,
        "ocr": 1.5,
        "geneval": 1.5,
    }
    config.run_name = "[SMOKE CAREX perteacher]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_pickproxy_densesave():
    # Curve-density retrain: identical to mopd_pickproxy (seed 42, same everything) but
    # checkpoints every 3 steps -> dense 0-1h online curve. Reproduces the original
    # trajectory; validated by comparing dense-181 to the original run's step-181.
    config = mopd_pickproxy()
    config.save_freq = 3
    config.run_name = "[MOPD pickproxy densesave]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_carex_pt2_densesave():
    config = mopd_carex_pt2()
    config.save_freq = 3
    config.run_name = "[CAREX pt2 densesave]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def get_config(name):
    return globals()[name]()
