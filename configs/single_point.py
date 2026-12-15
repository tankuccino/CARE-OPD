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
    config.num_epochs = 300          # UNUSED (while True, --time bounded)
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


def mopd_cachebuild():
    # Single-point: build the offline cache.
    # Sampling-only epochs (num_inner_epochs=0): v_ref(base-init student) rollouts with
    # DENSE all-step teacher means + ref means dumped to disk as fp16 shards. No training,
    # no monitor scoring, no checkpoints. One cache serves any later query-position / K /
    # lambda / per-teacher-lambda choice at training time.
    config = mopd_pickproxy()
    config.train.num_inner_epochs = 0        # skip the training phase entirely
    config.train.cache_ref = True            # always store ref means (CARE composition)
    config.train.cache_dump_dir = "cache/vref-base-dense"
    config.save_freq = 0                     # no checkpoints (weights never change)
    config.num_epochs = 300                  # UNUSED (while True, --time bounded); ~36 rollouts/epoch
    for t in config.train.teachers:
        t["proxy_reward"] = {}               # no monitor scoring during cache build
    config.run_name = "[LIGHTNING CACHEBUILD vref dense]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_offline_single():
    # Single-point: PURE OFFLINE single-point training from the v_ref cache.
    # No rollout, no teacher passes, no monitor during training — the sampling phase is
    # replaced by shard loads; j* and lambda are applied at load time. Same checkpoint
    # numbering as the online single-point run -> matched-update comparisons are direct.
    config = mopd_pickproxy()
    config.train.single_point = True
    config.train.offline_cache_dir = "cache/vref-base-dense"
    config.num_epochs = 3200                 # UNUSED (train loop is `while True`, --time bounded)
    for t in config.train.teachers:
        t["proxy_reward"] = {}               # no images generated -> no monitor
    config.run_name = "[LIGHTNING OFFLINE single vref]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_cachebuild_refresh():
    # Refresh cache build: rollouts from a TRAINED student checkpoint (env LOPD_INIT_LORA)
    # instead of base. ref means stay = base (disable_adapter). Env-driven so one config
    # serves every refresh point in the chain.
    config = mopd_cachebuild()
    config.train.lora_path = os.environ.get("LOPD_INIT_LORA", "")
    assert config.train.lora_path, "set LOPD_INIT_LORA for refresh cache builds"
    config.train.cache_dump_dir = os.environ.get("LOPD_CACHE_DIR", "cache/refresh")
    config.run_name = os.environ.get("LOPD_RUN_NAME", "[LIGHTNING CACHEBUILD refresh]")
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_offline_refresh():
    # Offline training phase AFTER a refresh: student initialized from LOPD_INIT_LORA,
    # trained on the refreshed cache LOPD_CACHE_DIR.
    config = mopd_offline_single()
    config.train.lora_path = os.environ.get("LOPD_INIT_LORA", "")
    assert config.train.lora_path, "set LOPD_INIT_LORA for refresh training phases"
    config.train.offline_cache_dir = os.environ.get("LOPD_CACHE_DIR", "cache/refresh")
    config.run_name = os.environ.get("LOPD_RUN_NAME", "[LIGHTNING OFFLINE refresh]")
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_offline_carex_pt2():
    # CARE-OPD x single-point composition: reward extrapolation (pt2's calibrated
    # per-teacher lambdas, the CARE balanced-best) trained PURELY OFFLINE from the
    # v_ref cache. ref means come from the cache -> extrapolation's marginal compute
    # cost is zero; lambda is applied at shard-load time by _load_offline_batch().
    config = mopd_offline_single()
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.25,
        "ocr": 2.0,
        "geneval": 2.0,
    }
    config.run_name = "[LIGHTNING OFFLINE CAREX pt2]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_offline_carex_pt3():
    # offline extrapolation at the STRUCTURED FRONTIER lambdas (pt3).
    # Tests whether preference bleed scales faster with lambda offline than online.
    config = mopd_offline_carex_pt2()
    config.train.reward_extrapolation_lambda_per_teacher = {
        "pickscore": 1.25,
        "ocr": 3.0,
        "geneval": 3.0,
    }
    config.run_name = "[LIGHTNING OFFLINE CAREX pt3]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_pickproxy_seed2():
    # Repeat the dense matching baseline with a second seed to measure run-to-run variation.
    config = mopd_pickproxy()
    config.seed = 20260705
    config.run_name = "[MOPD pickproxy seed2]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_offline_carex_pt3_tlin():
    # per-timestep lambda schedule, LINEAR decay. Structured lambdas start
    # at pt3 level (3.0) on the noisiest step and decay to 1 by the last trained step
    # (structure benefits early, texture harm late). Zero-sampling: same cache.
    config = mopd_offline_carex_pt3()
    config.train.lambda_timestep_schedule = "linear"
    config.run_name = "[LIGHTNING OFFLINE CAREX pt3 tlin]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_offline_carex_pt3_tcos():
    # per-timestep lambda schedule, COSINE decay (flatter near j=0,
    # steeper mid-trajectory).
    config = mopd_offline_carex_pt3()
    config.train.lambda_timestep_schedule = "cosine"
    config.run_name = "[LIGHTNING OFFLINE CAREX pt3 tcos]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_offline_single_seq():
    # Lightning-OPD-aligned cache consumption — deterministic shuffled
    # WITHOUT-replacement traversal (permutation = f(seed, block, slot); every shard
    # exactly once per block; ~20% never-visited pairs of with-replacement eliminated).
    # ONLY the shard order changes vs [LIGHTNING OFFLINE single vref]; j* stays uniform.
    config = mopd_offline_single()
    config.train.offline_traversal = "epoch_shuffle"
    config.run_name = "[LIGHTNING OFFLINE single seqtrav]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single_prefix():
    # Stop each on-policy rollout after the sampled transition.
    # Disable image monitoring because the prefix has no decoded image.
    config = mopd_single()
    config.train.single_point_prefix = True
    for t in config.train.teachers:
        t["proxy_reward"] = {}
    config.run_name = "[LIGHTNING ONLINE single PREFIX]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single_prefix_smoke():
    config = mopd_single_smoke()
    config.train.single_point_prefix = True
    for t in config.train.teachers:
        t["proxy_reward"] = {}
    config.run_name = "[SMOKE SINGLE PREFIX]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def _mopd_single_online_extrap(lam_dict, tag):
    # Online single-point training with per-teacher extrapolation and no offline cache.
    # Fills the design-matrix cell {single-point, extrapolation, on-policy}: the online
    # counterpart of offline training -> isolates the offline drift cost at matched lambda.
    # single-point draws one j* per batch and computes teacher AND ref means only at j*.
    config = mopd_single()   # single_point=True, online (no offline_cache_dir)
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = dict(lam_dict)
    config.run_name = f"[LIGHTNING ONLINE single EXTRAP {tag}]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def _mopd_single_online_v_extrap(lam_dict, tag):
    # Use velocity MSE with the same teacher budgets and query distribution.
    # Dividing the mean residual by the step size removes its schedule weighting.
    config = _mopd_single_online_extrap(lam_dict, tag)
    config.train.velocity_loss = True
    config.run_name = f"[ONLINE single V {tag}]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single_online_v_pt1():
    return _mopd_single_online_v_extrap({"pickscore": 1.0, "ocr": 2.0, "geneval": 2.0}, "pt1 (1/2/2)")


def mopd_single_online_v_pt2():
    return _mopd_single_online_v_extrap({"pickscore": 1.25, "ocr": 2.0, "geneval": 2.0}, "pt2 (1.25/2/2)")


def mopd_single_online_v_pt3():
    return _mopd_single_online_v_extrap({"pickscore": 1.25, "ocr": 3.0, "geneval": 3.0}, "pt3 (1.25/3/3)")


def mopd_single_online_pt1():
    return _mopd_single_online_extrap({"pickscore": 1.0, "ocr": 2.0, "geneval": 2.0}, "pt1 (1/2/2)")


def mopd_single_online_pt2():
    return _mopd_single_online_extrap({"pickscore": 1.25, "ocr": 2.0, "geneval": 2.0}, "pt2 (1.25/2/2)")


def mopd_single_online_pt2_prefix():
    """Algorithm 1 with the calibrated budgets and a truncated rollout."""
    config = mopd_single_online_pt2()
    config.train.single_point_prefix = True
    # A prefix has no decoded image for the training monitor.
    for teacher in config.train.teachers:
        teacher["proxy_reward"] = {}
    config.run_name = "care_opd_prefix"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single_online_pt3():
    return _mopd_single_online_extrap({"pickscore": 1.25, "ocr": 3.0, "geneval": 3.0}, "pt3 (1.25/3/3)")


def mopd_single_online_pt2_strat():
    # Assign query steps within a sampling batch by tiling a random permutation
    # of the eligible steps and taking one index per sample.
    config = mopd_single_online_pt2()
    config.train.single_point_stratified = True
    config.run_name = "[LIGHTNING ONLINE single EXTRAP pt2 STRATJ]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single_online_pt2_mumse():
    # Explicit mean MSE. At noise_level=0 the default loss has the same form.
    # The effective velocity-residual weight is dsigma_j^2.
    config = mopd_single_online_pt2()
    config.train.plain_mse = True
    config.run_name = "[LIGHTNING ONLINE single EXTRAP pt2 MU-MSE]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single_online_pt2_vmse():
    # Use velocity MSE with calibrated budgets and one shared uniform query.
    # All nine eligible steps have equal weight.
    config = mopd_single_online_pt2()
    config.train.plain_mse = True
    config.train.velocity_loss = True
    config.run_name = "[LIGHTNING ONLINE single EXTRAP pt2 V-MSE]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single_online_pt2_muklw():
    # Apply KL-derived variance weighting to the squared transition-mean residual.
    # The schedule and kl_sigma_weight determine the variance used in the loss.
    # The rollout remains deterministic.
    config = mopd_single_online_pt2()
    config.train.kl_sigma_weight = 0.7
    config.run_name = "[LIGHTNING ONLINE single EXTRAP pt2 MU-KLW]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single_online_pt2_vklw():
    # Objective-2x2 KL cell, v space (weighting-only, see muklw): velocity
    # residual (delta/dsigma) with the same schedule-derived sigma_t^2
    # normalization. w_j = 1/(2 sigma_t^2): last-two share 69.0%, max/min 62x --
    # the share-vs-shape partner of mu+MSE (equal 69% share, different profile).
    config = mopd_single_online_pt2()
    config.train.velocity_loss = True
    config.train.kl_sigma_weight = 0.7
    config.run_name = "[LIGHTNING ONLINE single EXTRAP pt2 V-KLW]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def _mopd_single_online_rep(base_fn, tag):
    # Replicate runs (2026-07-17): configuration and seed IDENTICAL to the base
    # arm; only the run directory differs. Purpose: measure single-point
    # run-to-run variability (multi-GPU fp16 kernel nondeterminism under a fixed
    # seed) for the noise floor -- three runs per core operating point.
    config = base_fn()
    config.run_name = config.run_name.replace("]", f" {tag}]")
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single_online_pt2_rep1():
    return _mopd_single_online_rep(mopd_single_online_pt2, "REP1")


def mopd_single_online_pt2_rep2():
    return _mopd_single_online_rep(mopd_single_online_pt2, "REP2")


def mopd_single_online_pt3_rep1():
    return _mopd_single_online_rep(mopd_single_online_pt3, "REP1")


def mopd_single_online_pt3_rep2():
    return _mopd_single_online_rep(mopd_single_online_pt3, "REP2")


def mopd_danceopd_baseline():
    # BASELINE B1: DanceOPD (arXiv 2606.27377, github.com/worldbench/DanceOPD) method
    # core ported into our harness for a controlled comparison: single-point plain
    # velocity-MSE at a Beta(5,2) low-noise-biased query step, per-sample teacher
    # routing, k=1, lambda=1 (match, no extrapolation, no ref forward). Kept from OUR
    # pipeline for control: CFG rollouts + CFG teacher queries (our teachers are
    # trained to be queried with CFG), SDE noise level, T=10, res 512, batch/LR/LoRA,
    # 3-slot round-robin (= their equal-weight routing). Literal-repo deltas (noted in
    # RESULTS): repo defaults are no-CFG, ODE rollout, T=16, res 1024, lr 2e-4, r=128.
    config = mopd_single()
    config.train.velocity_loss = True
    config.train.plain_mse = True
    config.train.single_point_bias = "low_t"
    config.run_name = "[BASELINE DanceOPD vMSE lowT single]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_danceopd_cont6h():
    # Warm-start continuation of the DanceOPD baseline from checkpoint-2371 (3.91h)
    # toward ~6h. Student LoRA inits from the 2371 checkpoint; global_step restarts
    # at 0, so continuation checkpoint-N maps to true step 2371+N. Walltime-bound.
    config = mopd_danceopd_baseline()
    config.train.lora_path = os.path.join(
        os.getcwd(), "logs/"
        "[BASELINE DanceOPD vMSE lowT single]/checkpoints/checkpoint-2371/lora"
    )
    config.num_epochs = 100000  # walltime-bound; --time controls the stop
    config.run_name = "[BASELINE DanceOPD CONT from2371]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_danceopd_smoke():
    # smoke for the DanceOPD baseline path (Beta-biased per-sample j* + plain vMSE).
    config = mopd_single_smoke()
    config.train.velocity_loss = True
    config.train.plain_mse = True
    config.train.single_point_bias = "low_t"
    config.run_name = "[SMOKE DanceOPD baseline]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def _mopd_single_online_pt2_qpos(bias):
    # Keep the teacher budgets and mean MSE fixed. Draw a separate index per
    # sample from a uniform distribution or a Beta distribution biased toward
    # low noise (5, 2), the middle (5, 5) or high noise (2, 5).
    config = mopd_single_online_pt2()
    config.train.single_point_bias = bias
    config.run_name = f"[LIGHTNING ONLINE single EXTRAP pt2 QPOS-{bias}]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_qpos_uniform():
    return _mopd_single_online_pt2_qpos("uniform")


def mopd_qpos_low():
    return _mopd_single_online_pt2_qpos("low_t")


def mopd_qpos_mid():
    return _mopd_single_online_pt2_qpos("mid_t")


def mopd_qpos_high():
    return _mopd_single_online_pt2_qpos("high_t")


def mopd_single_strat_smoke():
    # smoke for the stratified per-sample j* code path: vector j* through the
    # teacher/ref mean gather, heterogeneous-timestep scheduler step, T=1 packing,
    # and the cross-teacher concat+shuffle.
    config = mopd_single_smoke()
    config.train.single_point_stratified = True
    config.run_name = "[SMOKE SINGLE-POINT STRATJ]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single():
    # Each GPU draws one uniform index per local sampling batch.
    # The eligible steps are the same as in dense supervision.
    # Both trainers take one optimizer step per epoch. Compare checkpoints
    # by update count only when the accumulation schedules match.
    config = mopd_pickproxy()
    config.train.single_point = True
    config.run_name = "[LIGHTNING SINGLE-POINT K1 uniform]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def mopd_single_smoke():
    # smoke for the single-point code path (T=1 packed samples through concat+shuffle).
    config = mopd_smoke()
    config.train.single_point = True
    config.run_name = "[SMOKE SINGLE-POINT]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def sopd_ocr_sp_mu_l2():
    # E10 GATE, A-arm (mu-matching, status quo objective): single-teacher OCR,
    # ONLINE single-point, lambda=2. Minimal pair vs the v-arm below — the ONLY
    # difference is the loss weighting (dsigma^2-weighted mu-matching vs plain v-MSE).
    config = sopd_ocr()
    config.train.single_point = True
    config.train.reward_extrapolation_lambda = 2.0
    for t in config.train.teachers:
        t["proxy_reward"] = {}      # PaddleOCR crashes inside the training env's executor
    config.eval_freq = 1000000      # no in-training eval (same paddle crash risk)
    config.save_freq = 30
    config.run_name = "[E10 OCR sp mu l2]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def sopd_ocr_sp_v_l2():
    # E10 GATE, B-arm: identical except the loss is plain velocity MSE (delta/dsigma).
    config = sopd_ocr_sp_mu_l2()
    config.train.velocity_loss = True
    config.run_name = "[E10 OCR sp v l2]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def sopd_ocr_sp_muklw_l2():
    # Use the OCR teacher alone with a budget of 2. Apply the same variance
    # weighting as in the multi-teacher mean-KL ablation.
    config = sopd_ocr_sp_mu_l2()
    config.train.kl_sigma_weight = 0.7
    config.run_name = "[E10 OCR sp muKLW l2]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def sopd_ocr_sp_vklw_l2():
    # Single-teacher v+KL cell (see muklw above): velocity residual with the
    # same sigma_t^2 normalization.
    config = sopd_ocr_sp_mu_l2()
    config.train.velocity_loss = True
    config.train.kl_sigma_weight = 0.7
    config.run_name = "[E10 OCR sp vKLW l2]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


# ---- E10 completion (2026-07-27): single-teacher 2x2 controls for the other two
# teachers, each at its calibrated budget (aes lambda=1.25, gen lambda=2), mirroring
# the OCR control exactly (single-point, no proxy reward / in-training eval).

def _e10_common(config, lam, tag):
    config.train.single_point = True
    config.train.reward_extrapolation_lambda = lam
    for t in config.train.teachers:
        t["proxy_reward"] = {}
    config.eval_freq = 1000000
    config.save_freq = 30
    config.run_name = tag
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def sopd_aes_sp_mu_l125():
    return _e10_common(sopd_pickscore(), 1.25, "[E10 AES sp mu l1.25]")


def sopd_aes_sp_v_l125():
    config = _e10_common(sopd_pickscore(), 1.25, "[E10 AES sp v l1.25]")
    config.train.velocity_loss = True
    return config


def sopd_aes_sp_muklw_l125():
    config = _e10_common(sopd_pickscore(), 1.25, "[E10 AES sp muKLW l1.25]")
    config.train.kl_sigma_weight = 0.7
    return config


def sopd_aes_sp_vklw_l125():
    config = _e10_common(sopd_pickscore(), 1.25, "[E10 AES sp vKLW l1.25]")
    config.train.velocity_loss = True
    config.train.kl_sigma_weight = 0.7
    return config


def sopd_gen_sp_mu_l2():
    return _e10_common(sopd_geneval(), 2.0, "[E10 GEN sp mu l2]")


def sopd_gen_sp_v_l2():
    config = _e10_common(sopd_geneval(), 2.0, "[E10 GEN sp v l2]")
    config.train.velocity_loss = True
    return config


def sopd_gen_sp_muklw_l2():
    config = _e10_common(sopd_geneval(), 2.0, "[E10 GEN sp muKLW l2]")
    config.train.kl_sigma_weight = 0.7
    return config


def sopd_gen_sp_vklw_l2():
    config = _e10_common(sopd_geneval(), 2.0, "[E10 GEN sp vKLW l2]")
    config.train.velocity_loss = True
    config.train.kl_sigma_weight = 0.7
    return config


def get_config(name):
    return globals()[name]()
