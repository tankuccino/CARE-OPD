"""Matched controls for loss weighting and single-teacher extrapolation."""
import os

from configs.dense import mopd_pickproxy, sopd_ocr, sopd_geneval


def _control_sopd(base, run_ds, tag, lam, n_gpu=1, loss_weight=1.0):
    # matched single-teacher control, dense, at the paper's batch: 36 rollouts per
    # update on any GPU count (3 per batch x 12/n_gpu batches x n_gpu); GA = num_batches ->
    # one optimizer step per epoch, so checkpoint-N = update N.
    # *_run = same train split with a 16-prompt test set (epoch-0 eval only); proxy_reward {}
    # keeps the reward scorers out of the training process. Full-set eval is run separately
    # on the saved checkpoints. loss_weight != 1 scales the loss (lambda=1, loss x2 matches
    # the lambda=2 gradient at initialization).
    config = base()
    run_ds = os.path.join(os.getcwd(), run_ds)
    config.dataset = run_ds
    for t in config.train.teachers:
        t["dataset"] = run_ds
        t["proxy_reward"] = {}
    config.train.reward_extrapolation_lambda = lam
    if loss_weight != 1.0:
        config.train.loss_weight_per_teacher = {t["name"]: loss_weight for t in config.train.teachers}
    config.sample.num_batches_per_epoch = 12 // n_gpu
    config.train.gradient_accumulation_steps = 12 // n_gpu
    config.eval_freq = 1000000
    config.save_freq = 30
    config.max_steps = 0  # 0 = unbounded; set with --config.max_steps=N
    suffix = f" lossx{loss_weight:g}" if loss_weight != 1.0 else ""
    config.run_name = f"[CONTROL SOPD {tag} dense lam{lam:g}{suffix}]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def _control_sopd_ocr(lam, n_gpu=1, loss_weight=1.0):
    return _control_sopd(sopd_ocr, "datasets/ocr_run", "OCR", lam, n_gpu, loss_weight)


def _control_sopd_gen(lam, n_gpu=1):
    return _control_sopd(sopd_geneval, "datasets/geneval_run", "GenEval", lam, n_gpu)


def _control_mopd(lams, weights=None, n_gpu=1):
    # three-teacher dense run at the paper's batch (36 rollouts per update, 12 per
    # teacher). Identical to mopd_pickproxy except: no proxy rewards (monitoring only, never
    # in the loss), no in-training eval, optional per-teacher loss weights. weights=lams with
    # lams=(1,1,1) is the lambda-weighted DiffusionOPD control: plain teacher targets whose
    # per-teacher gradient at initialization equals CARE-OPD's at those lambdas.
    names = ("pickscore", "ocr", "geneval")
    config = mopd_pickproxy()
    for t in config.train.teachers:
        t["proxy_reward"] = {}
    config.train.reward_extrapolation_lambda = 1.0
    config.train.reward_extrapolation_lambda_per_teacher = dict(zip(names, lams))
    if weights:
        config.train.loss_weight_per_teacher = dict(zip(names, weights))
    config.sample.num_batches_per_epoch = 12 // n_gpu
    config.train.gradient_accumulation_steps = 12 // n_gpu
    config.eval_freq = 1000000
    config.save_freq = 30
    config.max_steps = 0
    tag = "lam" + "-".join(f"{x:g}" for x in lams)
    if weights:
        tag += " w" + "-".join(f"{x:g}" for x in weights)
    config.run_name = f"[CONTROL MOPD dense {tag}]"
    config.save_dir = f"logs/{config.run_name}"
    config.save_eval_dir = f"log_save_images/{config.run_name}"
    return config


def control_sopd_ocr_l1():
    return _control_sopd_ocr(1.0)


def control_sopd_ocr_l2():
    return _control_sopd_ocr(2.0)


def control_sopd_ocr_l1_4gpu():
    return _control_sopd_ocr(1.0, n_gpu=4)


def control_sopd_ocr_l2_4gpu():
    return _control_sopd_ocr(2.0, n_gpu=4)


# Batch 1 (4 GPUs per run). Exp 2: lambda-weighted DiffusionOPD, initial gradient matched to
# CARE-OPD pt2 (1.25, 2, 2) and pt3 (1.25, 3, 3).
def control_mopd_w_pt2_4gpu():
    return _control_mopd((1.0, 1.0, 1.0), weights=(1.25, 2.0, 2.0), n_gpu=4)


def control_mopd_w_pt3_4gpu():
    return _control_mopd((1.0, 1.0, 1.0), weights=(1.25, 3.0, 3.0), n_gpu=4)


# Exp 3: single-teacher GenEval, lambda=1 vs 2.
def control_sopd_gen_l1_4gpu():
    return _control_sopd_gen(1.0, n_gpu=4)


def control_sopd_gen_l2_4gpu():
    return _control_sopd_gen(2.0, n_gpu=4)


# Exp 4: single-teacher OCR, lambda=1 with the loss doubled (initial gradient of lambda=2).
def control_sopd_ocr_l1x2_4gpu():
    return _control_sopd_ocr(1.0, n_gpu=4, loss_weight=2.0)


def get_config(name):
    return globals()[name]()
