# Soft-blend inference-time extrapolation: sample with the MULTI-teacher field
#   v = v_ref + sum_m lam_m * (v_m - v_ref)      (no task routing, all teachers on
# every prompt), probe protocol (same prompts/seeds as reward_probe_v2 /
# extrap_field_probe). Closes the "is oracle routing really the stronger
# inference-time form?" question for the frontier argument.
import os, json, argparse
import numpy as np
import torch
from diffusers import StableDiffusion3Pipeline
from diffusers.utils.torch_utils import randn_tensor
from peft import PeftModel
from care_opd.rewards.scorers import multi_score

p = argparse.ArgumentParser()
p.add_argument("--lams", default="1.25,3,3")   # aes,ocr,gen
p.add_argument("--dataset", default="pickscore", choices=["pickscore","ocr","geneval"])
p.add_argument("--rewards", default="pickscore")
p.add_argument("--n", type=int, default=32)
p.add_argument("--start", type=int, default=0)   # shard offset (full-suite runs)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--steps", type=int, default=40)
p.add_argument("--gs", type=float, default=4.5)
p.add_argument("--out", default="")
args = p.parse_args()

LAMS = dict(zip(("pickscore","ocr","geneval"), (float(x) for x in args.lams.split(","))))
REWARDS = [r for r in args.rewards.split(",") if r]
root = os.getcwd()

if args.dataset == "geneval":
    metas = [json.loads(l) for l in open(f"{root}/datasets/geneval/test_metadata.jsonl")][args.start : args.start + args.n]
    prompts = [m["prompt"] for m in metas]
else:
    prompts = [l.strip() for l in open(f"{root}/datasets/{args.dataset}/test.txt")][args.start : args.start + args.n]
    metas = [{}] * len(prompts)
print(f"blend probe lams={LAMS} dataset={args.dataset} N={len(prompts)}", flush=True)

torch.backends.cuda.matmul.allow_tf32 = True
base = f"{root}/pretrained/stable-diffusion-3.5-medium"
ADAPTERS = {"pickscore": "AesTeacher", "ocr": "OCRTeacher", "geneval": "GenEvalTeacher"}
pipe = StableDiffusion3Pipeline.from_pretrained(base, torch_dtype=torch.float16).to("cuda")
pipe.set_progress_bar_config(disable=True)
first = True
for slot, ad in ADAPTERS.items():
    path = f"{root}/pretrained/DiffusionOPD-weights/{ad}/lora"
    if first:
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, path, adapter_name=slot)
        first = False
    else:
        pipe.transformer.load_adapter(path, adapter_name=slot)
pipe.transformer.eval()

sched = pipe.scheduler
sched.set_timesteps(args.steps, device="cuda")
sigmas = sched.sigmas.float().cuda()
tsteps = sched.timesteps.cuda()

def v_cfg(z, j, pe, npe, ppe, nppe):
    zin = torch.cat([z, z]).half()
    tin = tsteps[j].expand(zin.shape[0])
    out = pipe.transformer(hidden_states=zin, timestep=tin,
                           encoder_hidden_states=torch.cat([npe, pe]),
                           pooled_projections=torch.cat([nppe, ppe]),
                           return_dict=False)[0].float()
    u, c = out.chunk(2)
    return u + args.gs * (c - u)

@torch.no_grad()
def sample_blend(pb, seed):
    pe, npe, ppe, nppe = pipe.encode_prompt(
        prompt=pb, prompt_2=None, prompt_3=None, negative_prompt="",
        do_classifier_free_guidance=True, device="cuda", num_images_per_prompt=1)
    gen = torch.Generator("cuda").manual_seed(seed)
    z = randn_tensor((len(pb), 16, 64, 64), generator=gen, device=torch.device("cuda"),
                     dtype=torch.float16).float()
    for j in range(args.steps):
        with pipe.transformer.disable_adapter():
            vr = v_cfg(z, j, pe, npe, ppe, nppe)
        v = vr.clone()
        for slot in ADAPTERS:
            pipe.transformer.set_adapter(slot)
            vt = v_cfg(z, j, pe, npe, ppe, nppe)
            v = v + LAMS[slot] * (vt - vr)
        z = z - (sigmas[j] - sigmas[j + 1]) * v
    lat = (z.half() / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(lat).sample
    return (img / 2 + 0.5).clamp(0, 1).float()

scorer = multi_score(torch.device("cuda"), {r: 1.0 for r in REWARDS})
per_prompt = {}
for i in range(0, len(prompts), args.bs):
    pb, mb = prompts[i:i + args.bs], metas[i:i + args.bs]
    imgs = sample_blend(pb, seed=1000 + args.start + i)
    sc, _ = scorer(imgs, pb, mb, only_strict=False)
    for k, v in sc.items():
        per_prompt.setdefault(k, []).extend([float(x) for x in v])
means = {k: float(np.mean([x for x in v if x != -10.0])) for k, v in per_prompt.items()}
out = args.out or f"probe_out/blend_{args.dataset}.json"
json.dump({"lams": LAMS, "dataset": args.dataset, "results": {"mean": means, "per_prompt": per_prompt}}, open(out, "w"))
print("MEANS " + json.dumps(means), flush=True)
print("wrote", out, flush=True)
