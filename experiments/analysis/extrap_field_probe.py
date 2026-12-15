# E-V5: FUNCTION-SPACE extrapolation probe. Instead of scaling teacher LoRA weights
# (reward_probe_v2: W0 + alpha*dW, walks off-manifold in weight space), sample with the
# per-state extrapolated velocity field  v = v_ref + lam*(v_teacher - v_ref)  -- exactly
# the object the CARE-OPD training target is built from. Same protocol as v2 elsewhere
# (prompts, seeds 1000+batch, 40 steps, gs 4.5, 512px, same scorers) so the two
# landscapes overlay directly; lam=0/1 must reproduce v2's alpha=0/1 (sampler anchors).
# Predicted ordering: weight-probe optimum <= function-probe optimum <= trained optimum
# (removes the weight-space curvature error, keeps the no-projection compounding error).
#   python -m experiments.analysis.extrap_field_probe --adapter OCRTeacher --dataset ocr --rewards ocr
import os, json, argparse
import numpy as np
import torch
from diffusers import StableDiffusion3Pipeline
from diffusers.utils.torch_utils import randn_tensor
from peft import PeftModel
from care_opd.rewards.scorers import multi_score

p = argparse.ArgumentParser()
p.add_argument("--adapter", default="AesTeacher")
p.add_argument("--dataset", default="pickscore", choices=["pickscore", "ocr", "geneval"])
p.add_argument("--rewards", default="aesthetic,pickscore,clipscore,hpsv2,imagereward")
p.add_argument("--n", type=int, default=32)
p.add_argument("--lams", default="0.0,1.0,1.25,1.5,2.0,3.0,5.0")
p.add_argument("--bs", type=int, default=8)
p.add_argument("--steps", type=int, default=40)
p.add_argument("--gs", type=float, default=4.5)
p.add_argument("--out", default="")
args = p.parse_args()

LAMS = [float(s) for s in args.lams.split(",")]
REWARDS = [r for r in args.rewards.split(",") if r]
root = os.getcwd()

if args.dataset == "geneval":
    metas = [json.loads(l) for l in open(os.path.join(root, "datasets/geneval/test_metadata.jsonl"))][: args.n]
    prompts = [m["prompt"] for m in metas]
else:
    prompts = [l.strip() for l in open(os.path.join(root, f"datasets/{args.dataset}/test.txt"))][: args.n]
    metas = [{}] * len(prompts)
print(f"extrap-field probe adapter={args.adapter} dataset={args.dataset} rewards={REWARDS} "
      f"N={len(prompts)} lams={LAMS}", flush=True)

torch.backends.cuda.matmul.allow_tf32 = True
base = os.path.join(root, "pretrained/stable-diffusion-3.5-medium")
lora = os.path.join(root, f"pretrained/DiffusionOPD-weights/{args.adapter}/lora")
pipe = StableDiffusion3Pipeline.from_pretrained(base, torch_dtype=torch.float16).to("cuda")
pipe.set_progress_bar_config(disable=True)
pipe.transformer = PeftModel.from_pretrained(pipe.transformer, lora)
pipe.transformer.eval()

sched = pipe.scheduler
sched.set_timesteps(args.steps, device="cuda")
sigmas = sched.sigmas.float().cuda()          # [steps+1], trailing 0
tsteps = sched.timesteps.cuda()               # [steps]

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
def sample_extrap(pb, lam, seed):
    pe, npe, ppe, nppe = pipe.encode_prompt(
        prompt=pb, prompt_2=None, prompt_3=None, negative_prompt="",
        do_classifier_free_guidance=True, device="cuda", num_images_per_prompt=1)
    gen = torch.Generator("cuda").manual_seed(seed)
    z = randn_tensor((len(pb), 16, 64, 64), generator=gen, device=torch.device("cuda"),
                     dtype=torch.float16).float()
    for j in range(args.steps):
        if lam == 0.0:
            with pipe.transformer.disable_adapter():
                v = v_cfg(z, j, pe, npe, ppe, nppe)
        elif lam == 1.0:
            v = v_cfg(z, j, pe, npe, ppe, nppe)
        else:
            with pipe.transformer.disable_adapter():
                vr = v_cfg(z, j, pe, npe, ppe, nppe)
            vt = v_cfg(z, j, pe, npe, ppe, nppe)
            v = vr + lam * (vt - vr)
        z = z - (sigmas[j] - sigmas[j + 1]) * v
    lat = (z.half() / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(lat).sample
    return (img / 2 + 0.5).clamp(0, 1).float()

scorer = multi_score(torch.device("cuda"), {r: 1.0 for r in REWARDS})

results = {}
for lam in LAMS:
    per_prompt = {}
    for i in range(0, len(prompts), args.bs):
        pb, mb = prompts[i:i + args.bs], metas[i:i + args.bs]
        imgs = sample_extrap(pb, lam, seed=1000 + i)   # same noise across lams, as in v2
        sc, _ = scorer(imgs, pb, mb, only_strict=False)
        for k, v in sc.items():
            per_prompt.setdefault(k, []).extend([float(x) for x in v])
    means = {k: float(np.mean([x for x in v if x != -10.0])) for k, v in per_prompt.items()}
    results[str(lam)] = {"mean": means, "per_prompt": per_prompt}
    print(f"lam={lam:>4}: " + "  ".join(f"{k}={means.get(k, float('nan')):.4f}" for k in REWARDS),
          flush=True)

out = args.out or f"probe_out/extrap_{args.dataset}_v1.json"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump({"adapter": args.adapter, "dataset": args.dataset, "prompts": prompts,
           "lams": LAMS, "results": results}, open(out, "w"))
print(f"wrote {out}", flush=True)
print("RESULTS_JSON " + json.dumps({a: r["mean"] for a, r in results.items()}))
