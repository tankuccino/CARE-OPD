# LoRA-scale reward probe v2 (paper-agnostic): what does a teacher LoRA optimize,
# and WHERE does it break past its operating point?
# v2 adds: dataset choice (pickscore/ocr/geneval incl. metadata), per-prompt score dumps,
# simple image statistics (saturation/contrast/colorfulness), and image dumps for
# visual inspection of over-optimization artifacts.
#   python -m experiments.analysis.reward_probe_v2 --adapter AesTeacher --dataset pickscore \
#       --rewards aesthetic,pickscore,clipscore,hpsv2,imagereward --n 32 \
#       --dump-images probe_out/aes_imgs --out probe_out/aes_v2.json
import os, json, argparse
import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusion3Pipeline
from peft import PeftModel
from care_opd.rewards.scorers import multi_score

p = argparse.ArgumentParser()
p.add_argument("--adapter", default="AesTeacher")
p.add_argument("--dataset", default="pickscore", choices=["pickscore", "ocr", "geneval"])
p.add_argument("--rewards", default="aesthetic,pickscore,clipscore,hpsv2,imagereward")
p.add_argument("--n", type=int, default=32)
p.add_argument("--scales", default="0.0,0.5,0.75,1.0,1.25,1.5,2.0,3.0")
p.add_argument("--bs", type=int, default=8)
p.add_argument("--dump-images", default="")   # dir; saves first --dump-n prompts per alpha
p.add_argument("--dump-n", type=int, default=8)
p.add_argument("--out", default="")           # per-prompt results JSON path
args = p.parse_args()

SCALES = [float(s) for s in args.scales.split(",")]
REWARDS = [r for r in args.rewards.split(",") if r]
root = os.getcwd()

# --- prompts + metadata, mirroring care_opd/evaluation.py dataset handling ---
if args.dataset == "geneval":
    metas = [json.loads(l) for l in open(os.path.join(root, "datasets/geneval/test_metadata.jsonl"))][: args.n]
    prompts = [m["prompt"] for m in metas]
else:
    prompts = [l.strip() for l in open(os.path.join(root, f"datasets/{args.dataset}/test.txt"))][: args.n]
    metas = [{}] * len(prompts)
print(f"probe v2 adapter={args.adapter} dataset={args.dataset} rewards={REWARDS} "
      f"N={len(prompts)} scales={SCALES}", flush=True)

torch.backends.cuda.matmul.allow_tf32 = True
base = os.path.join(root, "pretrained/stable-diffusion-3.5-medium")
lora = os.path.join(root, f"pretrained/DiffusionOPD-weights/{args.adapter}/lora")
pipe = StableDiffusion3Pipeline.from_pretrained(base, torch_dtype=torch.float16).to("cuda")
pipe.set_progress_bar_config(disable=True)
pipe.transformer = PeftModel.from_pretrained(pipe.transformer, lora)
pipe.transformer.eval()

orig = {}
for name, m in pipe.transformer.named_modules():
    sc = getattr(m, "scaling", None)
    if isinstance(sc, dict) and sc:
        orig[name] = dict(sc)
assert orig, "no LoRA scaling layers found!"

def set_scale(alpha):
    for name, m in pipe.transformer.named_modules():
        if name in orig:
            for ad, v in orig[name].items():
                m.scaling[ad] = v * alpha

scorer = multi_score(torch.device("cuda"), {r: 1.0 for r in REWARDS})

def img_stats(t):  # t: [3,H,W] float in [0,1] -> saturation/contrast/colorfulness
    a = t.permute(1, 2, 0).cpu().float().numpy()  # fp16 std/mean can overflow to inf
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / (mx + 1e-8), 0.0).mean()
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    contrast = lum.std()
    rg = a[..., 0] - a[..., 1]
    yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    colorful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(sat), float(contrast), float(colorful)

if args.dump_images:
    os.makedirs(args.dump_images, exist_ok=True)

results = {}
for a in SCALES:
    set_scale(a)
    per_prompt = {}   # reward -> list aligned with prompts
    stats = {"saturation": [], "contrast": [], "colorfulness": []}
    for i in range(0, len(prompts), args.bs):
        pb, mb = prompts[i:i + args.bs], metas[i:i + args.bs]
        gen = torch.Generator("cuda").manual_seed(1000 + i)  # same noise across scales
        with torch.no_grad():
            imgs = pipe(pb, num_inference_steps=40, guidance_scale=4.5, height=512, width=512,
                        output_type="pt", generator=gen).images
        sc, _ = scorer(imgs, pb, mb, only_strict=False)
        for k, v in sc.items():
            per_prompt.setdefault(k, []).extend([float(x) for x in v])
        for bi in range(imgs.shape[0]):
            s, c, cf = img_stats(imgs[bi])
            stats["saturation"].append(s); stats["contrast"].append(c); stats["colorfulness"].append(cf)
            gidx = i + bi
            if args.dump_images and gidx < args.dump_n:
                Image.fromarray((imgs[bi].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(
                    os.path.join(args.dump_images, f"p{gidx:02d}_a{a:g}.png"))
    means = {k: float(np.mean([x for x in v if x != -10.0])) for k, v in per_prompt.items()}
    means.update({k: float(np.mean(v)) for k, v in stats.items()})
    results[str(a)] = {"mean": means, "per_prompt": per_prompt, "stats": stats}
    keys = REWARDS + ["saturation", "contrast", "colorfulness"]
    print(f"alpha={a:>4}: " + "  ".join(f"{k}={means.get(k, float('nan')):.4f}" for k in keys), flush=True)

if args.out:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"adapter": args.adapter, "dataset": args.dataset, "prompts": prompts,
               "scales": SCALES, "results": results}, open(args.out, "w"))
    print(f"wrote {args.out}", flush=True)
print("RESULTS_JSON " + json.dumps({a: r["mean"] for a, r in results.items()}))
