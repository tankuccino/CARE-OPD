# Independent probe of what a teacher LoRA actually optimizes (paper-agnostic).
# Scale the LoRA by alpha (0=base, 1=teacher, >1=extrapolated) with the SAME init noise,
# score all quality rewards. The TRAINING reward is the one that keeps rising with alpha;
# incidental-but-correlated metrics peak near alpha=1 then fall.
#   python -m experiments.analysis.reward_probe_lora_scale <AdapterDir> <N_prompts>
import os, sys, json
import numpy as np
import torch
from diffusers import StableDiffusion3Pipeline
from peft import PeftModel
from care_opd.rewards.scorers import multi_score

ADAPTER = sys.argv[1] if len(sys.argv) > 1 else "AesTeacher"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 32
SCALES = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
BS = 8
REWARDS = ["aesthetic", "pickscore", "clipscore", "hpsv2", "imagereward"]

root = os.getcwd()
base = os.path.join(root, "pretrained/stable-diffusion-3.5-medium")
lora = os.path.join(root, f"pretrained/DiffusionOPD-weights/{ADAPTER}/lora")
prompts = [l.strip() for l in open(os.path.join(root, "datasets/pickscore/test.txt"))][:N]
print(f"probe adapter={ADAPTER}  N={len(prompts)}  scales={SCALES}", flush=True)

torch.backends.cuda.matmul.allow_tf32 = True
pipe = StableDiffusion3Pipeline.from_pretrained(base, torch_dtype=torch.float16).to("cuda")
pipe.set_progress_bar_config(disable=True)
pipe.transformer = PeftModel.from_pretrained(pipe.transformer, lora)
pipe.transformer.eval()

# capture original LoRA scaling per layer, so we can set scaling = orig * alpha
orig = {}
for name, m in pipe.transformer.named_modules():
    sc = getattr(m, "scaling", None)
    if isinstance(sc, dict) and sc:
        orig[name] = dict(sc)
assert orig, "no LoRA scaling layers found!"
print(f"LoRA layers found: {len(orig)} | example scaling={next(iter(orig.values()))}", flush=True)

def set_scale(alpha):
    for name, m in pipe.transformer.named_modules():
        if name in orig:
            for ad, v in orig[name].items():
                m.scaling[ad] = v * alpha

scorer = multi_score(torch.device("cuda"), {r: 1.0 for r in REWARDS})

results = {}
for a in SCALES:
    set_scale(a)
    agg = {}
    for i in range(0, len(prompts), BS):
        pb = prompts[i:i + BS]
        gen = torch.Generator("cuda").manual_seed(1000 + i)  # same noise across scales, varies per prompt
        with torch.no_grad():
            imgs = pipe(pb, num_inference_steps=40, guidance_scale=4.5, height=512, width=512,
                        output_type="pt", generator=gen).images
        sc, _ = scorer(imgs, pb, [{}] * len(pb), only_strict=False)
        for k, v in sc.items():
            agg.setdefault(k, []).extend([float(x) for x in v])
    means = {k: float(np.mean([x for x in v if x != -10.0])) for k, v in agg.items()}
    results[str(a)] = means
    print(f"alpha={a:>4}: " + "  ".join(f"{r}={means.get(r, float('nan')):.4f}" for r in REWARDS), flush=True)

print("RESULTS_JSON " + json.dumps(results))
