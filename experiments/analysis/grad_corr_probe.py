# E-V2: measure within-trajectory gradient correlation rho for single-point vs dense OPD.
# For M rollouts per teacher slot, compute the 9 per-step LoRA gradients of the
# CARE-OPD loss at a FIXED student checkpoint, then:
#   rho_within  = mean pairwise cosine of (slot-mean-centered) grads within a rollout
#   rho_between = same across different rollouts (independence baseline, ~0)
#   ESS         = T_tr / (1 + (T_tr-1)*rho_within)  effective samples per dense bundle
# Zero training. Usage: python -m experiments.analysis.grad_corr_probe <student_lora_dir> <tag> [M_per_slot]
import os, sys, json
import numpy as np
import torch
from diffusers import StableDiffusion3Pipeline
from peft import PeftModel

STUDENT = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else "probe"
M = int(sys.argv[3]) if len(sys.argv) > 3 else 24
T, GS, RES = 10, 4.5, 512
T_TR = 9                      # trained steps j=0..8 (timestep_fraction 0.99)
MASK_DIM = 1 << 20            # random 1M-coordinate projection of the LoRA gradient

root = os.getcwd()
base = os.path.join(root, "pretrained/stable-diffusion-3.5-medium")
TEACHERS = {  # slot -> (adapter dir, lambda, prompt loader)
    "pickscore": (f"{root}/pretrained/DiffusionOPD-weights/AesTeacher/lora", 1.25),
    "ocr":       (f"{root}/pretrained/DiffusionOPD-weights/OCRTeacher/lora", 2.0),
    "geneval":   (f"{root}/pretrained/DiffusionOPD-weights/GenEvalTeacher/lora", 2.0),
}

def load_prompts(slot, n):
    if slot == "geneval":
        lines = open(f"{root}/datasets/geneval/test_metadata.jsonl").read().splitlines()
        return [json.loads(l)["prompt"] for l in lines[:n]]
    return [l.strip() for l in open(f"{root}/datasets/{slot}/test.txt")][:n]

torch.backends.cuda.matmul.allow_tf32 = True
pipe = StableDiffusion3Pipeline.from_pretrained(base, torch_dtype=torch.float16).to("cuda")
pipe.set_progress_bar_config(disable=True)
pipe.transformer = PeftModel.from_pretrained(
    pipe.transformer, STUDENT, adapter_name="default", is_trainable=True)
for slot, (path, _) in TEACHERS.items():
    pipe.transformer.load_adapter(path, adapter_name=f"t_{slot}")
pipe.transformer.set_adapter("default")
pipe.transformer.eval()

# student-LoRA parameter list (fixed order) + fixed random projection mask
pnames = sorted(n for n, p in pipe.transformer.named_parameters() if ".default." in n)
params = [dict(pipe.transformer.named_parameters())[n] for n in pnames]
D = sum(p.numel() for p in params)
g = torch.Generator().manual_seed(20260713)
mask = torch.randperm(D, generator=g)[:MASK_DIM].cuda()
print(f"student LoRA params: {len(params)} tensors, D={D:,}; mask={MASK_DIM}", flush=True)

sched = pipe.scheduler
sched.set_timesteps(T, device="cuda")
sigmas = sched.sigmas.float().cuda()          # [T+1]
tsteps = sched.timesteps.cuda()               # [T]

def encode(prompt):
    with torch.no_grad():
        pe, npe, ppe, nppe = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, prompt_3=None, negative_prompt="",
            do_classifier_free_guidance=True, device="cuda", num_images_per_prompt=1)
    return pe, npe, ppe, nppe

def v_cfg(z, j, pe, npe, ppe, nppe):
    zin = torch.cat([z, z]).half()
    tin = tsteps[j].expand(2)
    out = pipe.transformer(hidden_states=zin, timestep=tin,
                           encoder_hidden_states=torch.cat([npe, pe]),
                           pooled_projections=torch.cat([nppe, ppe]),
                           return_dict=False)[0].float()
    u, c = out.chunk(2)
    return u + GS * (c - u)

def grad_vec():
    chunks = []
    for p in params:
        chunks.append((p.grad if p.grad is not None else torch.zeros_like(p)).float().flatten())
    v = torch.cat(chunks)
    # full-vector norm (pre-mask): needed for the j-importance-sampling arithmetic --
    # cosines only carry direction, the norm skew across j sets the IS potential.
    return v[mask].cpu(), v.norm().item()

results = {}
for slot, (tpath, lam) in TEACHERS.items():
    prompts = load_prompts(slot, M)
    G = []      # per-rollout list of T_TR masked grad vectors
    NORMS = []  # per-rollout list of T_TR full-gradient norms
    for pi, prompt in enumerate(prompts):
        pe, npe, ppe, nppe = encode(prompt)
        # student rollout, no grad
        zs = []
        with torch.no_grad():
            z = torch.randn(1, 16, RES // 8, RES // 8, device="cuda", dtype=torch.float32,
                            generator=torch.Generator("cuda").manual_seed(4000 + pi))
            pipe.transformer.set_adapter("default")
            for j in range(T):
                zs.append(z.clone())
                z = z - (sigmas[j] - sigmas[j + 1]) * v_cfg(z, j, pe, npe, ppe, nppe)
        rollout_grads = []
        rollout_norms = []
        for j in range(T_TR):
            dsig = (sigmas[j] - sigmas[j + 1])
            with torch.no_grad():
                pipe.transformer.set_adapter(f"t_{slot}")
                mu_t = zs[j] - dsig * v_cfg(zs[j], j, pe, npe, ppe, nppe)
                with pipe.transformer.disable_adapter():
                    mu_r = zs[j] - dsig * v_cfg(zs[j], j, pe, npe, ppe, nppe)
                target = mu_r + lam * (mu_t - mu_r)
            pipe.transformer.set_adapter("default")
            for p in params: p.grad = None
            mu_s = zs[j] - dsig * v_cfg(zs[j], j, pe, npe, ppe, nppe)
            loss = 0.5 * ((mu_s - target) ** 2).mean()
            loss.backward()
            gv, gn = grad_vec()
            rollout_grads.append(gv)
            rollout_norms.append(gn)
        G.append(torch.stack(rollout_grads))  # [T_TR, MASK_DIM]
        NORMS.append(rollout_norms)
        if (pi + 1) % 8 == 0: print(f"  {slot}: {pi+1}/{M} rollouts", flush=True)

    A = torch.stack(G)                        # [M, T_TR, MASK_DIM]
    mean_g = A.mean(dim=(0, 1), keepdim=True) # slot grand mean (approx. true gradient)
    C = A - mean_g                            # centered deviations
    Cn = C / C.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    # within-rollout mean pairwise cosine (off-diagonal), plus the full TxT matrix
    cosmat = torch.einsum("mid,mjd->mij", Cn, Cn).mean(dim=0)   # [T_TR, T_TR]
    off = ~torch.eye(T_TR, dtype=torch.bool)
    rho_w = cosmat[off].mean().item()
    # between-rollout baseline: same j, different rollouts
    btw = []
    for j in range(T_TR):
        S = Cn[:, j] @ Cn[:, j].T
        btw.append(S[~torch.eye(M, dtype=torch.bool)].mean().item())
    rho_b = float(np.mean(btw))
    # uncentered within (includes shared true-gradient component) for reference
    An = A / A.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    rho_w_raw = torch.einsum("mid,mjd->mij", An, An).mean(dim=0)[off].mean().item()
    ess = T_TR / (1 + (T_TR - 1) * max(rho_w, 0.0))
    # j-importance-sampling potential: uniform-j estimator second moment vs the
    # optimum q_j ∝ sqrt(E||g_j||^2) (Owen). Gain = mean_j(n2_j) / (mean_j sqrt(n2_j))^2.
    Nmat = np.asarray(NORMS)                      # [M, T_TR]
    n2_by_j = (Nmat ** 2).mean(axis=0)            # E||g_j||^2 per j
    is_gain = float(n2_by_j.mean() / (np.sqrt(n2_by_j).mean() ** 2))
    results[slot] = {
        "rho_within_centered": rho_w, "rho_between_centered": rho_b,
        "rho_within_raw": rho_w_raw, "ESS_of_9": ess, "lambda": lam, "M": M,
        "cos_matrix": [[round(float(x), 4) for x in row] for row in cosmat],
        "adjacent_cos": [round(float(cosmat[j, j + 1]), 4) for j in range(T_TR - 1)],
        "grad_norm_rms_by_j": [float(x) for x in np.sqrt(n2_by_j)],
        "grad_norms": [[round(float(x), 6) for x in row] for row in NORMS],
        "IS_gain_bound": is_gain,
    }
    print(f"== {slot} (lam={lam}) ==  rho_within={rho_w:.3f}  rho_between={rho_b:.3f}  "
          f"raw={rho_w_raw:.3f}  ESS(9)={ess:.2f}  IS_gain={is_gain:.2f}", flush=True)
    print(f"   norm_rms by j: {[f'{x:.2e}' for x in np.sqrt(n2_by_j)]}", flush=True)

out = f"probe_out/gradcorr_{TAG}.json"
os.makedirs("probe_out", exist_ok=True)
json.dump(results, open(out, "w"), indent=1)
print("RESULTS ->", out, flush=True)
