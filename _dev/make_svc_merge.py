"""Advanced weight merging: TIES + SVC (Singular Value Calibration).

Differences from simple Model Soup (already falsified):
  - TIES: trim smallest-magnitude 20% of each task vector, elect sign,
          merge only sign-consistent entries (removes symbol conflict).
  - SVC:  after merging, SVD each weight delta; rescale inflated singular
          values along shared spectral directions (removes over-counting
          of shared knowledge). arXiv 2602.05536 reports +13% for TA.

Produces standard single-model .pth files for eval_soup.py A/B testing.
"""
import os, sys, torch

STAGE = "/home/sine/mortal-stage"
OUT = STAGE
BASE = os.path.join(STAGE, "mortal_298k.pth")
MODELS = [
    os.path.join(STAGE, "mortal_298k.pth"),
    os.path.join(STAGE, "s42-inference.pth"),
    os.path.join(STAGE, "mortal_582500.pth"),
]
DENSITY = float(os.environ.get("DENSITY", "0.2"))       # keep top 20% magnitude
SVC_SCALE = float(os.environ.get("SVC_SCALE", "0.5"))   # inflate correction strength

base_sd = torch.load(BASE, map_location="cpu", weights_only=True)
sds = [torch.load(p, map_location="cpu", weights_only=True) for p in MODELS]

import copy
def deepclone(obj):
    if isinstance(obj, dict):
        return {k: deepclone(v) for k, v in obj.items()}
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    return obj

# keys to merge: all mortal + current_dqn float tensors
def float_keys(sd, prefix):
    return [k for k, v in sd[prefix].items() if isinstance(v, torch.Tensor) and v.is_floating_point()]

prefixes = ["mortal", "current_dqn"]
result = deepclone(base_sd)

def ties_merge(deltas, density=DENSITY):
    """deltas: list of tensors (task vectors). TIES elect-sign + trim."""
    stacked = torch.stack(deltas, 0)              # [N, ...]
    flat = stacked.reshape(len(deltas), -1)
    n = flat.shape[1]
    keep = max(1, int(n * density))
    merged = torch.zeros_like(flat[0])
    # sign election by sum of signs
    signs = torch.sign(flat).sum(0)
    elected = torch.sign(signs)
    for i in range(len(deltas)):
        v = flat[i]
        # trim: keep top-k by magnitude where sign agrees with elected
        agree = (torch.sign(v) == elected) | (elected == 0)
        masked = v * agree.float()
        k = min(keep, int((masked != 0).sum().item()))
        if k == 0:
            continue
        thr = masked.abs().kthvalue(n - k + 1).values if n - k + 1 <= n else torch.tensor(0.)
        sel = (masked.abs() >= thr) & agree
        merged += masked * sel.float()
    # average over contributing models
    counts = torch.zeros_like(merged)
    for i in range(len(deltas)):
        v = flat[i]
        agree = (torch.sign(v) == elected) | (elected == 0)
        masked = v * agree.float()
        k = min(keep, int((masked != 0).sum().item()))
        if k == 0:
            continue
        thr = masked.abs().kthvalue(n - k + 1).values if n - k + 1 <= n else torch.tensor(0.)
        sel = (masked.abs() >= thr) & agree
        counts += sel.float()
    merged = merged / counts.clamp(min=1)
    return merged.reshape(stacked.shape[1:])

def svc_calibrate(base_w, merged_delta, scale=SVC_SCALE):
    """Rescale singular values of merged delta along inflated directions."""
    if merged_delta.dim() < 2:
        return merged_delta
    orig_shape = merged_delta.shape
    M = merged_delta.reshape(orig_shape[0], -1)
    if M.shape[1] < 2 or M.shape[0] < 2:
        return merged_delta
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    # shared-direction inflation: top singular value dominating -> shrink toward mean
    mean_s = S.mean()
    # shrink only inflated top values
    S2 = S.clone()
    k = min(4, len(S))
    top = S[:k]
    inflated = (top > mean_s * 3)
    S2[:k] = torch.where(inflated, top * (1 - scale) + mean_s * scale, top)
    return (U @ torch.diag(S2) @ Vh).reshape(orig_shape)

for prefix in prefixes:
    keys = float_keys(base_sd, prefix)
    for key in keys:
        base_w = base_sd[prefix][key].float()
        deltas = [sd[prefix][key].float() - base_w for sd in sds]
        if all(torch.count_nonzero(d) == 0 for d in deltas):
            continue
        merged = ties_merge(deltas, DENSITY)
        merged = svc_calibrate(base_w, merged, SVC_SCALE)
        result[prefix][key] = (base_w + merged).to(base_sd[prefix][key].dtype)

out1 = os.path.join(OUT, "merge_ties_svc.pth")
torch.save(result, out1)
print("SAVED", out1)

# variant: TIES only (no SVC) for ablation
result2 = deepclone(base_sd)
for prefix in prefixes:
    for key in float_keys(base_sd, prefix):
        base_w = base_sd[prefix][key].float()
        deltas = [sd[prefix][key].float() - base_w for sd in sds]
        if all(torch.count_nonzero(d) == 0 for d in deltas):
            continue
        merged = ties_merge(deltas, DENSITY)
        result2[prefix][key] = (base_w + merged).to(base_sd[prefix][key].dtype)
out2 = os.path.join(OUT, "merge_ties_only.pth")
torch.save(result2, out2)
print("SAVED", out2)
