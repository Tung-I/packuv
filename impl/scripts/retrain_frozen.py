"""Reuse the existing keyframe; retrain transition frames with flow-guided static
freezing, then RD-eval with the inter-frame codec."""
import json, os
import numpy as np, torch, torch.nn as nn
from packuv.scene import load_scene
from packuv.train import train_scene, scene_extent
from packuv.model import make_optimizers, clone_splats
from packuv.dynamic import compute_dynamic_mask, rd_eval_gop, _frame_dir

import sys
THRESH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
DILATE = int(sys.argv[2]) if len(sys.argv) > 2 else 4
NF = int(sys.argv[3]) if len(sys.argv) > 3 else 10
OUT = sys.argv[4] if len(sys.argv) > 4 else "out/flame_steak_frozen2"
base = "/work/pi_rsitaram_umass_edu/tungi/datasets/n3d/flame_steak_3dgs"
out = OUT; os.makedirs(out, exist_ok=True)
frames = list(range(NF)); test_name = "cam00.png"; sh_degree = 3

# load existing keyframe
src = torch.load("out/flame_steak/f000.pt", map_location="cuda")
splats = nn.ParameterDict({k: nn.Parameter(v.cuda()) for k, v in src["splats"].items()})
torch.save(src, os.path.join(out, "f000.pt"))
f0 = _frame_dir(base, 0)
train0 = load_scene(f0 + "/sparse/0", f0 + "/images", test_names={test_name})[0]
ext = src["scene_extent"]

dyn = compute_dynamic_mask(splats["means"].detach().cpu().numpy(), base, frames, train0,
                           thresh=THRESH, dilate=DILATE)
print(f"dynamic Gaussians: {int(dyn.sum())}/{dyn.size} ({100*dyn.mean():.1f}%)", flush=True)
freeze = ~dyn

ckpts = [os.path.join(out, "f000.pt")]
for t in frames[1:]:
    fd = _frame_dir(base, t); ck = os.path.join(out, f"f{t:03d}.pt")
    print(f"=== transition {t} (static frozen) ===", flush=True)
    warm = clone_splats(splats, "cuda"); opts = make_optimizers(warm, scene_scale=ext, lr_scale=0.3)
    splats, _, _ = train_scene(fd + "/sparse/0", fd + "/images", ck, sh_degree=sh_degree,
        iters=3000, test_names={test_name}, init_splats=(warm, opts), densify=False,
        rasterize_mode="classic", lambda_scale=0.0, lambda_opacity=0.0, lpo=False,
        freeze_mask=freeze, log_every=1500)
    ckpts.append(ck)

print("=== RD eval (inter-frame, static frozen) ===", flush=True)
r = rd_eval_gop(base, frames, ckpts, os.path.join(out, "rd"), codec="libx264", compute_lpips=True)
json.dump(r, open(os.path.join(out, "rd.json"), "w"), indent=2)
print(f"\nFROZEN GoP=10: PSNR {r['psnr']:.2f} SSIM {r['ssim']:.3f} LPIPS {r['lpips']:.3f} "
      f"| {r['MB_per_frame']:.3f} MB/frame | {r['MB_total']:.2f} MB total")
