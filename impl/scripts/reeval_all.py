"""Re-evaluate every trained N3DV scene with the fixed (adaptive-radius) pruning,
producing SH3 + SH1 RD points from the saved checkpoints. Cheap; no retraining."""
import json, os, glob
from packuv.dynamic import rd_eval_gop

DATA = "/work/pi_rsitaram_umass_edu/tungi/datasets/n3d"
SCENES = [
    ("flame_steak", f"{DATA}/flame_steak_3dgs", "out/flame_steak_gop60"),
    ("coffee_martini", f"{DATA}/coffee_martini_3dgs", "out/coffee_martini_gop60"),
    ("sear_steak", f"{DATA}/sear_steak_3dgs", "out/sear_steak_gop60"),
    ("cut_roasted_beef", f"{DATA}/cut_roasted_beef_3dgs", "out/cut_roasted_beef_gop60"),
    ("flame_salmon_1", f"{DATA}/flame_salmon_1_3dgs", "out/flame_salmon_1_gop60"),
    ("cook_spinach", f"{DATA}/cook_spinach_3dgs", "out/cook_spinach_gop60"),
]
table = {}
for name, base, out in SCENES:
    ck = sorted(glob.glob(f"{out}/f0*.pt"))
    if len(ck) < 60:
        print(f"[skip] {name}: only {len(ck)} ckpts", flush=True); continue
    frames = list(range(60)); ckpts = [f"{out}/f{t:03d}.pt" for t in frames]
    row = {}
    for sht in [3, 1]:
        try:
            r = rd_eval_gop(base, frames, ckpts, f"{out}/rdfix_sh{sht}", sh_trunc=sht,
                            codec="libx264", compute_lpips=(sht == 1))
            row[f"sh{sht}"] = {k: r[k] for k in ["psnr", "ssim", "lpips", "MB_per_frame", "num_gaussians"]}
            print(f"{name} SH{sht}: PSNR {r['psnr']:.2f} SSIM {r['ssim']:.3f} "
                  f"LPIPS {r.get('lpips')} | {r['MB_per_frame']:.3f} MB/frame", flush=True)
        except Exception as e:
            print(f"{name} SH{sht} ERROR: {e}", flush=True)
    table[name] = row
    json.dump(row, open(f"{out}/rd_fixed.json", "w"), indent=2)
json.dump(table, open("out/n3dv_table.json", "w"), indent=2)
print("\n=== N3DV GoP=60 TABLE (SH1) ===", flush=True)
for name, row in table.items():
    s1 = row.get("sh1", {})
    print(f"  {name:18} PSNR {s1.get('psnr',0):.2f}  SSIM {s1.get('ssim',0):.3f}  "
          f"{s1.get('MB_per_frame',0):.3f} MB/frame", flush=True)
