"""PackUV format under a lossy x265 QP sweep (coffee, GOP30, SH1).

Geometry (pos_hi/pos_lo) and opacity/occupancy stay LOSSLESS — the most
favorable configuration for PackUV; QP applies to scale/quat/sh channels
only. Baseline for the dense-grid+SCL comparison ("no codec adaptation").
Run from packuv/impl in the gsplat env."""
import json
import sys

from packuv.dynamic import rd_eval_gop

DATA = "/work/pi_rsitaram_umass_edu/tungi/datasets/n3d"
OUT = "out/coffee_martini_gop60"
frames = list(range(30))
ckpts = [f"{OUT}/f{t:03d}.pt" for t in frames]

table = {}
for qp in [None, 13, 19, 25, 31, 37]:
    tag = "lossless" if qp is None else f"qp{qp}"
    r = rd_eval_gop(f"{DATA}/coffee_martini_3dgs", frames, ckpts,
                    f"{OUT}/lossy_{tag}", sh_trunc=1, codec="libx265",
                    compute_lpips=True, lossy_qp=qp)
    table[tag] = {k: r[k] for k in
                  ["psnr", "ssim", "lpips", "MB_per_frame", "num_gaussians"]}
    print(f"== {tag}: {r['psnr']:.2f} dB / {r['ssim']:.4f} / "
          f"{r['lpips']:.4f} @ {r['MB_per_frame']*1024:.0f} KB/f", flush=True)

with open("out/coffee_lossy_sweep.json", "w") as f:
    json.dump(table, f, indent=2)
print("wrote out/coffee_lossy_sweep.json")
