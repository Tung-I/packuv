"""PackUV GOP30 RD point (lossless, their real operating point) + a couple
lossy-x265 points, held-out cam00, SH3 & SH1. For SAViC-vs-PackUV parity
(GOP30, geometry lossless). Run from packuv/impl, packuv env.
  python scripts/gop30_rd.py <scene>
"""
import json, sys
from packuv.dynamic import rd_eval_gop
DATA="/work/pi_rsitaram_umass_edu/tungi/datasets/n3d"
scene=sys.argv[1]
OUT=f"out/{scene}_gop60"
frames=list(range(30)); ckpts=[f"{OUT}/f{t:03d}.pt" for t in frames]
table={}
for sht in [3,1]:
    r=rd_eval_gop(f"{DATA}/{scene}_3dgs", frames, ckpts, f"{OUT}/gop30_sh{sht}",
                  sh_trunc=sht, codec="libx265", compute_lpips=True)
    table[f"sh{sht}_lossless"]={k:r[k] for k in ["psnr","ssim","lpips","MB_per_frame","num_gaussians"]}
    print(f"{scene} SH{sht} lossless: {r['psnr']:.2f}/{r['ssim']:.4f}/{r['lpips']:.4f} @ {r['MB_per_frame']*1024:.0f} KB/f", flush=True)
with open(f"out/{scene}_gop30_rd.json","w") as f: json.dump(table,f,indent=2)
print("wrote", f"out/{scene}_gop30_rd.json")
