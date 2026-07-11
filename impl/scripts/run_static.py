"""Train PackUV on a static scene and measure RD (PNG lossless codec)."""
import argparse
import json
import os

import torch

from packuv.train import train_scene
from packuv.scene import load_scene
from packuv.eval import rd_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colmap", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sh_degree", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--refine_stop", type=int, default=15000)
    ap.add_argument("--test_every", type=int, default=8)
    ap.add_argument("--M", type=int, default=1024)
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--lambda_scale", type=float, default=0.0)
    ap.add_argument("--lambda_opacity", type=float, default=0.0)
    ap.add_argument("--lpo", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "model.pt")
    print(f"=== Training {args.colmap} ===", flush=True)
    train_scene(args.colmap, args.images, ckpt, sh_degree=args.sh_degree,
                iters=args.iters, refine_stop=args.refine_stop,
                test_every=args.test_every, lambda_scale=args.lambda_scale,
                lambda_opacity=args.lambda_opacity, lpo=args.lpo)

    print("=== RD evaluation ===", flush=True)
    _, test_cams, _, _ = load_scene(args.colmap, args.images, test_every=args.test_every)
    r = rd_eval(ckpt, test_cams, work_dir=os.path.join(args.out, "rd"),
                M=args.M, N=args.N, compute_lpips=True)
    r["bytes_per_gaussian"] = r["total_bytes"] / max(1, r["num_gaussians"])
    with open(os.path.join(args.out, "rd.json"), "w") as f:
        json.dump(r, f, indent=2)
    print(json.dumps(r, indent=2), flush=True)
    print(f"\nRD POINT: PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.3f}  "
          f"LPIPS {r['lpips']:.3f}  size {r['MB']:.3f} MB  "
          f"({r['num_gaussians']} gaussians)", flush=True)


if __name__ == "__main__":
    main()
