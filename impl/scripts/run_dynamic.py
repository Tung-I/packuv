"""Fit a PackUV GoP on N3DV flame_steak and measure RD (FFV1 lossless)."""
import argparse
import json
import os

from packuv.dynamic import train_gop, rd_eval_gop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="dir with frame000000/ ...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_frames", type=int, default=10)
    ap.add_argument("--sh_degree", type=int, default=3)
    ap.add_argument("--key_iters", type=int, default=15000)
    ap.add_argument("--trans_iters", type=int, default=3000)
    ap.add_argument("--test_name", default="cam00.png")
    ap.add_argument("--init_ply", default=None)
    ap.add_argument("--cap_max", type=int, default=200000)
    ap.add_argument("--M", type=int, default=1024)
    ap.add_argument("--N", type=int, default=1024)
    args = ap.parse_args()

    frames = list(range(args.n_frames))
    os.makedirs(args.out, exist_ok=True)
    ckpts = train_gop(args.base, frames, args.out, sh_degree=args.sh_degree,
                      key_iters=args.key_iters, trans_iters=args.trans_iters,
                      test_name=args.test_name, init_ply=args.init_ply,
                      cap_max=args.cap_max)

    print("=== RD evaluation (GoP) ===", flush=True)
    r = rd_eval_gop(args.base, frames, ckpts, os.path.join(args.out, "rd"),
                    M=args.M, N=args.N, test_name=args.test_name, compute_lpips=True)
    with open(os.path.join(args.out, "rd.json"), "w") as f:
        json.dump(r, f, indent=2)
    pf = r.pop("per_frame")
    print(json.dumps(r, indent=2), flush=True)
    print(f"\nRD POINT (GoP={args.n_frames}): PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.3f}  "
          f"LPIPS {r['lpips']:.3f}  {r['MB_per_frame']*1000:.1f} KB/frame  "
          f"{r['MB_total']:.2f} MB total  ({r['num_gaussians']} gaussians)", flush=True)


if __name__ == "__main__":
    main()
