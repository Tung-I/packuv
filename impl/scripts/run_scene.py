"""Train + RD-eval one N3DV scene at GoP=N (keyframe from scratch + frozen transitions)."""
import argparse, glob, json, os
from packuv.dynamic import train_gop, rd_eval_gop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="preprocessed scene dir (frameNNNNNN/...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_frames", type=int, default=60)
    ap.add_argument("--key_iters", type=int, default=12000)
    ap.add_argument("--trans_iters", type=int, default=3000)
    ap.add_argument("--test_name", default="cam00.png")
    ap.add_argument("--cap_max", type=int, default=200000)
    ap.add_argument("--sh_trunc", type=int, default=1)   # report SH1 (rate-matched)
    args = ap.parse_args()

    frames = list(range(args.n_frames))
    # dense init ply if present next to frame0's shared colmap
    ply = None
    cand = glob.glob(os.path.join(args.base, "frame000000", "sparse", "0", "points3D_total*.ply"))
    if cand:
        ply = sorted(cand, key=lambda p: os.path.getsize(p))[-1]  # densest

    ckpts = train_gop(args.base, frames, args.out, sh_degree=3, key_iters=args.key_iters,
                      trans_iters=args.trans_iters, test_name=args.test_name,
                      init_ply=ply, cap_max=args.cap_max, freeze_static=True)

    print("=== RD eval (GoP, inter-frame codec) ===", flush=True)
    res = {}
    for sht in [3, args.sh_trunc]:
        r = rd_eval_gop(args.base, frames, ckpts, os.path.join(args.out, f"rd_sh{sht}"),
                        sh_trunc=sht, codec="libx264", test_name=args.test_name,
                        compute_lpips=(sht == args.sh_trunc))
        res[f"sh{sht}"] = {k: r[k] for k in ["psnr", "ssim", "lpips", "MB_per_frame",
                                             "MB_total", "num_gaussians", "num_frames"]}
        print(f"SH{sht}: PSNR {r['psnr']:.2f} SSIM {r['ssim']:.3f} | {r['MB_per_frame']:.3f} MB/frame", flush=True)
    json.dump(res, open(os.path.join(args.out, "rd.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
