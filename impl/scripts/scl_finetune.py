"""SCL fine-tune for PackUV (real x265-in-the-loop, identity-STE).

Mirrors our own method's e13 SCL (V-PCC-Python/experiments/e13_scl_atlas.py):
the NON-differentiable PackUV codec (pack_frame -> encode_video(x265) ->
decode_video -> image_to_attrs, packuv/codec.py + pack.py) is placed in the
optimization loop via a residual straight-through estimator:

    dec = codec_roundtrip(raw.detach())      # exact PackUV encoder, numpy+x265
    out = raw + (dec - raw).detach()         # forward = decoded, grad -> raw

so the renderer always sees the *coded* attributes (what rd_eval_gop will
render) while gradients flow to the fp32 master params. A codec cache is
refreshed every --refresh-k steps (real x265 is slow; cache between).

Fairness / symmetry with rd_eval_gop (packuv/dynamic.py:99-198):
  * far-field prune uses the shared frame-0 mask (identical radius rule)
  * global per-channel norm + frame-0 spherical layout computed ONCE and FROZEN
  * geometry (pos_hi/pos_lo) and occupancy (op) stay LOSSLESS (in lossless_blocks)
  * QP applies to scale/quat/sh only
  * MEANS are frozen (geometry lossless) -- directly symmetric with e13, where
    mesh verts/faces are frozen and only attributes are tuned. This also keeps
    the eval-time prune mask / layout / pos-norm bit-identical to the frozen ones.
  * training uses the 19 train cams (all views EXCEPT held-out cam00); metrics
    are still reported by the unmodified rd_eval_gop on cam00.

Fine-tuned ckpts are written in the SAME format as the input ckpts (dict with
"splats" {means,scales,quats,opacities,sh0,shN}, "sh_degree", "scene_extent")
so rd_eval_gop consumes them unchanged and produces the authoritative RD point.

Run (packuv env, from packuv/impl):
  export PYTHONPATH=$PWD FFMPEG_BIN=$WORK/conda/envs/packuv/bin/ffmpeg CUDA_VISIBLE_DEVICES=0
  python scripts/scl_finetune.py --scene cut_roasted_beef \
      --gop-dir out/cut_roasted_beef_gop60 --frames 30 --qp 16 --sh-trunc 1 \
      --steps 2000 --refresh-k 25 --out-dir out/cut_roasted_beef_scl_qp16
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from fused_ssim import fused_ssim

from packuv.scene import load_scene
from packuv.pack import (compute_norm, compute_layout, pack_frame, image_to_attrs,
                         far_mask, apply_mask)
from packuv.codec import encode_video, decode_video
from packuv.train import rasterize_attrs, scene_extent
from packuv.model import LRS

DATA = "/work/pi_rsitaram_umass_edu/tungi/datasets/n3d"


# ---------------------------------------------------------------- codec cache
class PackUVCodec:
    """Exact rd_eval_gop codec roundtrip in the loop, cached + realigned to the
    original Gaussian order. Refreshed every refresh_k steps."""

    def __init__(self, layout, norm, meta_tpl, qp, lossless_blocks, work_dir,
                 codec, inv_order, get_attrs_np, n_frames, device):
        self.layout, self.norm = layout, norm
        self.meta_tpl = meta_tpl                 # meta from a pack_frame (has layout_channels)
        self.qp, self.lossless_blocks = qp, lossless_blocks
        self.work_dir, self.codec = work_dir, codec
        self.inv_order = inv_order               # (N,) : original_g -> packed row
        self.get_attrs_np = get_attrs_np         # () -> list[frame] of numpy attr dicts
        self.T, self.device = n_frames, device
        self.cache = None                        # dict name -> (T,N,...) torch
        self.img_bytes = 0
        self.last_step = -10 ** 9

        # per-channel QP list (identical construction to rd_eval_gop)
        self.qp_per_channel = []
        for name, w in meta_tpl["layout_channels"]:
            self.qp_per_channel += [None if name in lossless_blocks
                                    else int(qp)] * w

    def refresh(self, step):
        attrs_list = self.get_attrs_np()
        t0 = time.time()
        seq = np.stack([pack_frame(a, self.layout, self.norm)[0]
                        for a in attrs_list], 0)          # (T,H,W,C)
        self.img_bytes = encode_video(seq, os.path.join(self.work_dir, "video"),
                                      codec=self.codec,
                                      qp_per_channel=self.qp_per_channel)
        seq2 = decode_video(os.path.join(self.work_dir, "video"),
                            self.meta_tpl, self.T)
        # decode each frame -> attrs (in packed order) -> realign to original order
        means, scales, quats, op, sh = [], [], [], [], []
        for t in range(self.T):
            d = image_to_attrs(seq2[t], self.meta_tpl)    # packed order, N rows
            means.append(d["means"][self.inv_order])
            scales.append(d["scales"][self.inv_order])    # LINEAR (already exp'd)
            quats.append(d["quats"][self.inv_order])
            op.append(d["op"][self.inv_order])            # 0..1
            sh.append(d["sh"][self.inv_order])            # (N,kc,3)
        dev = self.device
        self.cache = {
            "means": torch.as_tensor(np.stack(means), dtype=torch.float32, device=dev),
            "scales": torch.as_tensor(np.stack(scales), dtype=torch.float32, device=dev),
            "quats": torch.as_tensor(np.stack(quats), dtype=torch.float32, device=dev),
            "op": torch.as_tensor(np.stack(op), dtype=torch.float32, device=dev),
            "sh": torch.as_tensor(np.stack(sh), dtype=torch.float32, device=dev),
        }
        self.last_step = step
        print(f"  codec refresh @step {step}: {self.img_bytes/1024:.0f} kB "
              f"({self.img_bytes/1e6/self.T:.4f} MB/frame) [{time.time()-t0:.0f}s]",
              flush=True)

    def maybe_refresh(self, step):
        if self.cache is None or step - self.last_step >= self.refresh_k:
            self.refresh(step)

    refresh_k = 25  # overwritten in main


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--gop-dir", required=True)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--qp", type=int, required=True)
    ap.add_argument("--sh-trunc", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--refresh-k", type=int, default=25)
    ap.add_argument("--lr-scale", type=float, default=0.2)
    ap.add_argument("--lambda-ssim", type=float, default=0.2)
    ap.add_argument("--anchor", type=float, default=0.0,
                    help="L2 anchor of lossy params to their init (keeps frozen "
                         "norm valid); 0 = off")
    ap.add_argument("--train-means", action="store_true",
                    help="also optimize means (breaks eval layout/prune parity; "
                         "default OFF -- means frozen, symmetric with e13)")
    ap.add_argument("--radius-mult", type=float, default=4.0)
    ap.add_argument("--M", type=int, default=1024)
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--codec", default="libx265")
    ap.add_argument("--test-name", default="cam00.png")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    base = f"{DATA}/{args.scene}_3dgs"
    frames = list(range(args.frames))
    ckpt_paths = [os.path.join(args.gop_dir, f"f{t:03d}.pt") for t in frames]
    os.makedirs(args.out_dir, exist_ok=True)
    lossless_blocks = ("pos_hi", "pos_lo", "op")
    t_start = time.time()

    # ---- load raw splats per frame (index-aligned) ----
    raw_ckpts = [torch.load(p, map_location="cpu") for p in ckpt_paths]
    sh_degree = raw_ckpts[0]["sh_degree"]
    ext = raw_ckpts[0].get("scene_extent", 1.0)
    kc = (args.sh_trunc + 1) ** 2                 # kept sh coeffs (total)

    # ---- far-field prune: shared frame-0 mask (identical to rd_eval_gop) ----
    means0 = raw_ckpts[0]["splats"]["means"].numpy()
    center = np.median(means0, axis=0)
    radial = np.linalg.norm(means0 - center, axis=1)
    radius = args.radius_mult * float(np.percentile(radial, 90))
    keep = far_mask(means0, center, radius)
    keep_idx = np.nonzero(keep)[0]
    Nk = int(keep.sum())
    print(f"prune: keep {Nk}/{keep.size} within r={radius:.1f}", flush=True)

    # ---- trainable per-frame params (pruned + sh-truncated, RAW space) ----
    keep_t = torch.from_numpy(keep_idx).to(device)
    params, frozen_shN_tail = [], []
    for c in raw_ckpts:
        s = c["splats"]
        shN_full = s["shN"][keep_t.cpu()]                 # (Nk,15,3)
        pd = {
            "means": s["means"][keep_t.cpu()].clone().to(device),
            "scales": s["scales"][keep_t.cpu()].clone().to(device),
            "quats": s["quats"][keep_t.cpu()].clone().to(device),
            "opacities": s["opacities"][keep_t.cpu()].clone().to(device),
            "sh0": s["sh0"][keep_t.cpu()].clone().to(device),           # (Nk,1,3)
            "shN": shN_full[:, :kc - 1].clone().to(device),            # (Nk,kc-1,3)
        }
        for k in pd:
            pd[k] = torch.nn.Parameter(pd[k])
        if not args.train_means:
            pd["means"].requires_grad_(False)
        params.append(pd)
        frozen_shN_tail.append(shN_full[:, kc - 1:].clone())          # kept for export

    def render_attrs(t):
        """Differentiable render-space tensors (before STE) for frame t."""
        p = params[t]
        means = p["means"]
        quats = F.normalize(p["quats"], dim=-1)
        scales = torch.exp(p["scales"])
        op = torch.sigmoid(p["opacities"])
        sh = torch.cat([p["sh0"], p["shN"]], dim=1)                    # (Nk,kc,3)
        return means, quats, scales, op, sh

    @torch.no_grad()
    def frame_attrs_np(t):
        """numpy attr dict exactly as rd_eval_gop builds it (post-prune/trunc)."""
        p = params[t]
        return {
            "means": p["means"].detach().cpu().numpy(),
            "log_scales": p["scales"].detach().cpu().numpy(),
            "quats": F.normalize(p["quats"], dim=-1).detach().cpu().numpy(),
            "op": torch.sigmoid(p["opacities"]).detach().cpu().numpy(),
            "sh": torch.cat([p["sh0"], p["shN"]], dim=1).detach().cpu().numpy(),
        }

    # ---- FROZEN global norm + frame-0 layout (computed once) ----
    attrs0_list = [frame_attrs_np(t) for t in range(args.frames)]
    norm = compute_norm(attrs0_list)
    layout = compute_layout(attrs0_list[0]["means"], attrs0_list[0]["op"],
                            M=args.M, N=args.N)
    _, meta_tpl = pack_frame(attrs0_list[0], layout, norm)
    meta_tpl["sh_degree"] = args.sh_trunc
    inv_order = np.argsort(layout["order"])       # original_g -> packed row
    assert Nk == layout["ng"]

    # ---- codec in the loop ----
    codec = PackUVCodec(layout, norm, meta_tpl, args.qp, lossless_blocks,
                        args.out_dir, args.codec, inv_order,
                        lambda: [frame_attrs_np(t) for t in range(args.frames)],
                        args.frames, device)
    codec.refresh_k = args.refresh_k

    init_render = {t: [x.detach().clone() for x in render_attrs(t)]
                   for t in range(args.frames)} if args.anchor > 0 else None

    def ste_render(t):
        means, quats, scales, op, sh = render_attrs(t)
        c = codec.cache
        means = means + (c["means"][t] - means).detach()
        scales = scales + (c["scales"][t] - scales).detach()
        quats = quats + (c["quats"][t] - quats).detach()
        op = op + (c["op"][t] - op).detach()
        sh = sh + (c["sh"][t] - sh).detach()
        return means, quats, scales, op, sh

    # ---- cameras + preloaded GT (19 train cams, cam00 held out) ----
    train_cams_pf, gt_pf, test_cam_pf = [], [], []
    for t in frames:
        fd = f"{base}/frame{t:06d}"
        tr, te, _, _ = load_scene(fd + "/sparse/0", fd + "/images",
                                  test_names={args.test_name})
        train_cams_pf.append(tr)
        gt_pf.append([c.load_image() for c in tr])   # keep on CPU (GPU-transfer per step)
        test_cam_pf.append(te)
    n_cams = len(train_cams_pf[0])
    print(f"{args.frames} frames x {n_cams} train cams (held out {args.test_name})",
          flush=True)

    # ---- optimizer (paper LRS x lr_scale; means x scene extent) ----
    opt_groups = []
    for name in ["scales", "quats", "opacities", "sh0", "shN"]:
        lr = LRS["shN" if name == "shN" else name] * args.lr_scale
        opt_groups.append({"params": [params[t][name] for t in range(args.frames)],
                           "lr": lr, "name": name})
    if args.train_means:
        opt_groups.append({"params": [params[t]["means"] for t in range(args.frames)],
                           "lr": LRS["means"] * ext * args.lr_scale, "name": "means"})
    opt = torch.optim.Adam(opt_groups, eps=1e-15, betas=(0.9, 0.999))

    @torch.no_grad()
    def eval_cam00(step):
        codec.maybe_refresh(step)
        ps = []
        for t in range(args.frames):
            means, quats, scales, op, sh = ste_render(t)  # forward = decoded
            cam = test_cam_pf[t][0]
            colors, _, _ = rasterize_attrs(means, quats, scales, op, sh, cam,
                                           args.sh_trunc, device, "classic")
            pred = colors[0].clamp(0, 1)
            gt = cam.load_image().to(device)
            mse = float(((pred - gt) ** 2).mean())
            ps.append(10.0 * np.log10(1.0 / max(mse, 1e-10)))
        m = float(np.mean(ps))
        print(f"  eval @step {step}: cam00 mean PSNR {m:.3f} "
              f"({codec.img_bytes/1e6/args.frames:.4f} MB/frame)", flush=True)
        return m

    # ---- training loop ----
    print(f"=== SCL fine-tune: qp={args.qp} sh_trunc={args.sh_trunc} "
          f"steps={args.steps} refresh_k={args.refresh_k} "
          f"lr_scale={args.lr_scale} train_means={args.train_means} ===", flush=True)
    codec.refresh(0)
    base_psnr = eval_cam00(0)
    cam_order = np.random.permutation(n_cams).tolist()
    for step in range(1, args.steps + 1):
        codec.maybe_refresh(step)
        t = step % args.frames
        means, quats, scales, op, sh = ste_render(t)
        if not cam_order:
            cam_order = np.random.permutation(n_cams).tolist()
        ci = cam_order.pop()
        cam = train_cams_pf[t][ci]
        gt = gt_pf[t][ci].to(device)
        colors, _, _ = rasterize_attrs(means, quats, scales, op, sh, cam,
                                       args.sh_trunc, device, "classic")
        pred = colors[0].clamp(0, 1)
        l1 = (pred - gt).abs().mean()
        ss = 1.0 - fused_ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = (1 - args.lambda_ssim) * l1 + args.lambda_ssim * ss
        if args.anchor > 0:
            _, q0, s0, o0, sh0v = init_render[t]
            _, qr, sr, orr, shr = render_attrs(t)
            loss = loss + args.anchor * ((sr - s0).pow(2).mean()
                                         + (qr - q0).pow(2).mean()
                                         + (orr - o0).pow(2).mean()
                                         + (shr - sh0v).pow(2).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"step={step:5d} f{t} cam{ci} loss={loss.item():.4f}", flush=True)
        if step % args.eval_every == 0:
            eval_cam00(step)
    final_psnr = eval_cam00(args.steps)

    # ---- export fine-tuned ckpts (same format; only kept rows overwritten) ----
    print("=== export fine-tuned ckpts ===", flush=True)
    for t in frames:
        c = raw_ckpts[t]
        s = {k: v.clone() for k, v in c["splats"].items()}
        p = params[t]
        s["means"][keep_t.cpu()] = p["means"].detach().cpu()
        s["scales"][keep_t.cpu()] = p["scales"].detach().cpu()
        s["quats"][keep_t.cpu()] = p["quats"].detach().cpu()
        s["opacities"][keep_t.cpu()] = p["opacities"].detach().cpu()
        s["sh0"][keep_t.cpu()] = p["sh0"].detach().cpu()
        # write kept sh coeffs (first kc-1 of shN); tail left as original
        shN_new = s["shN"][keep_t.cpu()].clone()
        shN_new[:, :kc - 1] = p["shN"].detach().cpu()
        s["shN"][keep_t.cpu()] = shN_new
        torch.save({"splats": s, "sh_degree": sh_degree, "scene_extent": ext},
                   os.path.join(args.out_dir, f"f{t:03d}.pt"))

    wall = time.time() - t_start
    with open(os.path.join(args.out_dir, "scl_summary.json"), "w") as f:
        json.dump({"args": vars(args), "n_kept": Nk,
                   "in_loop_cam00_base": base_psnr,
                   "in_loop_cam00_final": final_psnr,
                   "in_loop_MB_per_frame": codec.img_bytes / 1e6 / args.frames,
                   "wallclock_s": wall}, f, indent=2)
    print(f"DONE -> {args.out_dir}  in-loop cam00 {base_psnr:.3f} -> "
          f"{final_psnr:.3f}  [{wall:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
