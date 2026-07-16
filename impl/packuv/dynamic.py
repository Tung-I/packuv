"""Dynamic PackUV: fit a GoP of frames with a shared, temporally-stable atlas
layout, then FFV1-encode the atlas sequence and measure RD.

Keyframe (frame 0) is trained with densification to establish the Gaussian set
and atlas layout. Transition frames are warm-started from the previous frame and
refined (attributes only, no densify/prune) so the Gaussian set -- hence the
(u,v,layer) atlas layout and the shared per-channel normalization -- stays fixed
across the GoP (paper: "temporally consistent UV layouts, per-pixel updates").
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from .model import create_splats, make_optimizers, clone_splats
from .scene import load_scene
from .train import train_scene, scene_extent
from .pack import (compute_norm, compute_layout, pack_frame, image_to_attrs,
                   far_mask, apply_mask)
from .codec import (encode_ffv1, decode_ffv1, encode_video, decode_video,
                    write_sidecar, read_sidecar)
from .eval import render_attrs_np


def _frame_dir(base, i):
    return os.path.join(base, f"frame{i:06d}")


def splats_to_attrs(splats):
    s = splats
    quats = F.normalize(s["quats"].detach().cpu(), dim=-1).numpy()
    sh = torch.cat([s["sh0"], s["shN"]], dim=1).detach().cpu().numpy()
    return {
        "means": s["means"].detach().cpu().numpy(),
        "log_scales": s["scales"].detach().cpu().numpy(),
        "quats": quats,
        "op": torch.sigmoid(s["opacities"].detach().cpu()).numpy(),
        "sh": sh,
    }


def train_gop(base, frames, out_dir, sh_degree=3, key_iters=12000,
              trans_iters=3000, test_name="cam00.png", init_ply=None,
              cap_max=200000, freeze_static=True, device="cuda"):
    os.makedirs(out_dir, exist_ok=True)
    ckpts = []

    # keyframe (frame 0): full densification
    f0 = _frame_dir(base, frames[0])
    ck0 = os.path.join(out_dir, f"f{frames[0]:03d}.pt")
    print(f"=== keyframe frame {frames[0]} ===", flush=True)
    ixyz = irgb = None
    if init_ply is not None:
        from .scene import load_ply_points
        ixyz, irgb = load_ply_points(init_ply)
        print(f"  dense init from {init_ply}: {ixyz.shape[0]} pts", flush=True)
    splats, opt, _ = train_scene(
        f0 + "/sparse/0", f0 + "/images", ck0, sh_degree=sh_degree,
        iters=key_iters, refine_stop=int(key_iters * 0.75),
        test_names={test_name}, init_xyz=ixyz, init_rgb=irgb,
        strategy_type="mcmc", cap_max=cap_max, opacity_reg=0.01, scale_reg=0.01,
        rasterize_mode="classic", lpo=False, log_every=max(1000, key_iters // 5))
    ckpts.append(ck0)

    train0 = load_scene(f0 + "/sparse/0", f0 + "/images", test_names={test_name})[0]
    ext = scene_extent(train0)

    # flow/diff-guided Gaussian labeling: freeze static Gaussians across the GoP so
    # they are bit-identical every frame (=> inter-frame codec stores them once).
    dyn = None
    if freeze_static:
        dyn = compute_dynamic_mask(splats["means"].detach().cpu().numpy(), base,
                                   frames, train0, thresh=0.10, dilate=4, device=device)
        print(f"  dynamic Gaussians: {int(dyn.sum())}/{dyn.size} "
              f"({100*dyn.mean():.1f}%) -- freezing the rest", flush=True)

    # transition frames: warm-start, attributes only, static frozen
    for t in frames[1:]:
        fd = _frame_dir(base, t)
        ck = os.path.join(out_dir, f"f{t:03d}.pt")
        print(f"=== transition frame {t} (warm-start, static frozen) ===", flush=True)
        warm = clone_splats(splats, device)
        opts = make_optimizers(warm, scene_scale=ext, lr_scale=0.3)
        splats, _, _ = train_scene(
            fd + "/sparse/0", fd + "/images", ck, sh_degree=sh_degree,
            iters=trans_iters, test_names={test_name},
            init_splats=(warm, opts), densify=False, rasterize_mode="classic",
            lambda_scale=0.0, lambda_opacity=0.0, lpo=False,
            freeze_mask=(~dyn if dyn is not None else None),
            log_every=max(500, trans_iters // 2))
        ckpts.append(ck)
    return ckpts


@torch.no_grad()
def rd_eval_gop(base, frames, ckpts, work_dir, M=1024, N=1024, radius_mult=4.0,
                sh_trunc=None, codec="libx264", test_name="cam00.png", device="cuda",
                compute_lpips=True, lossy_qp=None,
                lossless_blocks=("pos_hi", "pos_lo", "op")):
    os.makedirs(work_dir, exist_ok=True)
    # load per-frame attrs (index-aligned across the GoP)
    attrs_list, sh_degree = [], None
    for ck in ckpts:
        c = torch.load(ck, map_location="cpu")
        sh_degree = c["sh_degree"]; ext = c.get("scene_extent", 1.0)
        attrs_list.append({
            "means": c["splats"]["means"].numpy(),
            "log_scales": c["splats"]["scales"].numpy(),
            "quats": F.normalize(c["splats"]["quats"], dim=-1).numpy(),
            "op": torch.sigmoid(c["splats"]["opacities"]).numpy(),
            "sh": torch.cat([c["splats"]["sh0"], c["splats"]["shN"]], dim=1).numpy(),
        })

    # prune far-field junk (shared mask from frame 0 keeps the GoP index-aligned).
    # Scene-adaptive radius = radius_mult * P90(radial) captures real content while
    # dropping MCMC flyaways, across scenes of different scale.
    center = np.median(attrs_list[0]["means"], axis=0)
    radial = np.linalg.norm(attrs_list[0]["means"] - center, axis=1)
    radius = radius_mult * float(np.percentile(radial, 90))
    keep = far_mask(attrs_list[0]["means"], center, radius)
    print(f"  prune: keep {int(keep.sum())}/{keep.size} within r={radius:.1f}", flush=True)
    attrs_list = [apply_mask(a, keep) for a in attrs_list]

    if sh_trunc is not None and sh_trunc < sh_degree:                 # rate knob
        kc = (sh_trunc + 1) ** 2
        attrs_list = [{**a, "sh": a["sh"][:, :kc, :]} for a in attrs_list]
        sh_degree = sh_trunc

    norm = compute_norm(attrs_list)                                   # global over GoP
    layout = compute_layout(attrs_list[0]["means"], attrs_list[0]["op"], M=M, N=N)

    seq, meta = [], None
    for a in attrs_list:
        img, meta = pack_frame(a, layout, norm)
        seq.append(img)
    seq = np.stack(seq, 0)                                           # (T,H,W,C)
    meta["sh_degree"] = sh_degree

    qp_per_channel = None
    if lossy_qp is not None:
        qp_per_channel = []
        for name, w in meta["layout_channels"]:
            qp_per_channel += [None if name in lossless_blocks
                               else int(lossy_qp)] * w
        print(f"  lossy_qp={lossy_qp} on "
              f"{sum(q is not None for q in qp_per_channel)}/"
              f"{len(qp_per_channel)} channels", flush=True)
    img_bytes = encode_video(seq, os.path.join(work_dir, "video"), codec=codec,
                             qp_per_channel=qp_per_channel)
    side_bytes = write_sidecar(meta, os.path.join(work_dir, "sidecar.json.gz"))
    total_bytes = img_bytes + side_bytes

    meta2 = read_sidecar(os.path.join(work_dir, "sidecar.json.gz"))
    seq2 = decode_video(os.path.join(work_dir, "video"), meta2, len(frames))
    if lossy_qp is None:
        assert np.array_equal(seq, seq2), "inter-frame codec not lossless!"

    psnr_m = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_m = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_m = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(device) if compute_lpips else None

    per_frame = []
    for i, t in enumerate(frames):
        fd = _frame_dir(base, t)
        _, test_cams, _, _ = load_scene(fd + "/sparse/0", fd + "/images",
                                        test_names={test_name})
        dattrs = image_to_attrs(seq2[i], meta2)
        ps, ss, lp = [], [], []
        for cam in test_cams:
            gt = cam.load_image().to(device).permute(2, 0, 1)[None]
            pred = render_attrs_np(dattrs, cam, sh_degree, device, "classic").permute(2, 0, 1)[None]
            ps.append(psnr_m(pred, gt).item()); ss.append(ssim_m(pred, gt).item())
            if lpips_m is not None:
                lp.append(lpips_m(pred, gt).item())
        per_frame.append({"frame": t, "psnr": float(np.mean(ps)),
                          "ssim": float(np.mean(ss)),
                          "lpips": float(np.mean(lp)) if lp else None})
        print(f"  frame {t}: PSNR {per_frame[-1]['psnr']:.2f}", flush=True)

    result = {
        "psnr": float(np.mean([p["psnr"] for p in per_frame])),
        "ssim": float(np.mean([p["ssim"] for p in per_frame])),
        "lpips": float(np.mean([p["lpips"] for p in per_frame])) if compute_lpips else None,
        "num_frames": len(frames),
        "num_gaussians": int(attrs_list[0]["means"].shape[0]),
        "total_bytes": int(total_bytes), "img_bytes": int(img_bytes),
        "sidecar_bytes": int(side_bytes),
        "bytes_per_frame": total_bytes / len(frames),
        "MB_per_frame": total_bytes / len(frames) / 1e6,
        "MB_total": total_bytes / 1e6,
        "atlas_hw": [meta["H"], meta["W"]],
        "per_frame": per_frame,
    }
    return result


@torch.no_grad()
def compute_dynamic_mask(means, base, frames, train_cams, thresh=0.06, dilate=7, device="cuda"):
    """Flow/diff-guided Gaussian labeling (paper Sec 4.2.2, point-projection variant).
    A Gaussian is 'dynamic' if its projected center lands in a region that changes
    over the GoP (max |I_t - I_0|) in ANY camera; the rest are frozen as static."""
    import imageio.v2 as imageio
    from scipy import ndimage
    means_t = torch.as_tensor(means, dtype=torch.float32, device=device)
    dyn = torch.zeros(means_t.shape[0], dtype=torch.bool, device=device)
    for cam in train_cams:
        # per-camera max pixel change vs frame 0 over the GoP
        base0 = imageio.imread(cam.image_path).astype(np.float32) / 255.0
        maxdiff = np.zeros(base0.shape[:2], np.float32)
        for t in frames[1:]:
            p = os.path.join(_frame_dir(base, t), "images", cam.name)
            it = imageio.imread(p).astype(np.float32) / 255.0
            maxdiff = np.maximum(maxdiff, np.abs(it[..., :3] - base0[..., :3]).max(-1))
        dmask = ndimage.binary_dilation(maxdiff > thresh, iterations=dilate)
        # project gaussian centers into this camera
        w2c = cam.viewmat.to(device); K = cam.K.to(device)
        pc = (w2c[:3, :3] @ means_t.T + w2c[:3, 3:4]).T          # (N,3) cam space
        z = pc[:, 2].clamp_min(1e-6)
        x = (K[0, 0] * pc[:, 0] / z + K[0, 2]).round().long()
        y = (K[1, 1] * pc[:, 1] / z + K[1, 2]).round().long()
        H, W = dmask.shape
        inb = (pc[:, 2] > 0) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        dm = torch.as_tensor(dmask, device=device)
        idx = torch.nonzero(inb).squeeze(1)
        hit = dm[y[idx], x[idx]]
        dyn[idx[hit]] = True
    return dyn.cpu().numpy()
