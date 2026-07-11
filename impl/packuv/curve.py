"""Post-hoc rate-distortion curves from a trained PackUV model.

Two cheap, monotone rate knobs applied at pack time (no retraining):
  - SH-degree truncation: keep only the first (d+1)^2 SH coefficients (fewer color
    channels -> lower rate, mild quality loss on low-view-dependence scenes).
  - Opacity pruning: drop Gaussians with opacity below a threshold (fewer
    Gaussians -> lower rate).
Each config is packed -> lossless-coded -> decoded -> rendered to give one
(bitrate, PSNR/SSIM/LPIPS) operating point.
"""
import os

import numpy as np
import torch

from .pack import compute_norm, compute_layout, pack_frame, image_to_attrs
from .codec import encode_png, decode_png, write_sidecar
from .eval import render_attrs_np, splats_to_attrs_np


def truncate_sh(attrs, sh_degree):
    kc = (sh_degree + 1) ** 2
    a = dict(attrs); a["sh"] = attrs["sh"][:, :kc, :].copy()
    return a


def prune_opacity(attrs, thresh):
    keep = attrs["op"] > thresh
    return {k: (v[keep] if k != "sh" else v[keep]) for k, v in attrs.items()}


def rd_static_point(attrs, test_cams, sh_degree, work_dir, device="cuda",
                    metrics=None):
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    if metrics is None:
        metrics = (PeakSignalNoiseRatio(data_range=1.0).to(device),
                   StructuralSimilarityIndexMeasure(data_range=1.0).to(device))
    psnr_m, ssim_m = metrics
    norm = compute_norm([attrs])
    layout = compute_layout(attrs["means"], attrs["op"])
    img, meta = pack_frame(attrs, layout, norm)
    meta["sh_degree"] = sh_degree
    os.makedirs(work_dir, exist_ok=True)
    b = encode_png(img, os.path.join(work_dir, "planes"))
    b += write_sidecar(meta, os.path.join(work_dir, "sidecar.json.gz"))
    dattrs = image_to_attrs(decode_png(os.path.join(work_dir, "planes"), meta), meta)
    ps, ss = [], []
    with torch.no_grad():
        for cam in test_cams:
            gt = cam.load_image().to(device).permute(2, 0, 1)[None]
            pred = render_attrs_np(dattrs, cam, sh_degree, device).permute(2, 0, 1)[None]
            ps.append(psnr_m(pred, gt).item()); ss.append(ssim_m(pred, gt).item())
    return {"sh_degree": sh_degree, "num_gaussians": int(attrs["means"].shape[0]),
            "psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)),
            "bytes": int(b), "MB": b / 1e6}


def rd_curve_static(ckpt_path, test_cams, out_dir, sh_levels=(3, 1, 0),
                    op_threshs=(0.0,), device="cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    base = splats_to_attrs_np(ckpt)
    pts = []
    for th in op_threshs:
        a0 = prune_opacity(base, th) if th > 0 else base
        for d in sh_levels:
            a = truncate_sh(a0, d)
            wd = os.path.join(out_dir, f"sh{d}_op{th}")
            p = rd_static_point(a, test_cams, d, wd, device=device)
            p["op_thresh"] = th
            pts.append(p)
            print(f"  sh{d} op>{th}: PSNR {p['psnr']:.2f}  {p['MB']:.2f} MB  "
                  f"({p['num_gaussians']} g)", flush=True)
    return pts
