"""Single-scene PackUV-GS training (works for a static scene or one video frame).

Pipeline: gsplat rasterization + DefaultStrategy densification + Low-Precision
Optimization (LPO) + photometric (L1+SSIM) and scale/opacity regularizers.
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from fused_ssim import fused_ssim
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy

from .model import create_splats, get_render_attrs
from .scene import load_scene


def scene_extent(cams):
    centers = np.stack([np.linalg.inv(c.viewmat.numpy())[:3, 3] for c in cams])
    c = centers.mean(0)
    return float(np.linalg.norm(centers - c, axis=1).max())


def psnr(a, b):
    return -10.0 * torch.log10(((a - b) ** 2).mean())


def rasterize_attrs(means, quats, scales, op, sh, cam, sh_degree_active, device,
                    rasterize_mode="antialiased"):
    viewmat = cam.viewmat.to(device)[None]
    K = cam.K.to(device)[None]
    return rasterization(
        means=means, quats=quats, scales=scales, opacities=op, colors=sh,
        viewmats=viewmat, Ks=K, width=cam.width, height=cam.height,
        sh_degree=sh_degree_active, packed=True, rasterize_mode=rasterize_mode,
    )


def render(splats, cam, sh_degree_active, sh_degree, lpo, device, bg=None,
           rasterize_mode="antialiased"):
    means, quats, scales, op, sh = get_render_attrs(splats, sh_degree, lpo=lpo)
    return rasterize_attrs(means, quats, scales, op, sh, cam, sh_degree_active,
                           device, rasterize_mode)


def train_scene(colmap_dir, images_dir, out_path, sh_degree=1, iters=30000,
                test_every=None, test_names=None, init_xyz=None, init_rgb=None,
                init_splats=None, lambda_ssim=0.2, lambda_scale=1e-4,
                lambda_opacity=1e-4, densify=True, refine_stop=15000,
                reset_every=3000, white_bg=False, log_every=2000, lpo=False,
                strategy_type="default", cap_max=200000, opacity_reg=0.0,
                scale_reg=0.0, rasterize_mode="antialiased", freeze_mask=None,
                device="cuda", seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    train_cams, test_cams, xyz, rgb = load_scene(
        colmap_dir, images_dir, test_every=test_every, test_names=test_names)
    if init_xyz is not None:
        xyz, rgb = init_xyz, init_rgb
    ext = scene_extent(train_cams + test_cams)

    if init_splats is not None:
        splats, optimizers = init_splats
    else:
        splats, optimizers = create_splats(xyz, rgb, sh_degree=sh_degree,
                                            scene_scale=ext, device=device)

    mcmc = strategy_type == "mcmc"
    if mcmc:
        strategy = MCMCStrategy(cap_max=cap_max, refine_start_iter=500,
                                refine_stop_iter=refine_stop, refine_every=100,
                                min_opacity=0.005, verbose=False)
        strat_state = strategy.initialize_state()
    else:
        strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=refine_stop,
                                   reset_every=reset_every, refine_every=100, verbose=False)
        strat_state = strategy.initialize_state(scene_scale=ext)
    if densify:
        strategy.check_sanity(splats, optimizers)

    bg = torch.ones(1, 3, device=device) if white_bg else torch.zeros(1, 3, device=device)
    smax = 0.1 * ext
    means_lr0 = optimizers["means"].param_groups[0]["lr"]
    frozen = None
    if freeze_mask is not None:
        frozen = torch.as_tensor(freeze_mask, dtype=torch.bool, device=device)

    # preload images
    imgs = [c.load_image().to(device) for c in train_cams]
    order = []

    for step in range(iters):
        if not order:
            order = torch.randperm(len(train_cams)).tolist()
        idx = order.pop()
        cam, gt = train_cams[idx], imgs[idx]
        sh_active = min(step // 1000, sh_degree)

        colors, alphas, info = render(splats, cam, sh_active, sh_degree, lpo, device,
                                      bg, rasterize_mode)
        pred = colors[0].clamp(0, 1)                      # (H,W,3)

        if densify:
            strategy.step_pre_backward(splats, optimizers, strat_state, step, info)

        l1 = (pred - gt).abs().mean()
        ss = 1.0 - fused_ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = (1 - lambda_ssim) * l1 + lambda_ssim * ss
        scales = torch.exp(splats["scales"])
        op = torch.sigmoid(splats["opacities"])
        if mcmc:
            # MCMC L1 opacity/scale regularizers (keep the model compact & floater-free)
            loss = loss + opacity_reg * op.abs().mean() + scale_reg * scales.abs().mean()
        else:
            # paper eq 5,6 regularizers
            loss = loss + lambda_scale * (F.relu(scales.max(dim=-1).values - smax) ** 2).mean()
            loss = loss + lambda_opacity * (op * (1 - op)).mean()

        loss.backward()

        if frozen is not None:                       # freeze static Gaussians
            for p in splats.values():
                if p.grad is not None:
                    p.grad[frozen] = 0

        cur_means_lr = means_lr0 * (0.01 ** (step / iters))
        if densify:
            if mcmc:
                strategy.step_post_backward(splats, optimizers, strat_state, step, info,
                                            lr=cur_means_lr)
            else:
                strategy.step_post_backward(splats, optimizers, strat_state, step, info,
                                            packed=True)
        for opt in optimizers.values():
            opt.step(); opt.zero_grad(set_to_none=True)
        optimizers["means"].param_groups[0]["lr"] = cur_means_lr

        if (step + 1) % log_every == 0 or step == iters - 1:
            p = evaluate(splats, test_cams, sh_degree, device, bg, lpo=lpo,
                         rasterize_mode=rasterize_mode)
            print(f"  [{step+1:6d}] loss {loss.item():.4f}  N {splats['means'].shape[0]:7d}  "
                  f"test PSNR {p:.2f}", flush=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({"splats": {k: v.detach().cpu() for k, v in splats.items()},
                "sh_degree": sh_degree, "scene_extent": ext}, out_path)
    return splats, optimizers, test_cams


@torch.no_grad()
def evaluate(splats, test_cams, sh_degree, device="cuda", bg=None, lpo=True,
             rasterize_mode="antialiased"):
    if bg is None:
        bg = torch.zeros(1, 3, device=device)
    tot = 0.0
    for cam in test_cams:
        gt = cam.load_image().to(device)
        colors, _, _ = render(splats, cam, sh_degree, sh_degree, lpo, device, bg,
                              rasterize_mode)
        tot += psnr(colors[0].clamp(0, 1), gt).item()
    return tot / len(test_cams)
