"""PackUV Gaussian model with Low-Precision Optimization (LPO).

Uses the gsplat idiom: a ParameterDict of {means, scales(log), quats,
opacities(logit), sh0, shN} plus one Adam per parameter, so gsplat's
DefaultStrategy can densify/prune in place.

LPO: master weights stay fp32; the renderer consumes a uniformly quantized proxy
via a straight-through estimator (STE) -- 8-bit for {scale, rotation, opacity,
color}, 16-bit for position -- exactly as in the paper.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

C0 = 0.28209479177387814  # SH DC constant

# standard 3DGS per-attribute learning rates (means scaled by scene extent)
LRS = {
    "means": 1.6e-4,
    "scales": 5e-3,
    "quats": 1e-3,
    "opacities": 5e-2,
    "sh0": 2.5e-3,
    "shN": 2.5e-3 / 20,
}


def rgb_to_sh(rgb):
    return (rgb - 0.5) / C0


def knn_mean_dist(x, k=4, chunk=2048):
    """Mean distance to k nearest neighbors (excluding self), chunked on GPU."""
    N = x.shape[0]
    out = torch.empty(N, device=x.device)
    for i in range(0, N, chunk):
        d = torch.cdist(x[i:i + chunk], x)
        knn = d.topk(k + 1, largest=False).values[:, 1:]
        out[i:i + chunk] = knn.mean(dim=1)
    return out


def fake_quant(x, bits, per_channel=True):
    """Uniform min/max fake-quantization with STE; returns dequantized tensor."""
    if per_channel and x.dim() == 2:
        lo = x.min(dim=0, keepdim=True).values.detach()
        hi = x.max(dim=0, keepdim=True).values.detach()
    else:
        lo = x.min().detach()
        hi = x.max().detach()
    step = (hi - lo).clamp_min(1e-12) / (2 ** bits - 1)
    q = torch.round((x - lo) / step)
    xq = q * step + lo
    return x + (xq - x).detach()


def create_splats(xyz, rgb, sh_degree=1, init_opacity=0.1, scene_scale=1.0,
                  device="cuda", lr_scale=1.0):
    xyz = torch.as_tensor(xyz, dtype=torch.float32, device=device)
    rgb = torch.as_tensor(rgb, dtype=torch.float32, device=device)
    N = xyz.shape[0]

    dist = knn_mean_dist(xyz, k=4).clamp_min(1e-7)
    log_scales = torch.log(dist)[:, None].repeat(1, 3)
    quats = torch.zeros(N, 4, device=device); quats[:, 0] = 1.0
    logit_op = torch.logit(torch.full((N,), init_opacity, device=device))
    n_rest = (sh_degree + 1) ** 2 - 1
    sh0 = rgb_to_sh(rgb)[:, None, :]
    shN = torch.zeros(N, n_rest, 3, device=device)

    params = {
        "means": nn.Parameter(xyz),
        "scales": nn.Parameter(log_scales),
        "quats": nn.Parameter(quats),
        "opacities": nn.Parameter(logit_op),
        "sh0": nn.Parameter(sh0),
        "shN": nn.Parameter(shN),
    }
    splats = nn.ParameterDict(params).to(device)

    optimizers = {}
    for name, p in splats.items():
        lr = LRS[name] * lr_scale
        if name == "means":
            lr = lr * scene_scale
        optimizers[name] = torch.optim.Adam([{"params": p, "lr": lr, "name": name}],
                                            eps=1e-15, betas=(0.9, 0.999))
    return splats, optimizers


def get_render_attrs(splats, sh_degree, lpo=True):
    """Return (means, quats, scales, opacities, colors_sh) for gsplat.rasterization."""
    means = splats["means"]
    quats = F.normalize(splats["quats"], dim=-1)
    scales = torch.exp(splats["scales"])
    op = torch.sigmoid(splats["opacities"])
    sh = torch.cat([splats["sh0"], splats["shN"]], dim=1)  # (N,K,3)

    if lpo:
        means = fake_quant(means, 16, per_channel=True)
        scales = torch.exp(fake_quant(splats["scales"], 8, per_channel=True))
        quats = fake_quant(quats, 8, per_channel=True)
        quats = F.normalize(quats, dim=-1)
        op = fake_quant(op[:, None], 8, per_channel=False)[:, 0]
        shflat = fake_quant(sh.reshape(sh.shape[0], -1), 8, per_channel=True)
        sh = shflat.reshape(sh.shape)
    return means, quats, scales, op, sh


def make_optimizers(splats, scene_scale=1.0, lr_scale=1.0):
    opt = {}
    for name, p in splats.items():
        lr = LRS[name] * lr_scale
        if name == "means":
            lr = lr * scene_scale
        opt[name] = torch.optim.Adam([{"params": p, "lr": lr, "name": name}],
                                     eps=1e-15, betas=(0.9, 0.999))
    return opt


def clone_splats(splats, device="cuda"):
    return nn.ParameterDict(
        {k: nn.Parameter(v.detach().clone()) for k, v in splats.items()}).to(device)
