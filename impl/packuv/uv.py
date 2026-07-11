"""Direct UV-space PackUV fitting.

Each Gaussian lives at a discrete UV cell (u,v): its viewing direction is fixed to
that cell's ray, and only the radial depth rho (plus rotation/scale/opacity/color)
is optimized. Position = center + rho * dir(u,v). This is the paper's key idea:
the recovered rho / scale / color / rotation form *smooth geometry-image maps* over
(u,v), which standard video codecs compress far below the entropy of a free-xyz
point set.

Attributes per occupied cell: {rho (1), quat (4), log_scale (3), logit_opacity (1),
SH color}. Multiple Gaussians may share a cell (K opacity-sorted layers).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fused_ssim import fused_ssim
from gsplat.rendering import rasterization

from .model import rgb_to_sh, C0
from .scene import load_scene


def dir_from_cell(u, v, M, N):
    """Cell-center ray direction for grid cell (u,v) under UVGS spherical mapping."""
    theta = ((u + 0.5) / M) * 2 * np.pi - np.pi
    phi = ((v + 0.5) / N) * np.pi
    return np.stack([np.sin(phi) * np.cos(theta),
                     np.sin(phi) * np.sin(theta),
                     np.cos(phi)], axis=-1)


def cell_from_dir(dirs, M, N):
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    theta = np.arctan2(y, x)
    phi = np.arccos(np.clip(z, -1, 1))
    u = np.clip(np.floor((np.pi + theta) / (2 * np.pi) * M), 0, M - 1).astype(np.int64)
    v = np.clip(np.floor(phi / np.pi * N), 0, N - 1).astype(np.int64)
    return u, v


class UVModel(nn.Module):
    def __init__(self, center, u, v, rho, quats, log_scales, logit_op, sh0, shN,
                 M, N, sh_degree, device="cuda"):
        super().__init__()
        self.M, self.N, self.sh_degree = M, N, sh_degree
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("u", torch.as_tensor(u, dtype=torch.long))
        self.register_buffer("v", torch.as_tensor(v, dtype=torch.long))
        d = dir_from_cell(u, v, M, N)
        self.register_buffer("dir", torch.as_tensor(d, dtype=torch.float32))
        self.rho = nn.Parameter(torch.as_tensor(rho, dtype=torch.float32))
        self.quats = nn.Parameter(torch.as_tensor(quats, dtype=torch.float32))
        self.log_scales = nn.Parameter(torch.as_tensor(log_scales, dtype=torch.float32))
        self.logit_op = nn.Parameter(torch.as_tensor(logit_op, dtype=torch.float32))
        self.sh0 = nn.Parameter(torch.as_tensor(sh0, dtype=torch.float32))
        self.shN = nn.Parameter(torch.as_tensor(shN, dtype=torch.float32))
        self.to(device)

    @property
    def num(self):
        return self.rho.shape[0]

    def means(self):
        return self.center[None] + self.rho[:, None].clamp_min(1e-4) * self.dir

    def render_attrs(self):
        return (self.means(), F.normalize(self.quats, dim=-1), torch.exp(self.log_scales),
                torch.sigmoid(self.logit_op), torch.cat([self.sh0, self.shN], dim=1))

    @classmethod
    def from_free(cls, means, quats, log_scales, logit_op, sh0, shN, center, M, N,
                  sh_degree, max_k=None, device="cuda"):
        """Snap a free-xyz Gaussian set onto the UV grid (top-K opacity per cell)."""
        p = means - center[None]
        rho = np.linalg.norm(p, axis=1)
        dirs = p / np.clip(rho, 1e-9, None)[:, None]
        u, v = cell_from_dir(dirs, M, N)
        op = 1.0 / (1.0 + np.exp(-logit_op))
        if max_k is not None:
            cell = u * N + v
            order = np.lexsort((-op, cell))            # by cell, opacity desc
            c = cell[order]
            first = np.concatenate([[0], np.flatnonzero(c[1:] != c[:-1]) + 1])
            counts = np.diff(np.concatenate([first, [len(c)]]))
            rank = np.arange(len(c)) - np.repeat(first, counts)
            keep_sorted = rank < max_k
            keep = np.zeros(len(c), bool); keep[order[keep_sorted]] = True
        else:
            keep = np.ones(len(u), bool)
        s = keep
        return cls(center, u[s], v[s], rho[s], quats[s], log_scales[s], logit_op[s],
                   sh0[s], shN[s], M, N, sh_degree, device=device)


def fit_uv(model, train_cams, iters=4000, lambda_ssim=0.2, sh_warmup=1000,
           scene_scale=1.0, log_every=1000, test_cams=None, device="cuda"):
    lrs = {"rho": 1.6e-4 * scene_scale, "quats": 1e-3, "log_scales": 5e-3,
           "logit_op": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opt = torch.optim.Adam([{"params": getattr(model, k), "lr": v, "name": k}
                            for k, v in lrs.items()], eps=1e-15)
    imgs = [c.load_image().to(device) for c in train_cams]
    order = []
    for step in range(iters):
        if not order:
            order = torch.randperm(len(train_cams)).tolist()
        i = order.pop(); cam, gt = train_cams[i], imgs[i]
        sh_active = min(step // (sh_warmup // max(1, model.sh_degree) + 1), model.sh_degree) if model.sh_degree else 0
        means, quats, scales, op, sh = model.render_attrs()
        colors, _, _ = rasterization(
            means=means, quats=quats, scales=scales, opacities=op, colors=sh,
            viewmats=cam.viewmat.to(device)[None], Ks=cam.K.to(device)[None],
            width=cam.width, height=cam.height, sh_degree=sh_active, packed=True,
            rasterize_mode="classic")
        pred = colors[0].clamp(0, 1)
        l1 = (pred - gt).abs().mean()
        ss = 1.0 - fused_ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = (1 - lambda_ssim) * l1 + lambda_ssim * ss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % log_every == 0 or step == iters - 1:
            msg = f"  uv[{step+1}] loss {loss.item():.4f} N {model.num}"
            if test_cams:
                msg += f" test PSNR {eval_uv(model, test_cams, device):.2f}"
            print(msg, flush=True)
    return model


@torch.no_grad()
def eval_uv(model, test_cams, device="cuda"):
    means, quats, scales, op, sh = model.render_attrs()
    tot = 0.0
    for cam in test_cams:
        gt = cam.load_image().to(device)
        colors, _, _ = rasterization(
            means=means, quats=quats, scales=scales, opacities=op, colors=sh,
            viewmats=cam.viewmat.to(device)[None], Ks=cam.K.to(device)[None],
            width=cam.width, height=cam.height, sh_degree=model.sh_degree,
            packed=True, rasterize_mode="classic")
        mse = ((colors[0].clamp(0, 1) - gt) ** 2).mean()
        tot += (-10 * torch.log10(mse)).item()
    return tot / len(test_cams)
