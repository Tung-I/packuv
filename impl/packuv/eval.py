"""RD evaluation: trained model -> PackUV atlas -> lossless codec -> decode ->
render -> quality metrics + encoded size."""
import os

import numpy as np
import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from .pack import compute_norm, compute_layout, pack_frame, image_to_attrs
from .codec import encode_png, decode_png, write_sidecar, read_sidecar
from .train import rasterize_attrs


def splats_to_attrs_np(ckpt):
    """Convert a saved training checkpoint to render-ready numpy attrs (pre-pack)."""
    s = ckpt["splats"]
    quats = torch.nn.functional.normalize(s["quats"], dim=-1).numpy()
    sh = torch.cat([s["sh0"], s["shN"]], dim=1).numpy()
    return {
        "means": s["means"].numpy(),
        "log_scales": s["scales"].numpy(),
        "quats": quats,
        "op": torch.sigmoid(s["opacities"]).numpy(),
        "sh": sh,
    }


@torch.no_grad()
def render_attrs_np(attrs, cam, sh_degree, device="cuda", rasterize_mode="antialiased"):
    means = torch.from_numpy(attrs["means"]).float().to(device)
    quats = torch.from_numpy(attrs["quats"]).float().to(device)
    scales = torch.from_numpy(attrs["scales"]).float().to(device)
    op = torch.from_numpy(attrs["op"]).float().to(device)
    sh = torch.from_numpy(attrs["sh"]).float().to(device)
    colors, _, _ = rasterize_attrs(means, quats, scales, op, sh, cam, sh_degree,
                                   device, rasterize_mode)
    return colors[0].clamp(0, 1)


@torch.no_grad()
def rd_eval(ckpt_path, test_cams, work_dir, M=1024, N=1024, center=None,
            device="cuda", compute_lpips=True):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sh_degree = ckpt["sh_degree"]
    attrs = splats_to_attrs_np(ckpt)

    norm = compute_norm([attrs])
    layout = compute_layout(attrs["means"], attrs["op"], M=M, N=N, center=center)
    img, meta = pack_frame(attrs, layout, norm)
    meta["sh_degree"] = sh_degree
    os.makedirs(work_dir, exist_ok=True)
    img_bytes = encode_png(img, os.path.join(work_dir, "planes"))
    side_bytes = write_sidecar(meta, os.path.join(work_dir, "sidecar.json.gz"))
    total_bytes = img_bytes + side_bytes

    # decode -> attrs -> render
    meta2 = read_sidecar(os.path.join(work_dir, "sidecar.json.gz"))
    img2 = decode_png(os.path.join(work_dir, "planes"), meta2)
    assert np.array_equal(img, img2), "codec not lossless!"
    dattrs = image_to_attrs(img2, meta2)

    psnr_m = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_m = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_m = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(device) if compute_lpips else None

    ps, ss, lp = [], [], []
    for cam in test_cams:
        gt = cam.load_image().to(device).permute(2, 0, 1)[None]
        pred = render_attrs_np(dattrs, cam, sh_degree, device).permute(2, 0, 1)[None]
        ps.append(psnr_m(pred, gt).item())
        ss.append(ssim_m(pred, gt).item())
        if lpips_m is not None:
            lp.append(lpips_m(pred, gt).item())

    return {
        "psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)),
        "lpips": float(np.mean(lp)) if lp else None,
        "num_gaussians": int(attrs["means"].shape[0]),
        "img_bytes": int(img_bytes), "sidecar_bytes": int(side_bytes),
        "total_bytes": int(total_bytes),
        "atlas_hw": [meta["H"], meta["W"]], "MB": total_bytes / 1e6,
    }
