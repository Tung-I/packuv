"""Sweep (M,K) for the UV atlas packing: per-layer-cropped, empty-cell-filled FFV1,
measuring MB/frame and (Max-K snapped) render PSNR. Uses the free keyframe as a
stand-in geometry to find the target packing config before the from-scratch fit."""
import os, subprocess, sys
import numpy as np, torch, torch.nn.functional as F
from scipy import ndimage
from packuv.scene import load_scene
from packuv.train import rasterize_attrs, psnr
from packuv.pack import far_mask

FF = os.environ["FFMPEG_BIN"]
base = "/work/pi_rsitaram_umass_edu/tungi/datasets/n3d/flame_steak_3dgs/frame000000"
train, test, _, _ = load_scene(base + "/sparse/0", base + "/images", test_names={"cam00.png"})
cam_ctr = np.stack([np.linalg.inv(c.viewmat.numpy())[:3, 3] for c in train + test]).mean(0)
ck = torch.load("out/flame_steak/f000.pt", map_location="cpu"); s = ck["splats"]; ext = ck["scene_extent"]
means = s["means"].numpy(); mc = np.median(means, 0); keep = far_mask(means, mc, 12 * ext)
means = means[keep]; quats = F.normalize(s["quats"], dim=-1).numpy()[keep]
logscl = s["scales"].numpy()[keep]; lop = s["opacities"].numpy()[keep]
sh = np.concatenate([s["sh0"].numpy()[keep], s["shN"].numpy()[keep]], 1)
op = 1 / (1 + np.exp(-lop))
gt = test[0].load_image().cuda()


def ffv1(img):
    subprocess.run([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                    "-s", f"{img.shape[1]}x{img.shape[0]}", "-i", "-", "-c:v", "ffv1",
                    "-level", "3", "/tmp/e.mkv"], input=np.ascontiguousarray(img).tobytes())
    return os.path.getsize("/tmp/e.mkv")


def q(x, b):
    lo, hi = x.min(0), x.max(0)
    return np.round((x - lo) / np.clip(hi - lo, 1e-9, None) * (2 ** b - 1)).astype(np.int64)


def run(M, K, center):
    p = means - center; rho = np.linalg.norm(p, axis=1); dv = p / rho[:, None]
    th = np.arctan2(dv[:, 1], dv[:, 0]); ph = np.arccos(np.clip(dv[:, 2], -1, 1))
    u = np.clip(np.floor((np.pi + th) / (2 * np.pi) * M), 0, M - 1).astype(int)
    v = np.clip(np.floor(ph / np.pi * M), 0, M - 1).astype(int)
    cell = u * M + v; order = np.lexsort((-op, cell)); c = cell[order]
    first = np.concatenate([[0], np.flatnonzero(c[1:] != c[:-1]) + 1])
    counts = np.diff(np.concatenate([first, [len(c)]]))
    rank = np.arange(len(c)) - np.repeat(first, counts); layer = np.empty(len(c), int); layer[order] = rank
    sel = layer < K
    # PSNR (snapped to cell-center dir, Max-K kept)
    thc = ((u + 0.5) / M) * 2 * np.pi - np.pi; phc = ((v + 0.5) / M) * np.pi
    dc = np.stack([np.sin(phc) * np.cos(thc), np.sin(phc) * np.sin(thc), np.cos(phc)], 1)
    ms = center + rho[:, None] * dc
    col, _, _ = rasterize_attrs(torch.tensor(ms[sel]).float().cuda(), torch.tensor(quats[sel]).float().cuda(),
                                torch.tensor(np.exp(logscl[sel])).float().cuda(), torch.tensor(op[sel]).float().cuda(),
                                torch.tensor(sh[sel]).float().cuda(), test[0], 3, "cuda", "classic")
    ps = psnr(col[0].clamp(0, 1), gt).item()
    # pack: channels rho(16b->2), scale3, quat4, op1, sh48
    rc = q(rho[:, None], 16); allc = np.concatenate([
        rc >> 8, rc & 255, q(logscl, 8), q(quats, 8), np.clip(q(op[:, None], 8), 1, 255), q(sh.reshape(len(u), -1), 8)], 1).astype(np.uint8)
    C = allc.shape[1]; tot = 0
    for k in range(K):
        mk = (layer == k) & sel; uk, vk, ck2 = u[mk], v[mk], allc[mk]
        if len(uk) == 0: continue
        u0, u1, v0, v1 = uk.min(), uk.max() + 1, vk.min(), vk.max() + 1
        H, W = u1 - u0, v1 - v0; uk, vk = uk - u0, vk - v0
        occ = np.zeros((H, W), bool); occ[uk, vk] = True
        idx = ndimage.distance_transform_edt(~occ, return_distances=False, return_indices=True)
        tot += ffv1(occ.astype(np.uint8) * 255)
        for cc in range(C):
            chan = np.zeros((H, W), np.uint8); chan[uk, vk] = ck2[:, cc]
            tot += ffv1(chan[tuple(idx)])
    return ps, tot / 1e6, int(sel.sum())


print(f"{'M':>5}{'K':>4}{'PSNR':>7}{'MB/frame':>10}{'#gauss':>9}")
for M in [256, 384, 512]:
    for K in [16, 32]:
        ps, mb, ng = run(M, K, cam_ctr)
        print(f"{M:5d}{K:4d}{ps:7.2f}{mb:10.3f}{ng:9d}", flush=True)
