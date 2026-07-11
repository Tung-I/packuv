"""PackUV representation: pack Gaussian attributes into a 2D UV image.

Core (dense-sorted) variant:
  - Each Gaussian center is spherically projected (UVGS eq. 1) to obtain a
    direction cell (u,v); Gaussians are ordered by that cell so that spatially
    (angularly) neighbouring Gaussians are adjacent in the packed image -> strong
    locality for the 2D codec.
  - They are packed densely (bijectively) row-major into a W x H image: no empty
    grid cells, so all Gaussians are kept losslessly at a compact rate. (The
    paper's multi-layer spherical grid instead relies on Max-K UV pruning *during*
    training to bound occupancy; we keep every trained Gaussian.)
  - 16-bit position (hi/lo 8-bit split), 8-bit scale/rot/opacity/color; padding
    cells carry opacity code 0 (== empty). Per-channel min/max -> sidecar.

For a video GoP the ordering and per-channel normalization are computed ONCE from
the keyframe and shared across frames (Gaussian set is fixed), giving a stable
image sequence for FFV1.
"""
import numpy as np

C0 = 0.28209479177387814
BITS = {"pos": 16, "scale": 8, "quat": 8, "op": 8, "sh": 8}


def spherical_uv(means, center, M, N):
    p = means - center[None, :]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    rho = np.linalg.norm(p, axis=1) + 1e-9
    theta = np.arctan2(y, x)
    phi = np.arccos(np.clip(z / rho, -1, 1))
    u = np.floor((np.pi + theta) / (2 * np.pi) * M).astype(np.int64)
    v = np.floor(phi / np.pi * N).astype(np.int64)
    return np.clip(u, 0, M - 1), np.clip(v, 0, N - 1)


def far_mask(means, center, radius):
    """Keep Gaussians within `radius` of `center` (drops far-field junk floaters
    that don't render but blow up the 16-bit position range)."""
    return np.linalg.norm(means - center[None, :], axis=1) <= radius


def apply_mask(attrs, mask):
    return {k: v[mask] for k, v in attrs.items()}


def _attr_matrix(attrs):
    ng = attrs["means"].shape[0]
    return {
        "pos": attrs["means"], "scale": attrs["log_scales"],
        "quat": attrs["quats"], "op": attrs["op"].reshape(ng, 1),
        "sh": attrs["sh"].reshape(ng, -1),
    }


def compute_norm(attrs_list):
    blocks = {k: [] for k in BITS}
    for a in attrs_list:
        m = _attr_matrix(a)
        for k in BITS:
            blocks[k].append(m[k])
    norm = {}
    for k in BITS:
        x = np.concatenate(blocks[k], axis=0)
        lo = x.min(axis=0); hi = x.max(axis=0)
        step = np.clip(hi - lo, 1e-12, None) / (2 ** BITS[k] - 1)
        norm[k] = (lo, step)
    return norm


def _quant(x, lo, step, bits):
    return np.clip(np.round((x - lo[None]) / step[None]).astype(np.int64), 0, 2 ** bits - 1)


def _dequant(c, lo, step):
    return c.astype(np.float64) * step[None] + lo[None]


def compute_layout(means0, op0, M=1024, N=1024, center=None):
    """Ordering (by spherical direction cell) + image shape, shared across a GoP."""
    if center is None:
        center = np.median(means0, axis=0)
    center = np.asarray(center, np.float64)
    u, v = spherical_uv(means0, center, M, N)
    cellid = u.astype(np.int64) * N + v.astype(np.int64)
    order = np.argsort(cellid, kind="stable")            # cluster by direction
    ng = means0.shape[0]
    W = int(np.ceil(np.sqrt(ng)))
    H = int(np.ceil(ng / W))
    return {"order": order, "H": H, "W": W, "ng": ng, "center": center.tolist()}


def _blocks(attrs, norm):
    m = _attr_matrix(attrs)
    pos = _quant(m["pos"], *norm["pos"], BITS["pos"])
    return [
        ("pos_hi", (pos >> 8).astype(np.uint8)),
        ("pos_lo", (pos & 0xFF).astype(np.uint8)),
        ("scale", _quant(m["scale"], *norm["scale"], 8).astype(np.uint8)),
        ("quat", _quant(m["quat"], *norm["quat"], 8).astype(np.uint8)),
        ("op", np.clip(_quant(m["op"], *norm["op"], 8), 1, 255).astype(np.uint8)),
        ("sh", _quant(m["sh"], *norm["sh"], 8).astype(np.uint8)),
    ]


def pack_frame(attrs, layout, norm):
    """Pack one frame -> (image (H,W,C) uint8, meta)."""
    blocks = _blocks(attrs, norm)
    C = sum(b.shape[1] for _, b in blocks)
    per_gauss = np.concatenate([b for _, b in blocks], axis=1)[layout["order"]]  # (N,C)
    H, W = layout["H"], layout["W"]
    img = np.zeros((H * W, C), np.uint8)
    img[:per_gauss.shape[0]] = per_gauss                 # remainder stays 0 (empty)
    img = img.reshape(H, W, C)
    meta = {
        "H": H, "W": W, "C": C, "sh_coeffs": attrs["sh"].shape[1],
        "layout_channels": [(n, b.shape[1]) for n, b in blocks],
        "norm": {k: [np.asarray(x[0]).tolist(), np.asarray(x[1]).tolist()]
                 for k, x in norm.items()},
    }
    return img, meta


def image_to_attrs(img, meta):
    """Inverse -> render-ready attrs (numpy), occupied cells only."""
    off, o = {}, 0
    for name, w in meta["layout_channels"]:
        off[name] = (o, o + w); o += w
    flat = img.reshape(-1, meta["C"])
    g = flat[flat[:, off["op"][0]] > 0]
    norm = {k: (np.array(x[0]), np.array(x[1])) for k, x in meta["norm"].items()}
    pos_codes = (g[:, off["pos_hi"][0]:off["pos_hi"][1]].astype(np.int64) << 8) | \
                g[:, off["pos_lo"][0]:off["pos_lo"][1]].astype(np.int64)
    means = _dequant(pos_codes, *norm["pos"])
    log_scales = _dequant(g[:, off["scale"][0]:off["scale"][1]].astype(np.int64), *norm["scale"])
    quats = _dequant(g[:, off["quat"][0]:off["quat"][1]].astype(np.int64), *norm["quat"])
    op = _dequant(g[:, off["op"][0]:off["op"][1]].astype(np.int64), *norm["op"])[:, 0]
    sh = _dequant(g[:, off["sh"][0]:off["sh"][1]].astype(np.int64), *norm["sh"]).reshape(-1, meta["sh_coeffs"], 3)
    return {
        "means": means.astype(np.float32), "scales": np.exp(log_scales).astype(np.float32),
        "quats": quats.astype(np.float32), "op": np.clip(op, 0, 1).astype(np.float32),
        "sh": sh.astype(np.float32),
    }
