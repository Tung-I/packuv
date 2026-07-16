"""Lossless codecs for the packed PackUV image.

Static: per-channel PNG of the (H,W) image. Dynamic GoP: per-channel FFV1 video
over time (shared layout => stable (H,W) across frames). A gzip'd JSON sidecar
carries shape + per-channel min/max for exact de-quantization.
"""
import gzip
import json
import os
import subprocess

import imageio.v2 as imageio
import numpy as np

FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")


def write_sidecar(meta, path):
    raw = gzip.compress(json.dumps(meta).encode())
    with open(path, "wb") as f:
        f.write(raw)
    return len(raw)


def read_sidecar(path):
    with open(path, "rb") as f:
        return json.loads(gzip.decompress(f.read()).decode())


# ---------- static: PNG ----------
def encode_png(img, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for c in range(img.shape[-1]):
        p = os.path.join(out_dir, f"c{c:03d}.png")
        imageio.imwrite(p, img[:, :, c])
        total += os.path.getsize(p)
    return total


def decode_png(out_dir, meta):
    img = np.zeros((meta["H"], meta["W"], meta["C"]), np.uint8)
    for c in range(meta["C"]):
        img[:, :, c] = imageio.imread(os.path.join(out_dir, f"c{c:03d}.png"))
    return img


# ---------- dynamic: FFV1 video over time ----------
def _ffv1_encode(frames, path):
    T, H, W = frames.shape
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
           "-s", f"{W}x{H}", "-framerate", "30", "-i", "-",
           "-c:v", "ffv1", "-level", "3", "-g", "1", path]
    p = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(),
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[:500])
    return os.path.getsize(path)


def _ffv1_decode(path, T, H, W):
    cmd = [FFMPEG, "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[:500])
    return np.frombuffer(p.stdout, np.uint8).reshape(T, H, W)


def encode_ffv1(seq, out_dir):
    """seq: (T,H,W,C) uint8. Per-channel FFV1 video. Returns bytes."""
    os.makedirs(out_dir, exist_ok=True)
    T, H, W, C = seq.shape
    total = 0
    for c in range(C):
        total += _ffv1_encode(np.ascontiguousarray(seq[:, :, :, c]),
                              os.path.join(out_dir, f"c{c:03d}.mkv"))
    return total


def decode_ffv1(out_dir, meta, T):
    H, W, C = meta["H"], meta["W"], meta["C"]
    seq = np.zeros((T, H, W, C), np.uint8)
    for c in range(C):
        seq[:, :, :, c] = _ffv1_decode(os.path.join(out_dir, f"c{c:03d}.mkv"), T, H, W)
    return seq


# ---- inter-frame lossless video codec (exploits temporal coherence) ----
def _video_encode(frames, path, codec="libx265", qp=None):
    """frames (T,H,W) uint8 -> inter-frame video. qp=None -> lossless
    (x265 lossless=1 / x264 qp0); qp=int -> lossy x265 at that QP."""
    T, H, W = frames.shape
    if qp is not None:
        cargs = ["-c:v", "libx265", "-x265-params",
                 f"qp={int(qp)}:log-level=none", "-preset", "medium"]
    elif codec == "libx265":
        cargs = ["-c:v", "libx265", "-x265-params", "lossless=1:log-level=none", "-preset", "medium"]
    else:
        cargs = ["-c:v", "libx264", "-qp", "0", "-preset", "medium"]
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
           "-s", f"{W}x{H}", "-framerate", "30", "-i", "-"] + cargs + [path]
    p = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(),
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[:500])
    return os.path.getsize(path)


def _video_decode(path, T, H, W):
    cmd = [FFMPEG, "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[:500])
    return np.frombuffer(p.stdout, np.uint8).reshape(T, H, W)


def encode_video(seq, out_dir, codec="libx265", qp_per_channel=None):
    """seq (T,H,W,C) uint8 -> per-channel inter-frame video. Returns bytes.
    qp_per_channel: optional list of per-channel QPs (None entry = lossless)."""
    os.makedirs(out_dir, exist_ok=True)
    T, H, W, C = seq.shape
    total = 0
    for c in range(C):
        qp = qp_per_channel[c] if qp_per_channel is not None else None
        total += _video_encode(np.ascontiguousarray(seq[:, :, :, c]),
                               os.path.join(out_dir, f"c{c:03d}.mkv"), codec,
                               qp=qp)
    return total


def decode_video(out_dir, meta, T):
    H, W, C = meta["H"], meta["W"], meta["C"]
    seq = np.zeros((T, H, W, C), np.uint8)
    for c in range(C):
        seq[:, :, :, c] = _video_decode(os.path.join(out_dir, f"c{c:03d}.mkv"), T, H, W)
    return seq
