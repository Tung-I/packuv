"""Scene loading: COLMAP cameras/images/points -> unified camera list + init points.

Handles both layouts:
  - MipNeRF360 Garden: sparse/0 at full res, images in images_{factor}.
  - N3DV flame_steak (3dgs per-frame): sparse/0, images in images/ (already ~1.6K).

Camera intrinsics are rescaled by the actual image/COLMAP resolution ratio, so the
`factor` only selects which image folder to read.
"""
import os
from dataclasses import dataclass

import imageio.v2 as imageio
import numpy as np
import torch

from .colmap_io import (
    qvec2rotmat,
    read_cameras_binary,
    read_images_binary,
    read_points3d_binary,
)


@dataclass
class Camera:
    name: str
    K: torch.Tensor       # (3,3) float
    viewmat: torch.Tensor  # (4,4) world-to-camera
    width: int
    height: int
    image_path: str

    def load_image(self):
        img = imageio.imread(self.image_path)[..., :3]
        return torch.from_numpy(np.ascontiguousarray(img)).float() / 255.0  # (H,W,3) in [0,1]


def load_scene(colmap_dir, images_dir, factor=1, test_every=None, test_names=None):
    """Return (train_cams, test_cams, points_xyz, points_rgb).

    test_every: hold out every Nth camera (MipNeRF360 convention, test_every=8).
    test_names: explicit set of image basenames to hold out (N3DV convention: {'cam00.png'}).
    """
    cams_intr = read_cameras_binary(os.path.join(colmap_dir, "cameras.bin"))
    imgs_extr = read_images_binary(os.path.join(colmap_dir, "images.bin"))
    pts_xyz, pts_rgb = read_points3d_binary(os.path.join(colmap_dir, "points3D.bin"))

    cams = []
    for img in sorted(imgs_extr.values(), key=lambda x: x.name):
        cam = cams_intr[img.camera_id]
        image_path = os.path.join(images_dir, os.path.basename(img.name))
        if not os.path.exists(image_path):
            raise FileNotFoundError(image_path)
        # actual image size (folder may be pre-downsampled)
        H, W = imageio.imread(image_path).shape[:2]
        sx, sy = W / cam.width, H / cam.height

        if cam.model in ("SIMPLE_PINHOLE",):
            f, cx, cy = cam.params[0], cam.params[1], cam.params[2]
            fx = fy = f
        elif cam.model in ("PINHOLE",):
            fx, fy, cx, cy = cam.params[:4]
        else:
            raise ValueError(f"Unsupported (distorted) camera model {cam.model}; undistort first.")
        K = torch.tensor([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]], dtype=torch.float32)

        R = qvec2rotmat(img.qvec)
        t = img.tvec
        viewmat = torch.eye(4, dtype=torch.float32)
        viewmat[:3, :3] = torch.from_numpy(R).float()
        viewmat[:3, 3] = torch.from_numpy(t).float()
        cams.append(Camera(os.path.basename(img.name), K, viewmat, W, H, image_path))

    # train/test split
    train, test = [], []
    for i, c in enumerate(cams):
        is_test = False
        if test_names is not None and c.name in test_names:
            is_test = True
        elif test_every is not None and (i % test_every == 0):
            is_test = True
        (test if is_test else train).append(c)
    if not test:  # ensure at least something to eval
        test = train[:1]

    return train, test, pts_xyz.astype(np.float32), pts_rgb.astype(np.float32) / 255.0


def load_ply_points(path):
    """Load an xyz+rgb point cloud (COLMAP/3DGS .ply). Returns (xyz f32, rgb f32 in [0,1])."""
    from plyfile import PlyData
    v = PlyData.read(path)["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    if "red" in v.dtype.names:
        rgb = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.float32) / 255.0
    else:
        rgb = np.full_like(xyz, 0.5)
    return xyz, rgb
