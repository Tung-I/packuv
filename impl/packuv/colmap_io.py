"""Minimal COLMAP binary model reader (cameras/images/points3D).

Trimmed from the canonical 3DGS `read_write_model.py`. Only supports the
pinhole-family camera models we need (SIMPLE_PINHOLE, PINHOLE); both of our
datasets (MipNeRF360 Garden, N3DV flame_steak) ship undistorted COLMAP models.
"""
import collections
import struct

import numpy as np

CameraModel = collections.namedtuple("CameraModel", ["model_id", "model_name", "num_params"])
Camera = collections.namedtuple("Camera", ["id", "model", "width", "height", "params"])
BaseImage = collections.namedtuple("Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])
Point3D = collections.namedtuple("Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2D_idxs"])

CAMERA_MODELS = {
    0: CameraModel(0, "SIMPLE_PINHOLE", 3),
    1: CameraModel(1, "PINHOLE", 4),
    2: CameraModel(2, "SIMPLE_RADIAL", 4),
    3: CameraModel(3, "RADIAL", 5),
    4: CameraModel(4, "OPENCV", 8),
    5: CameraModel(5, "OPENCV_FISHEYE", 8),
    6: CameraModel(6, "FULL_OPENCV", 12),
    7: CameraModel(7, "FOV", 5),
    8: CameraModel(8, "SIMPLE_RADIAL_FISHEYE", 4),
    9: CameraModel(9, "RADIAL_FISHEYE", 5),
    10: CameraModel(10, "THIN_PRISM_FISHEYE", 12),
}
CAMERA_MODEL_IDS = {m.model_id: m for m in CAMERA_MODELS.values()}


def _read(fid, num_bytes, fmt, endian="<"):
    data = fid.read(num_bytes)
    return struct.unpack(endian + fmt, data)


def qvec2rotmat(qvec):
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ])


def read_cameras_binary(path):
    cameras = {}
    with open(path, "rb") as fid:
        num = _read(fid, 8, "Q")[0]
        for _ in range(num):
            cam_id, model_id, width, height = _read(fid, 24, "iiQQ")
            model = CAMERA_MODEL_IDS[model_id]
            params = _read(fid, 8 * model.num_params, "d" * model.num_params)
            cameras[cam_id] = Camera(cam_id, model.model_name, width, height, np.array(params))
    return cameras


def read_images_binary(path):
    images = {}
    with open(path, "rb") as fid:
        num = _read(fid, 8, "Q")[0]
        for _ in range(num):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = _read(fid, 64, "idddddddi")
            qvec = np.array([qw, qx, qy, qz])
            tvec = np.array([tx, ty, tz])
            name = ""
            ch = _read(fid, 1, "c")[0]
            while ch != b"\x00":
                name += ch.decode("latin-1")
                ch = _read(fid, 1, "c")[0]
            n2d = _read(fid, 8, "Q")[0]
            xy_id = _read(fid, 24 * n2d, "ddq" * n2d)
            xys = np.column_stack([np.array(xy_id[0::3]), np.array(xy_id[1::3])])
            pids = np.array(xy_id[2::3])
            images[img_id] = BaseImage(img_id, qvec, tvec, cam_id, name, xys, pids)
    return images


def read_points3d_binary(path):
    xyz, rgb = [], []
    with open(path, "rb") as fid:
        num = _read(fid, 8, "Q")[0]
        for _ in range(num):
            _pid = _read(fid, 8, "Q")[0]
            x, y, z, r, g, b, _err = _read(fid, 35, "dddBBBd")
            ntrk = _read(fid, 8, "Q")[0]
            fid.read(8 * ntrk)  # skip track
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    return np.array(xyz, dtype=np.float64), np.array(rgb, dtype=np.uint8)
