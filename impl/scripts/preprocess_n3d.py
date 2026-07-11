"""Build per-frame N3DV data (frame000000../images + shared sparse/0) from raw mp4s.

N3DV cameras are static and the flame_steak reference showed the '3dgs' frames are
exactly the mp4 frames resized 2704x2028 -> 1352x1014 (INTER_AREA), no undistortion.
So: extract N frames per camera, resize to the colmap_0 undistorted resolution, and
reuse colmap_0/sparse/0 (shared poses + dense init) for every frame.
"""
import argparse, glob, os, subprocess, sys
import cv2, imageio.v2 as imageio, numpy as np

sys.path.insert(0, "/work/pi_rsitaram_umass_edu/tungi/packuv/impl")
from packuv.colmap_io import read_cameras_binary

FF = os.environ.get("FFMPEG_BIN", "ffmpeg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="raw scene dir with cam*.mp4 + colmap_0/")
    ap.add_argument("--out", required=True, help="output dir (frameNNNNNN/...)")
    ap.add_argument("--n_frames", type=int, default=60)
    args = ap.parse_args()

    sparse = os.path.join(args.scene, "colmap_0", "sparse", "0")
    assert os.path.isdir(sparse), f"need undistorted colmap at {sparse}"
    cam = list(read_cameras_binary(os.path.join(sparse, "cameras.bin")).values())[0]
    W, H = cam.width, cam.height
    mp4s = sorted(glob.glob(os.path.join(args.scene, "*.mp4")))
    print(f"{os.path.basename(args.scene)}: {len(mp4s)} cams -> {W}x{H}, {args.n_frames} frames", flush=True)

    for t in range(args.n_frames):
        os.makedirs(os.path.join(args.out, f"frame{t:06d}", "images"), exist_ok=True)
        sp = os.path.join(args.out, f"frame{t:06d}", "sparse", "0")
        os.makedirs(os.path.dirname(sp), exist_ok=True)
        if not os.path.exists(sp):
            os.symlink(os.path.abspath(sparse), sp)

    for mp4 in mp4s:
        name = os.path.splitext(os.path.basename(mp4))[0]  # cam00
        tmp = f"/tmp/n3dext_{name}"; os.makedirs(tmp, exist_ok=True)
        subprocess.run([FF, "-y", "-loglevel", "error", "-i", mp4, "-frames:v",
                        str(args.n_frames), os.path.join(tmp, "%06d.png")], check=True)
        for t in range(args.n_frames):
            raw = imageio.imread(os.path.join(tmp, f"{t+1:06d}.png"))[..., :3]
            if raw.shape[:2] != (H, W):
                raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
            imageio.imwrite(os.path.join(args.out, f"frame{t:06d}", "images", f"{name}.png"), raw)
        subprocess.run(["rm", "-rf", tmp])
        print(f"  {name} done", flush=True)
    print("preprocess complete", flush=True)


if __name__ == "__main__":
    main()
