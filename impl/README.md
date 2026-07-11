# PackUV — from-scratch reproduction (core)

Fresh implementation of **PackUV: Packed Gaussian UV Maps for 4D Volumetric Video**
(the official repo ships only the project webpage; no code is released). This is the
**core** variant: it validates the central PackUV claim — pack all Gaussian attributes
into a structured 2D UV atlas and store the scene with a standard lossless codec (PNG /
FFV1) at no extra quality cost — and measures rate–distortion (RD) on a static scene
(MipNeRF360 Garden) and a dynamic GoP (N3DV flame_steak, frames 0–9).

## Pipeline

1. **Fit** Gaussians with gsplat rasterization + gsplat `DefaultStrategy` densification
   (`packuv/train.py`). Trained in full precision (see note on LPO below).
2. **Pack** to a UV atlas (`packuv/pack.py`): each Gaussian center is spherically
   projected (UVGS eq. 1) to a discrete `(u,v)` cell so neighbouring pixels hold
   neighbouring 3D directions; same-cell Gaussians stack in K opacity-sorted layers.
   Positions are stored explicitly at 16-bit (hi/lo 8-bit split), all other attributes
   at 8-bit; occupancy rides on the opacity channel; the atlas is cropped to the occupied
   bbox (lossless, since positions are explicit). Per-channel min/max → gzip'd JSON sidecar.
3. **Encode** losslessly (`packuv/codec.py`): static → per-channel PNG; dynamic GoP →
   per-channel FFV1 video with a **shared** layout + global normalization across frames.
4. **Decode → render → metrics** (`packuv/eval.py`, `packuv/dynamic.py`): PSNR/SSIM/LPIPS
   of the decoded model vs. held-out views, plus encoded size (incl. sidecar).

## Run

```bash
source $MODULES/miniforge3/.../conda.sh
export PYTHONPATH=$PWD FFMPEG_BIN=$WORK/conda/envs/packuv/bin/ffmpeg
PY=$WORK/conda/envs/packuv/bin/python

# Static: Garden
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_static.py \
  --colmap $DATA/garden/sparse/0 --images $DATA/garden/images_4 \
  --out out/garden --sh_degree 3 --iters 30000 --refine_stop 15000 --test_every 8

# Dynamic: flame_steak GoP=10
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_dynamic.py \
  --base $DATA/n3d/flame_steak_3dgs --out out/flame_steak --n_frames 10 --sh_degree 3 \
  --key_iters 15000 --trans_iters 3000 \
  --init_ply $DATA/n3d/flame_steak_3dgs/frame000000/sparse/0/points3D_total30.ply
```

Results land in `out/<scene>/rd.json`.

## Deviations from the paper (core scope)

- **No LPO during training.** The paper does low-precision optimization; a naive
  per-iteration fake-quant destabilized densification here, and the paper's own ablation
  shows LPO is not a quality driver ("No LPO 27.52 vs Ours 27.41"). We train full precision
  and quantize at pack time; the RD number reflects the 8-bit decoded model.
- **Uniform K-layer atlas, no pyramid/quadtree packing yet.** The paper's progressive
  pyramid + quadtree (88.5% packing efficiency) is a storage optimization; the ablation
  ("No Atlas 27.43 vs Ours 27.41") shows it is quality-neutral. Added next.
- **No RAFT optical-flow Gaussian labeling / gradient freezing.** flame_steak is largely
  static with a small dynamic region; transition frames use warm-start init (the paper's
  documented fallback: "even when flow-masking is disabled ... keyframing remains stable").
- FFV1 is intra-only, so per-frame lossless size ≈ the paper's per-frame storage.
