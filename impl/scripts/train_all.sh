#!/bin/bash
# GPU pipeline: after flame_steak GoP=60, train each N3DV scene at GoP=60 sequentially
# (as its preprocessed _3dgs dir becomes ready).
cd /work/pi_rsitaram_umass_edu/tungi/packuv/impl
source /modules/opt/linux-ubuntu24.04-x86_64/miniforge3/24.7.1/etc/profile.d/conda.sh
PENV=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/python
export PYTHONPATH=/work/pi_rsitaram_umass_edu/tungi/packuv/impl
export FFMPEG_BIN=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/ffmpeg
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
DATA=/work/pi_rsitaram_umass_edu/tungi/datasets/n3d

echo "[train_all] waiting for flame_steak GoP=60..."
while [ ! -f out/flame_steak_gop60/rd.json ]; do sleep 60; done
echo "[train_all] flame_steak done."

for s in coffee_martini sear_steak cut_roasted_beef flame_salmon_1 cook_spinach; do
  echo "[train_all] ===== $s ====="
  # wait until preprocessing produced all 60 frames
  n=0
  while [ ! -d "$DATA/${s}_3dgs/frame000059/images" ]; do
    sleep 60; n=$((n+1)); [ $n -gt 120 ] && { echo "[train_all] $s prep timeout, skipping"; break; }
  done
  [ -d "$DATA/${s}_3dgs/frame000059/images" ] || continue
  $PENV scripts/run_scene.py --base $DATA/${s}_3dgs --out out/${s}_gop60 \
    --n_frames 60 --test_name cam00.png
  echo "[train_all] $s done."
done
echo "[train_all] ALL SCENES COMPLETE"
