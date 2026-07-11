#!/bin/bash
# Wait for the Garden static run to finish, then run the flame_steak GoP.
set -e
cd /work/pi_rsitaram_umass_edu/tungi/packuv/impl
source /modules/opt/linux-ubuntu24.04-x86_64/miniforge3/24.7.1/etc/profile.d/conda.sh
PENV=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/python
export PYTHONUNBUFFERED=1 PYTHONPATH=/work/pi_rsitaram_umass_edu/tungi/packuv/impl
export FFMPEG_BIN=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/ffmpeg
export CUDA_VISIBLE_DEVICES=0

echo "[wait] waiting for out/garden/rd.json ..."
while [ ! -f out/garden/rd.json ]; do sleep 30; done
echo "[wait] garden done; starting flame_steak GoP"

BASE=/work/pi_rsitaram_umass_edu/tungi/datasets/n3d/flame_steak_3dgs
$PENV scripts/run_dynamic.py \
  --base $BASE --out out/flame_steak --n_frames 10 --sh_degree 3 \
  --key_iters 15000 --trans_iters 3000 --test_name cam00.png \
  --init_ply $BASE/frame000000/sparse/0/points3D_total30.ply
