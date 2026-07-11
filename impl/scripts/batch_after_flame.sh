#!/bin/bash
# After flame_steak GoP=60 finishes, train coffee_martini GoP=60 (and more as ready).
cd /work/pi_rsitaram_umass_edu/tungi/packuv/impl
source /modules/opt/linux-ubuntu24.04-x86_64/miniforge3/24.7.1/etc/profile.d/conda.sh
PENV=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/python
export PYTHONPATH=/work/pi_rsitaram_umass_edu/tungi/packuv/impl
export FFMPEG_BIN=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/ffmpeg
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
DATA=/work/pi_rsitaram_umass_edu/tungi/datasets/n3d

echo "[batch] waiting for flame_steak GoP=60 to finish..."
while [ ! -f out/flame_steak_gop60/rd.json ]; do sleep 60; done
echo "[batch] flame_steak done."

echo "[batch] waiting for coffee_martini preprocess..."
while ! grep -q 'preprocess complete' out/prep_coffee.log 2>/dev/null; do sleep 30; done
echo "[batch] coffee preprocess done; training GoP=60"
$PENV scripts/run_scene.py --base $DATA/coffee_martini_3dgs --out out/coffee_martini_gop60 \
  --n_frames 60 --test_name cam00.png
echo "[batch] coffee_martini done."
