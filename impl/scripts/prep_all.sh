#!/bin/bash
# CPU pipeline: COLMAP frame0 + extract 60 frames for the 4 scenes lacking colmap_0.
cd /work/pi_rsitaram_umass_edu/tungi/packuv/impl
source /modules/opt/linux-ubuntu24.04-x86_64/miniforge3/24.7.1/etc/profile.d/conda.sh
PENV=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/python
export PYTHONPATH=/work/pi_rsitaram_umass_edu/tungi/packuv/impl
export FFMPEG_BIN=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/ffmpeg
DATA=/work/pi_rsitaram_umass_edu/tungi/datasets/n3d

for s in sear_steak cut_roasted_beef flame_salmon_1 cook_spinach; do
  echo "===== PREP $s ====="
  if [ ! -f "$DATA/$s/colmap_0/sparse/0/cameras.bin" ]; then
    bash scripts/colmap_frame0.sh $DATA/$s
  fi
  if [ -f "$DATA/$s/colmap_0/sparse/0/cameras.bin" ]; then
    $PENV scripts/preprocess_n3d.py --scene $DATA/$s --out $DATA/${s}_3dgs --n_frames 60
    echo "$s READY" >> out/prep_all_status.txt
  else
    echo "$s COLMAP_FAILED" >> out/prep_all_status.txt
  fi
done
echo "prep_all complete"
