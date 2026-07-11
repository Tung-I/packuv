#!/bin/bash
# Build colmap_0/sparse/0 for an N3DV scene via standard SfM on frame-0 views.
# CPU SIFT (no GPU contention). PINHOLE model at 1352x1014 (matches flame_steak).
set -e
SCENE=$1                         # raw scene dir with cam*.mp4
COLMAP=/work/pi_rsitaram_umass_edu/tungi/conda/envs/4dgs/bin/colmap
FF=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/ffmpeg
W=1352; H=1014
work=$SCENE/colmap_0
inp=$work/input
mkdir -p $inp $work/sparse
rm -f $work/database.db

echo "[colmap $(basename $SCENE)] extracting + resizing frame0 of each camera"
for mp4 in $SCENE/*.mp4; do
  name=$(basename $mp4 .mp4)
  $FF -y -loglevel error -i $mp4 -frames:v 1 -vf "scale=$W:$H" $inp/$name.png
done

echo "[colmap] feature_extractor (CPU)"
$COLMAP feature_extractor --database_path $work/database.db --image_path $inp \
  --ImageReader.camera_model PINHOLE --ImageReader.single_camera 0 \
  --SiftExtraction.use_gpu 0 --SiftExtraction.max_image_size 2000
echo "[colmap] exhaustive_matcher (CPU)"
$COLMAP exhaustive_matcher --database_path $work/database.db --SiftMatching.use_gpu 0
echo "[colmap] mapper"
$COLMAP mapper --database_path $work/database.db --image_path $inp \
  --output_path $work/sparse --Mapper.ba_global_function_tolerance=0.000001
# mapper writes sparse/0
if [ -d "$work/sparse/0" ]; then
  cp $inp/../input/*.png 2>/dev/null || true
  # provide points3D.ply for init
  $COLMAP model_converter --input_path $work/sparse/0 --output_path $work/sparse/0/points3D.ply --output_type PLY 2>/dev/null || true
  echo "[colmap $(basename $SCENE)] DONE: $(ls $work/sparse/0)"
else
  echo "[colmap $(basename $SCENE)] FAILED: no sparse/0"
fi
