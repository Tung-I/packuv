#!/bin/bash
cd /work/pi_rsitaram_umass_edu/tungi/packuv/impl
source /modules/opt/linux-ubuntu24.04-x86_64/miniforge3/24.7.1/etc/profile.d/conda.sh
PENV=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/python
export PYTHONPATH=/work/pi_rsitaram_umass_edu/tungi/packuv/impl
export FFMPEG_BIN=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/ffmpeg
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
echo "[reeval] waiting for train_all to complete..."
while ! grep -q 'ALL SCENES COMPLETE' out/train_all.log 2>/dev/null; do sleep 120; done
echo "[reeval] training done; re-evaluating all scenes with fixed pruning"
$PENV scripts/reeval_all.py
echo "[reeval] DONE"
