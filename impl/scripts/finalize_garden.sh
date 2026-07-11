#!/bin/bash
# Wait for Garden training to save model.pt, stop the (stale-code) training
# process before it runs its own rd_eval, then run RD with the current code.
cd /work/pi_rsitaram_umass_edu/tungi/packuv/impl
source /modules/opt/linux-ubuntu24.04-x86_64/miniforge3/24.7.1/etc/profile.d/conda.sh
PENV=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/python
export PYTHONPATH=/work/pi_rsitaram_umass_edu/tungi/packuv/impl
export FFMPEG_BIN=/work/pi_rsitaram_umass_edu/tungi/conda/envs/packuv/bin/ffmpeg
export CUDA_VISIBLE_DEVICES=0
DATA=/work/pi_rsitaram_umass_edu/tungi/datasets

echo "[finalize] waiting for out/garden/model.pt ..."
while [ ! -f out/garden/model.pt ]; do sleep 20; done
sleep 8
echo "[finalize] checkpoint present; stopping stale training proc 2147091"
kill 2147091 2>/dev/null
sleep 5
echo "[finalize] running RD eval (dense-sorted code)"
$PENV - <<PY
import json
from packuv.scene import load_scene
from packuv.eval import rd_eval
_, test, _, _ = load_scene("$DATA/garden/sparse/0", "$DATA/garden/images_4", test_every=8)
r = rd_eval("out/garden/model.pt", test, work_dir="out/garden/rd", compute_lpips=True)
r["bytes_per_gaussian"] = r["total_bytes"] / max(1, r["num_gaussians"])
json.dump(r, open("out/garden/rd.json", "w"), indent=2)
print("GARDEN RD:", json.dumps(r))
PY
echo "[finalize] done"
