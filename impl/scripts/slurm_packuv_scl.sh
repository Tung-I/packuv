#!/bin/bash
#SBATCH --job-name=puv-scl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --output=/work/pi_rsitaram_umass_edu/tungi/lctvgs/results/puv_scl_%j.log
#SBATCH --error=/work/pi_rsitaram_umass_edu/tungi/lctvgs/results/puv_scl_%j.log
#
# PackUV-SCL fine-tune + authoritative rd_eval_gop for one (SCENE, GOP_DIR, QP).
# Submit: sbatch --export=ALL,SCENE=<>,GOP_DIR=out/<>,QP=<> slurm_packuv_scl.sh
set -uo pipefail
: "${SCENE:?}"; : "${GOP_DIR:?}"; : "${QP:?}"
W=/work/pi_rsitaram_umass_edu/tungi
cd "$W/packuv/impl"
export PYTHONPATH=$PWD FFMPEG_BIN=$W/conda/envs/packuv/bin/ffmpeg
PY=$W/conda/envs/packuv/bin/python
OUT="out/${SCENE}_scl_qp${QP}"
echo "=== PackUV-SCL $SCENE qp$QP ($(date)) ==="
$PY scripts/scl_finetune.py --scene "$SCENE" --gop-dir "$GOP_DIR" \
  --frames 30 --qp "$QP" --sh-trunc 1 --steps 2000 --refresh-k 25 --eval-every 1000 \
  --out-dir "$OUT"
echo "=== authoritative eval ==="
$PY - <<PYEOF
import json
from packuv.dynamic import rd_eval_gop
DATA="$W/datasets/n3d/${SCENE}_3dgs"; frames=list(range(30)); qp=$QP
ck=[f"$OUT/f{t:03d}.pt" for t in frames]
r=rd_eval_gop(DATA,frames,ck,"$OUT/eval_real",sh_trunc=1,codec="libx265",compute_lpips=True,lossy_qp=qp)
print(f"PACKUV_SCL_${SCENE}_QP{qp} PSNR {r['psnr']:.3f} MB {r['MB_per_frame']:.4f} SSIM {r['ssim']:.4f} LPIPS {r['lpips']:.4f}")
json.dump({k:r[k] for k in ['psnr','ssim','lpips','MB_per_frame']},open("$OUT/authoritative.json","w"),indent=2)
PYEOF
echo "=== DONE $SCENE qp$QP ==="
