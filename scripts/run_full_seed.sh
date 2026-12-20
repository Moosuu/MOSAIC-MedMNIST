#!/usr/bin/env bash
# Full reproduction run: 18 datasets x 50 rounds on the official 224/64 archives.
#
#   bash scripts/run_full_seed.sh 456                # use CUDA_VISIBLE_DEVICES to pick the GPU
#   CUDA_VISIBLE_DEVICES=2 bash scripts/run_full_seed.sh 456
#
# Environment overrides:
#   DATA_ROOT (default ../data_official)
#   WEIGHTS   (default ../weights/vit_base_patch16_224_in21k.safetensors)
#   OUT_ROOT  (default ../runs)
set -euo pipefail

SEED="${1:-456}"
ROUNDS="${ROUNDS:-50}"
DATA_ROOT="${DATA_ROOT:-../data_official}"
WEIGHTS="${WEIGHTS:-../weights/vit_base_patch16_224_in21k.safetensors}"
OUT_ROOT="${OUT_ROOT:-../runs}"

cd "$(dirname "$0")/.."

if [[ ! -f "$WEIGHTS" ]]; then
  echo "weights not found: $WEIGHTS" >&2
  exit 1
fi
if [[ ! -d "$DATA_ROOT" ]]; then
  echo "data not found: $DATA_ROOT -- run tools/extract_official.py first" >&2
  exit 1
fi

echo "starting full MOSAIC run: seed=$SEED rounds=$ROUNDS device=${CUDA_VISIBLE_DEVICES:-default}"
python train.py --technique mosaic --dataset_group all --rounds "$ROUNDS" --seed "$SEED" \
  --amp --batch_size 32 --batch_size_3d 8 --log_every 500 \
  --data_root "$DATA_ROOT" --pretrained "$WEIGHTS" \
  --out_dir "$OUT_ROOT/full_seed$SEED"
