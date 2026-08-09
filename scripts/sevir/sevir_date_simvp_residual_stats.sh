#!/usr/bin/env bash
# Calibrate residual normalization after native SimVP training and before DiT.
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/test1/wzq/Weather/diffcast_new}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/simvp/bin/python}
DATA_PATH=${DATA_PATH:-/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5}
CKPT=${CKPT:-}
DEVICES=${DEVICES:-0}
BATCH_SIZE=${BATCH_SIZE:-8}
NUM_WORKERS=${NUM_WORKERS:-4}
OUTPUT=${OUTPUT:-/test1/wzq/Weather/diffcast_new/artifacts/calibration/simvp_residual_stats_train_5to20_new_full.json}

[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN"; exit 1; }
[[ -f "$DATA_PATH" ]] || { echo "Data not found: $DATA_PATH"; exit 1; }
[[ -n "$CKPT" && -f "$CKPT" && "$CKPT" == *.ckpt ]] || {
  echo "Set CKPT=/path/to/native_simvp_lightning.ckpt"; exit 1;
}

IFS=',' read -r -a GPU_LIST <<< "$DEVICES"
WORLD_SIZE=${#GPU_LIST[@]}
cd "$REPO_ROOT"
if (( WORLD_SIZE == 1 )); then
  CUDA_VISIBLE_DEVICES="$DEVICES" exec "$PYTHON_BIN" tools/estimate_simvp_residual_stats.py \
    --checkpoint "$CKPT" --data "$DATA_PATH" --output "$OUTPUT" \
    --batch-size "$BATCH_SIZE" --num-workers "$NUM_WORKERS" --device cuda:0
else
  CUDA_VISIBLE_DEVICES="$DEVICES" exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$WORLD_SIZE" \
    tools/estimate_simvp_residual_stats.py \
    --checkpoint "$CKPT" --data "$DATA_PATH" --output "$OUTPUT" \
    --batch-size "$BATCH_SIZE" --num-workers "$NUM_WORKERS"
fi
