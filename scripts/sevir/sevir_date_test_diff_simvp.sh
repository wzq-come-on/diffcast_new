#!/usr/bin/env bash
# Full report-test evaluation for DiffCast-SimVP Lightning checkpoints.
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/test1/wzq/Weather/diffcast_new}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/simvp/bin/python}
DATA_PATH=${DATA_PATH:-/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5}
CKPT=${CKPT:-}
DEVICES=${DEVICES:-0}
BATCH_SIZE=${BATCH_SIZE:-4}
NUM_WORKERS=${NUM_WORKERS:-8}
SEED=${SEED:-0}
TEST_SAVE_DIR=${TEST_SAVE_DIR:-/test1/wzq/Weather/diffcast_new/test_outputs/sevir_date_diff_simvp_new_full}
TEST_SAVE_LIMIT=${TEST_SAVE_LIMIT:-16}
SAMPLING_STEPS=${SAMPLING_STEPS:-250}

cd "$REPO_ROOT"
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN"; exit 1; }
[[ -f "$DATA_PATH" ]] || { echo "Data not found: $DATA_PATH"; exit 1; }
[[ -n "$CKPT" && -f "$CKPT" && "$CKPT" == *.ckpt ]] || {
  echo "Set CKPT=/path/to/Lightning_checkpoint.ckpt"; exit 1;
}

exec "$PYTHON_BIN" train.py \
  --test \
  --resume "$CKPT" \
  --dataset sevir \
  --data_path "$DATA_PATH" \
  --backbone simvp \
  --use_diff \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size "$BATCH_SIZE" \
  --timesteps 1000 \
  --sampling_timesteps "$SAMPLING_STEPS" \
  --loss_alpha 0.5 \
  --num_workers "$NUM_WORKERS" \
  --devices "$DEVICES" \
  --precision 32 \
  --seed "$SEED" \
  --test_save_limit "$TEST_SAVE_LIMIT" \
  --test_save_dir "$TEST_SAVE_DIR"
