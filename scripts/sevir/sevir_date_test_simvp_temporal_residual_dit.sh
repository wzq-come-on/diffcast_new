#!/usr/bin/env bash
# Full report-test evaluation of a native SimVP + Temporal Residual DiT .ckpt.
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/test1/wzq/Weather/diffcast_new}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/simvp/bin/python}
DATA_PATH=${DATA_PATH:-/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5}
CKPT=${CKPT:-}
RESIDUAL_STATS=${RESIDUAL_STATS:-/test1/wzq/Weather/diffcast_new/artifacts/calibration/simvp_residual_stats_train_5to20_new_full.json}
DEVICES=${DEVICES:-0}
BATCH_SIZE=${BATCH_SIZE:-4}
NUM_WORKERS=${NUM_WORKERS:-4}
SEED=${SEED:-42}
TEST_SAVE_DIR=${TEST_SAVE_DIR:-/test1/wzq/Weather/diffcast_new/test_outputs/sevir_date_simvp_temporal_residual_dit_new_full}
TEST_SAVE_LIMIT=${TEST_SAVE_LIMIT:-16}

cd "$REPO_ROOT"
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN"; exit 1; }
[[ -f "$DATA_PATH" ]] || { echo "Data not found: $DATA_PATH"; exit 1; }
[[ -n "$CKPT" && -f "$CKPT" && "$CKPT" == *.ckpt ]] || { echo "Set CKPT=/path/to/Lightning_checkpoint.ckpt"; exit 1; }
[[ -f "$RESIDUAL_STATS" ]] || { echo "Residual stats not found: $RESIDUAL_STATS"; exit 1; }

exec "$PYTHON_BIN" train.py \
  --test \
  --resume "$CKPT" \
  --dataset sevir \
  --data_path "$DATA_PATH" \
  --backbone simvp \
  --probabilistic temporal_residual_dit \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size "$BATCH_SIZE" \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json "{\"image_size\":128,\"patch_size\":4,\"hidden_size\":256,\"depth\":8,\"num_heads\":8,\"mlp_ratio\":4.0,\"high_frequency_channels\":48,\"gradient_checkpointing\":true,\"diffusion_steps\":1000,\"prediction_type\":\"v\",\"residual_stats_path\":\"${RESIDUAL_STATS}\",\"x0_clip\":5.0,\"x0_clip_quantile\":0.995,\"high_frequency_loss_weight\":0.10,\"intensity_loss_weight\":0.05,\"intensity_threshold\":0.40,\"intensity_temperature\":0.08}" \
  --num_workers "$NUM_WORKERS" \
  --devices "$DEVICES" \
  --precision bf16-mixed \
  --seed "$SEED" \
  --test_save_limit "$TEST_SAVE_LIMIT" \
  --test_save_dir "$TEST_SAVE_DIR"
