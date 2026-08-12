#!/usr/bin/env bash
# Test-only diagnostic: compare the deterministic trend with the final DiT output.
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/test1/wzq/Weather/diffcast_new}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/simvp/bin/python}
DATA_PATH=${DATA_PATH:-/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5}
CKPT=${CKPT:-$REPO_ROOT/Exps_PL/simvp_temporal_residual_dit_sevir_sevir_date_simvp_temporal_residual_dit_joint_safe_ddp8_b16_20260806_r3/checkpoints/best_csi-epoch=209-step=97650-val_csi=0.31685.ckpt}
RESIDUAL_STATS=${RESIDUAL_STATS:-$REPO_ROOT/artifacts/calibration/simvp_residual_stats_train_5to20_new_full.json}
DEVICES=${DEVICES:-0}
BATCH_SIZE=${BATCH_SIZE:-4}
NUM_WORKERS=${NUM_WORKERS:-4}
SAMPLING_STEPS=${SAMPLING_STEPS:-20}
SEED=${SEED:-42}
TEST_SAVE_LIMIT=${TEST_SAVE_LIMIT:-0}
OUTPUT_DIR=${OUTPUT_DIR:-$REPO_ROOT/test_outputs/simvp_temporal_residual_dit_best209_regime_analysis}

cd "$REPO_ROOT"
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$DATA_PATH" ]] || { echo "Data not found: $DATA_PATH" >&2; exit 1; }
[[ -f "$CKPT" && "$CKPT" == *.ckpt ]] || { echo "CKPT must point to a Lightning .ckpt" >&2; exit 1; }
[[ -f "$RESIDUAL_STATS" ]] || { echo "Residual stats not found: $RESIDUAL_STATS" >&2; exit 1; }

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
  --num_workers "$NUM_WORKERS" \
  --devices "$DEVICES" \
  --precision bf16-mixed \
  --train_deterministic \
  --joint_training \
  --joint_warmup_epochs 5 \
  --probabilistic_sampling_steps "$SAMPLING_STEPS" \
  --probabilistic_params_json "{\"image_size\":128,\"patch_size\":4,\"hidden_size\":256,\"depth\":8,\"num_heads\":8,\"mlp_ratio\":4.0,\"high_frequency_channels\":48,\"gradient_checkpointing\":true,\"force_fp32_attention\":false,\"sdpa_backend\":\"efficient\",\"diffusion_steps\":1000,\"prediction_type\":\"v\",\"residual_stats_path\":\"${RESIDUAL_STATS}\",\"x0_clip\":5.0,\"x0_clip_quantile\":0.995,\"high_frequency_loss_weight\":0.10,\"intensity_loss_weight\":0.05,\"intensity_threshold\":0.40,\"intensity_temperature\":0.08}" \
  --seed "$SEED" \
  --test_regime_analysis \
  --test_save_limit "$TEST_SAVE_LIMIT" \
  --test_save_dir "$OUTPUT_DIR"
