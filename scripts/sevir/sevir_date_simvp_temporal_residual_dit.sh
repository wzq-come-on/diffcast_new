#!/usr/bin/env bash
# Joint training: native SimVP + Temporal Residual DiT on full new SEVIR data.
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/test1/wzq/Weather/diffcast_new}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/simvp/bin/python}
DATA_PATH=${DATA_PATH:-/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5}
DETERMINISTIC_CKPT=${DETERMINISTIC_CKPT:-/test1/wzq/Weather/diffcast_new/artifacts/pretrained/simvp_bilinear_v10_baseline_best.ckpt}
RESIDUAL_STATS=${RESIDUAL_STATS:-/test1/wzq/Weather/diffcast_new/artifacts/calibration/simvp_residual_stats_train_5to20_new_full.json}
DEVICES=${DEVICES:-0}
BATCH_SIZE=${BATCH_SIZE:-16}
MAX_STEPS=${MAX_STEPS:-100000}
NUM_WORKERS=${NUM_WORKERS:-4}
SEED=${SEED:-42}
EXP_NOTE=${EXP_NOTE:-sevir_date_simvp_temporal_residual_dit_joint_safe_new_full}
RESUME=${RESUME:-}
JOINT_WARMUP_EPOCHS=${JOINT_WARMUP_EPOCHS:-5}
SDPA_BACKEND=${SDPA_BACKEND:-efficient}
FORCE_FP32_ATTENTION=${FORCE_FP32_ATTENTION:-false}
LAST_GOOD_INTERVAL=${LAST_GOOD_INTERVAL:-500}
CHECK_VAL_EVERY_N_EPOCH=${CHECK_VAL_EVERY_N_EPOCH:-5}
# The first warm-up epochs intentionally detach SimVP, so DDP must tolerate
# its temporarily unused parameters.  All parameters participate after the
# warm-up and the optimizer/scheduler state remains continuous.
DDP_STRATEGY=${DDP_STRATEGY:-ddp_find_unused_parameters_true}

cd "$REPO_ROOT"
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN"; exit 1; }
[[ -f "$DATA_PATH" ]] || { echo "Data not found: $DATA_PATH"; exit 1; }
[[ -f "$RESIDUAL_STATS" ]] || { echo "Residual stats not found: $RESIDUAL_STATS"; exit 1; }
RESUME_ARGS=()
DETERMINISTIC_ARGS=()
if [[ -n "$RESUME" ]]; then
  [[ -f "$RESUME" && "$RESUME" == *.ckpt ]] || { echo "RESUME must point to a Lightning .ckpt"; exit 1; }
  RESUME_ARGS=(--resume "$RESUME")
else
  [[ -n "$DETERMINISTIC_CKPT" && -f "$DETERMINISTIC_CKPT" && "$DETERMINISTIC_CKPT" == *.ckpt ]] || {
    echo "Set DETERMINISTIC_CKPT=/path/to/native_simvp_lightning.ckpt"; exit 1;
  }
  DETERMINISTIC_ARGS=(--deterministic_checkpoint "$DETERMINISTIC_CKPT")
fi

exec "$PYTHON_BIN" train.py \
  --dataset sevir \
  --data_path "$DATA_PATH" \
  --backbone simvp \
  --probabilistic temporal_residual_dit \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size "$BATCH_SIZE" \
  --max_steps "$MAX_STEPS" \
  --train_deterministic \
  --joint_training \
  --joint_warmup_epochs "$JOINT_WARMUP_EPOCHS" \
  --lr 3e-4 \
  --deterministic_lr 1e-5 \
  --probabilistic_lr 3e-4 \
  --min_lr 1e-5 \
  --scheduler cosine \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json "{\"image_size\":128,\"patch_size\":4,\"hidden_size\":256,\"depth\":8,\"num_heads\":8,\"mlp_ratio\":4.0,\"high_frequency_channels\":48,\"gradient_checkpointing\":true,\"force_fp32_attention\":${FORCE_FP32_ATTENTION},\"sdpa_backend\":\"${SDPA_BACKEND}\",\"diffusion_steps\":1000,\"prediction_type\":\"v\",\"residual_stats_path\":\"${RESIDUAL_STATS}\",\"x0_clip\":5.0,\"x0_clip_quantile\":0.995,\"high_frequency_loss_weight\":0.10,\"intensity_loss_weight\":0.05,\"intensity_threshold\":0.40,\"intensity_temperature\":0.08}" \
  "${DETERMINISTIC_ARGS[@]}" \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --save_top_k 10 \
  --check_val_every_n_epoch "$CHECK_VAL_EVERY_N_EPOCH" \
  --enable_stability_guard \
  --last_good_interval "$LAST_GOOD_INTERVAL" \
  --max_grad_norm 1.0 \
  --num_workers "$NUM_WORKERS" \
  --devices "$DEVICES" \
  --strategy "$DDP_STRATEGY" \
  --precision bf16-mixed \
  --seed "$SEED" \
  --exp_note "$EXP_NOTE" \
  "${RESUME_ARGS[@]}"
