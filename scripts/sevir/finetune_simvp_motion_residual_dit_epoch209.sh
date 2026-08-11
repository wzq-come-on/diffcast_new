#!/usr/bin/env bash
# Adapter-only Motion AdaLN fine-tuning from the best SimVP Temporal-DiT checkpoint.
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/test1/wzq/Weather/diffcast_new}
# Match the environment that produced the epoch-209 Lightning checkpoint.
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/simvp/bin/python}
DATA_PATH=${DATA_PATH:-/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5}
INITIAL_CHECKPOINT=${INITIAL_CHECKPOINT:-$REPO_ROOT/Exps_PL/simvp_temporal_residual_dit_sevir_sevir_date_simvp_temporal_residual_dit_joint_safe_ddp8_b16_20260806_r3/checkpoints/best_csi-epoch=209-step=97650-val_csi=0.31685.ckpt}
RESIDUAL_STATS=${RESIDUAL_STATS:-$REPO_ROOT/artifacts/calibration/simvp_residual_stats_train_5to20_new_full.json}
DEVICES=${DEVICES:-1,2,3}
BATCH_SIZE=${BATCH_SIZE:-16}
MAX_STEPS=${MAX_STEPS:-3000}
NUM_WORKERS=${NUM_WORKERS:-4}
DATA_FRACTION=${DATA_FRACTION:-1.0}
SEED=${SEED:-42}
LEARNING_RATE=${LEARNING_RATE:-1e-4}
CHECK_VAL_EVERY_N_EPOCH=${CHECK_VAL_EVERY_N_EPOCH:-1}
VAL_MODE=${VAL_MODE:-sample}
MONITOR=${MONITOR:-val_csi}
MONITOR_MODE=${MONITOR_MODE:-max}
RUN_STAMP=${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}
EXP_NOTE=${EXP_NOTE:-sevir_date_simvp_motion_adaln_epoch209_adapter_ddp3_b16_seed42_$RUN_STAMP}
LOG_PATH=${LOG_PATH:-$REPO_ROOT/artifacts/runs/$EXP_NOTE.log}

cd "$REPO_ROOT"
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN"; exit 1; }
[[ -f "$DATA_PATH" ]] || { echo "Data not found: $DATA_PATH"; exit 1; }
[[ -f "$INITIAL_CHECKPOINT" ]] || { echo "Checkpoint not found: $INITIAL_CHECKPOINT"; exit 1; }
[[ -f "$RESIDUAL_STATS" ]] || { echo "Residual stats not found: $RESIDUAL_STATS"; exit 1; }
mkdir -p "$(dirname "$LOG_PATH")"

exec "$PYTHON_BIN" train.py \
  --dataset sevir \
  --data_path "$DATA_PATH" \
  --data_fraction "$DATA_FRACTION" \
  --backbone simvp \
  --probabilistic motion_residual_dit \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size "$BATCH_SIZE" \
  --max_steps "$MAX_STEPS" \
  --lr "$LEARNING_RATE" \
  --probabilistic_lr "$LEARNING_RATE" \
  --min_lr 1e-6 \
  --scheduler cosine \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json "{\"image_size\":128,\"patch_size\":4,\"hidden_size\":256,\"depth\":8,\"num_heads\":8,\"mlp_ratio\":4.0,\"high_frequency_channels\":48,\"gradient_checkpointing\":true,\"force_fp32_attention\":false,\"sdpa_backend\":\"efficient\",\"diffusion_steps\":1000,\"prediction_type\":\"v\",\"residual_stats_path\":\"$RESIDUAL_STATS\",\"x0_clip\":5.0,\"x0_clip_quantile\":0.995,\"high_frequency_loss_weight\":0.10,\"intensity_loss_weight\":0.05,\"residual_loss_weight\":0.0,\"aux_timestep_gate_power\":null,\"intensity_threshold\":0.40,\"intensity_temperature\":0.08,\"freeze_base_model\":true}" \
  --initialize_from_checkpoint "$INITIAL_CHECKPOINT" \
  --val_mode "$VAL_MODE" \
  --monitor "$MONITOR" \
  --monitor_mode "$MONITOR_MODE" \
  --save_top_k 5 \
  --check_val_every_n_epoch "$CHECK_VAL_EVERY_N_EPOCH" \
  --enable_stability_guard \
  --last_good_interval 250 \
  --loss_guard_warmup_steps 500 \
  --max_grad_norm 1.0 \
  --num_workers "$NUM_WORKERS" \
  --devices "$DEVICES" \
  --strategy ddp \
  --precision bf16-mixed \
  --seed "$SEED" \
  --exp_note "$EXP_NOTE" 2>&1 | tee "$LOG_PATH"
